# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Lightweight policy head that decides how many steps of a VLA action chunk to execute.

The head consumes:
  * VLM prefix features ``[B, N, vlm_dim]`` (image + language hidden states).
  * Per-step ``suffix_hidden`` features ``[B, T_chunk, vlm_dim]`` — the action-token
    hidden states from the VLA's transformer (i.e. the input to ``action_out_proj``
    at the final denoising step).
  * The denoised action chunk ``[B, T_chunk, action_dim]``.

Per-step features are fused at the input by concatenating
``[suffix_hidden, action_chunk]`` and passing through a single ``Linear(C+A → C)``
("Scheme A: input-fusion"): the t-th high-dimensional hidden and the t-th
low-dimensional action are bound at the same token before self-attention.

It produces a categorical distribution over ``Q`` discrete chunk-length classes.
A learned mapping ``execute_steps[Q]`` (registered as a buffer) converts the
sampled class index back into a concrete number of action steps for the env loop.

The design intentionally mirrors :class:`ValueHead` and :class:`ExploreNoiseNet`
so it slots cleanly into the frozen-backbone setup used by ``LingbotvlaActionModel``.
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _default_execute_steps(action_chunk: int, num_classes: int) -> list[int]:
    """Evenly spaced execute-step targets in ``(0, action_chunk]``.

    For ``action_chunk=50`` and ``num_classes=5`` this returns ``[10, 20, 30, 40, 50]``.
    """
    if num_classes < 1:
        raise ValueError("num_classes must be >= 1")
    step = action_chunk / num_classes
    out = [max(1, int(round((i + 1) * step))) for i in range(num_classes)]
    # Enforce strictly increasing and last == action_chunk.
    for i in range(1, len(out)):
        if out[i] <= out[i - 1]:
            out[i] = out[i - 1] + 1
    out[-1] = action_chunk
    return out


class ActionChunkLengthHead(nn.Module):
    """Categorical head over action-chunk execution lengths.

    Args:
        vlm_dim:        Hidden dim of the prefix features (the VLM/text-backbone
                        output, e.g. 2048 for qwen2.5-vl 3B).
        suffix_dim:     Hidden dim of ``suffix_hidden`` tokens (the action-expert
                        hidden, e.g. ``proj_width = 768``). Defaults to ``vlm_dim``
                        for back-compat.
        action_dim:     Per-step action dim of the action chunk.
        action_chunk:   ``T_chunk``, the action chunk length the VLA emits.
        num_classes:    ``Q``, the number of discrete length classes.
        execute_steps:  Optional length-``Q`` list mapping class index → number
                        of action steps to execute. Defaults to evenly spaced
                        values ending at ``action_chunk``.
        embed_dim:      Token embed dim ``C``. Defaults to ``suffix_dim`` so the
                        head lives in the action-expert space (smaller, action-
                        aligned) and only the prefix gets an explicit projection.
        num_layers:     Number of ``TransformerEncoderLayer`` blocks (default 1).
        nhead:          Number of attention heads.
        dim_feedforward: FFN hidden dim. Defaults to ``4 * embed_dim``.
        dropout:        Dropout in the transformer / linear stack.
        init_mode:      How to initialize the final classifier.
                        - ``"normal"``: weight ~ N(0, 0.02), bias = 0 → near-uniform
                          start over classes (legacy behavior).
                        - ``"max"``: weight = 0, bias chosen so the *last* class
                          (``execute_steps[-1] == action_chunk``, i.e. full
                          execution) starts at probability ``max_class_init_prob``
                          and the remaining ``Q-1`` classes share the rest
                          uniformly. This bakes in the BC prior that the frozen
                          VLA was trained to execute the full chunk.
        max_class_init_prob: Initial probability assigned to the full-execution
                        class when ``init_mode="max"``. Must be in ``(0, 1)``.
                        Ignored when ``init_mode="normal"``.
        head_type:      Output parameterization of the length distribution.
                        - ``"vanilla"``: classifier emits ``Q`` raw logits and the
                          length distribution is a plain ``Categorical(logits)``.
                        - ``"bernoulli"``: classifier emits ``Q-1`` continuation
                          logits ``z_i``; the length distribution is built from
                          ``p_i = sigmoid(z_i)`` via
                          ``P(L=k) = (Π_{i<k} p_i) (1-p_k)`` for ``k<Q-1`` and
                          ``P(L=Q-1) = Π_i p_i``. The head still exposes a
                          ``[B, Q]`` log-prob tensor so the rest of the pipeline
                          can keep using ``Categorical(logits=...)`` unchanged.
    """

    def __init__(
        self,
        vlm_dim: int,
        action_dim: int,
        action_chunk: int,
        num_classes: int,
        suffix_dim: Optional[int] = None,
        execute_steps: Optional[list[int]] = None,
        embed_dim: Optional[int] = None,
        num_layers: int = 1,
        nhead: int = 8,
        dim_feedforward: Optional[int] = None,
        dropout: float = 0.0,
        init_mode: str = "normal",
        max_class_init_prob: float = 0.7,
        head_type: str = "vanilla",
        temperature_schedule: Optional[list] = None,
    ):
        super().__init__()
        if num_classes < 1:
            raise ValueError(f"num_classes must be >= 1, got {num_classes}")
        if action_chunk < 1:
            raise ValueError(f"action_chunk must be >= 1, got {action_chunk}")
        if init_mode not in ("normal", "max"):
            raise ValueError(
                f"init_mode must be 'normal' or 'max', got {init_mode!r}"
            )
        if init_mode == "max" and not (0.0 < max_class_init_prob < 1.0):
            raise ValueError(
                f"max_class_init_prob must be in (0, 1), got {max_class_init_prob}"
            )
        if head_type not in ("vanilla", "bernoulli"):
            raise ValueError(
                f"head_type must be 'vanilla' or 'bernoulli', got {head_type!r}"
            )
        if head_type == "bernoulli" and num_classes < 2:
            raise ValueError(
                f"head_type='bernoulli' requires num_classes >= 2, got {num_classes}"
            )
        self.init_mode = init_mode
        self.max_class_init_prob = max_class_init_prob
        self.head_type = head_type

        self.vlm_dim = vlm_dim
        self.suffix_dim = suffix_dim if suffix_dim is not None else vlm_dim
        self.action_dim = action_dim
        self.action_chunk = action_chunk
        self.num_classes = num_classes
        # Default: live in the action-expert hidden space (suffix_dim). This is
        # cheaper than vlm_dim and semantically closer to the "is this action
        # prefix trustworthy?" decision the head has to make.
        self.embed_dim = embed_dim if embed_dim is not None else self.suffix_dim
        if dim_feedforward is None:
            dim_feedforward = 4 * self.embed_dim

        # ---- Token construction ----
        # Project prefix (VLM hidden) and suffix (action-expert hidden) into the
        # head's embed dim independently — they live in different spaces and
        # generally have different widths.
        if vlm_dim != self.embed_dim:
            self.prefix_proj: nn.Module = nn.Linear(vlm_dim, self.embed_dim)
        else:
            self.prefix_proj = nn.Identity()
        if self.suffix_dim != self.embed_dim:
            self.suffix_proj: nn.Module = nn.Linear(self.suffix_dim, self.embed_dim)
        else:
            self.suffix_proj = nn.Identity()

        # Action chunk: per-step "input fusion" with the suffix hidden.
        # Each action token is built as fusion( [suffix_hidden_t ; action_chunk_t] ).
        self.action_fusion = nn.Linear(self.embed_dim + action_dim, self.embed_dim)
        self.action_pos_embed = nn.Parameter(
            torch.zeros(1, action_chunk, self.embed_dim)
        )
        # CLS token appended at the end of the sequence — its output is the
        # "last 1xC feature" we pass to the classifier.
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))

        # ---- Transformer ----
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.embed_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=F.gelu,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )

        # ---- Classification head ----
        # In "vanilla" mode the classifier directly produces Q logits over
        # length classes. In "bernoulli" mode it instead produces Q-1
        # *continuation* logits z_i, and forward() converts them to a [B, Q]
        # length log-prob tensor before returning.
        self.cls_norm = nn.LayerNorm(self.embed_dim)
        classifier_out = num_classes if head_type == "vanilla" else num_classes - 1
        self.classifier = nn.Linear(self.embed_dim, classifier_out)

        # ---- execute_steps buffer ----
        if execute_steps is None:
            execute_steps = _default_execute_steps(action_chunk, num_classes)
        if len(execute_steps) != num_classes:
            raise ValueError(
                f"execute_steps must have length num_classes={num_classes}, "
                f"got {len(execute_steps)}"
            )
        if any(s < 1 or s > action_chunk for s in execute_steps):
            raise ValueError(
                f"execute_steps entries must be in [1, {action_chunk}], "
                f"got {execute_steps}"
            )
        self.register_buffer(
            "execute_steps",
            torch.as_tensor(execute_steps, dtype=torch.long),
            persistent=True,
        )

        # ---- Temperature schedule ----
        # A piecewise-constant schedule over training steps, expressed as a
        # list of ``(step, temperature)`` milestones. The semantics are
        # "starting *at* this step, use this temperature":
        #   [(0, 1.6), (200, 1.2), (300, 1.0)]
        # means temperature == 1.6 for step in [0, 200), 1.2 for [200, 300),
        # and 1.0 for step >= 300.
        # ``None`` (default) disables scheduling — sampling falls back to
        # temperature == 1.0 unless an explicit ``temperature`` is passed
        # to ``sample()``.
        if temperature_schedule is not None:
            if len(temperature_schedule) == 0:
                raise ValueError("temperature_schedule must be non-empty if provided")
            ts = sorted(
                [(int(s), float(t)) for s, t in temperature_schedule],
                key=lambda x: x[0],
            )
            if ts[0][0] != 0:
                raise ValueError(
                    "temperature_schedule must start at step 0, got "
                    f"first step {ts[0][0]}"
                )
            if any(t <= 0.0 for _, t in ts):
                raise ValueError(
                    f"temperature_schedule values must be > 0, got {ts}"
                )
            steps_buf = torch.tensor([s for s, _ in ts], dtype=torch.long)
            temps_buf = torch.tensor([t for _, t in ts], dtype=torch.float32)
        else:
            steps_buf = torch.zeros(0, dtype=torch.long)
            temps_buf = torch.zeros(0, dtype=torch.float32)
        self.register_buffer("temperature_steps", steps_buf, persistent=False)
        self.register_buffer("temperature_values", temps_buf, persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        # Small init for the appended/learned tokens so the head starts close
        # to a uniform distribution and doesn't perturb the frozen backbone.
        nn.init.trunc_normal_(self.action_pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        # Final classifier: branch on (head_type, init_mode).
        if self.head_type == "vanilla":
            if self.init_mode == "normal":
                # Legacy: small Normal init + zero bias → near-uniform start.
                nn.init.normal_(self.classifier.weight, mean=0.0, std=0.02)
                if self.classifier.bias is not None:
                    nn.init.zeros_(self.classifier.bias)
            else:
                # "max": zero weight kills the state-conditional signal at step 0,
                # so the initial distribution is exactly the bias softmax. We pin
                # the last class (full-chunk execution) to ``max_class_init_prob``
                # and split the remainder uniformly across the other Q-1 classes.
                nn.init.zeros_(self.classifier.weight)
                if self.classifier.bias is not None:
                    p_max = self.max_class_init_prob
                    if self.num_classes == 1:
                        bias = torch.zeros(1)
                    else:
                        p_other = (1.0 - p_max) / (self.num_classes - 1)
                        # Logits up to an additive constant; subtract logit of
                        # p_other so the non-max entries land at 0 for niceness.
                        bias = torch.full(
                            (self.num_classes,),
                            math.log(p_other),
                        )
                        bias[-1] = math.log(p_max)
                        bias = bias - bias[0]  # anchor: non-max classes at 0
                    with torch.no_grad():
                        self.classifier.bias.copy_(bias.to(self.classifier.bias))
        else:  # head_type == "bernoulli"
            # Classifier emits Q-1 continuation logits z_i; p_i = sigmoid(z_i).
            if self.init_mode == "normal":
                # Small Normal weight + zero bias → each p_i ≈ 0.5 at init,
                # i.e. a mild "no preference" prior over continue/stop.
                nn.init.normal_(self.classifier.weight, mean=0.0, std=0.02)
                if self.classifier.bias is not None:
                    nn.init.zeros_(self.classifier.bias)
            else:
                # "max": kill the state-conditional signal and choose a uniform
                # bias `b = logit(q)` such that q^{Q-1} = max_class_init_prob,
                # i.e. P(L = full chunk) = max_class_init_prob at init while
                # the remaining mass is distributed via the Bernoulli chain.
                nn.init.zeros_(self.classifier.weight)
                if self.classifier.bias is not None:
                    p_max = self.max_class_init_prob
                    # num_classes >= 2 was enforced in __init__.
                    q = p_max ** (1.0 / (self.num_classes - 1))
                    # Clamp to avoid -inf/+inf at extreme p_max.
                    q = min(max(q, 1e-6), 1.0 - 1e-6)
                    bias_val = math.log(q / (1.0 - q))
                    bias = torch.full(
                        (self.num_classes - 1,),
                        bias_val,
                    )
                    with torch.no_grad():
                        self.classifier.bias.copy_(bias.to(self.classifier.bias))

        # Other linears: Xavier (transformer default behavior already does this,
        # we explicitly handle our extra projections).
        for m in [self.prefix_proj, self.suffix_proj, self.action_fusion]:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    # ------------------------------------------------------------------ forward

    def forward(
        self,
        prefix_features: torch.Tensor,
        prefix_pad_mask: torch.Tensor,
        action_chunk: torch.Tensor,
        suffix_hidden: torch.Tensor,
    ) -> torch.Tensor:
        """Compute classification logits over execute-length classes.

        Args:
            prefix_features: ``[B, N, vlm_dim]`` VLM hidden states.
            prefix_pad_mask: ``[B, N]`` with 1 = valid token, 0 = padding.
                             Accepts bool or any numeric tensor.
            action_chunk:    ``[B, T_chunk, action_dim]`` denoised actions.
            suffix_hidden:   ``[B, T_chunk, suffix_dim]`` per-step hidden states
                             from the VLA action expert (input to
                             ``action_out_proj``).

        Returns:
            ``[B, num_classes]`` logits.
        """
        B = prefix_features.shape[0]
        if action_chunk.shape[0] != B:
            raise ValueError(
                f"Batch mismatch: prefix B={B} vs action B={action_chunk.shape[0]}"
            )
        if action_chunk.shape[1] != self.action_chunk:
            raise ValueError(
                f"action_chunk length mismatch: expected {self.action_chunk}, "
                f"got {action_chunk.shape[1]}"
            )
        if suffix_hidden.shape[:2] != action_chunk.shape[:2]:
            raise ValueError(
                f"suffix_hidden and action_chunk must share leading dims, "
                f"got {tuple(suffix_hidden.shape)} vs {tuple(action_chunk.shape)}"
            )

        dtype = self.action_fusion.weight.dtype

        # Project prefix into the head's embed dim (Identity if dims match).
        prefix_tokens = self.prefix_proj(prefix_features.to(dtype))  # [B, N, C]

        # Scheme A: input-fusion. Concat suffix_hidden (projected to C) with the
        # raw low-dim action and pass through a single Linear(C+A -> C).
        suffix_tokens = self.suffix_proj(suffix_hidden.to(dtype))  # [B, T, C]
        fused_input = torch.cat([suffix_tokens, action_chunk.to(dtype)], dim=-1)
        action_tokens = self.action_fusion(fused_input)
        action_tokens = action_tokens + self.action_pos_embed.to(dtype)  # [B, T, C]

        # Append a single CLS token at the END of the sequence.
        cls = self.cls_token.to(dtype).expand(B, -1, -1)  # [B, 1, C]

        tokens = torch.cat([prefix_tokens, action_tokens, cls], dim=1)
        # tokens: [B, N + T + 1, C]

        # Build a key_padding_mask. Convention for nn.Transformer: True = ignore.
        T = self.action_chunk
        device = tokens.device
        prefix_ignore = prefix_pad_mask.to(torch.bool).logical_not()  # 1=valid -> ignore=0
        action_ignore = torch.zeros(B, T, dtype=torch.bool, device=device)
        cls_ignore = torch.zeros(B, 1, dtype=torch.bool, device=device)
        key_padding_mask = torch.cat(
            [prefix_ignore, action_ignore, cls_ignore], dim=1
        )  # [B, N+T+1]

        out = self.transformer(tokens, src_key_padding_mask=key_padding_mask)
        cls_out = out[:, -1, :]  # [B, C] — the appended CLS position.

        cls_out = self.cls_norm(cls_out)
        head_out = self.classifier(cls_out)  # [B, Q] or [B, Q-1]

        if self.head_type == "vanilla":
            return head_out  # [B, Q] raw logits

        # Bernoulli continuation: head_out is [B, Q-1] continuation logits z_i.
        # p_i = sigmoid(z_i) is "probability of continuing past step i+1".
        # Length distribution (k = 0..Q-1, where index k means execute_steps[k]):
        #   P(L=k) = (Π_{i<k} p_i) * (1 - p_k)        for k < Q-1
        #   P(L=Q-1) = Π_{i=0..Q-2} p_i
        # Use log-domain to avoid underflow / numerical issues.
        cont_logits = head_out.to(torch.float32)
        # log p_i and log(1 - p_i) via numerically-stable logsigmoid.
        # log p_i           = logsigmoid(z_i)
        # log(1 - p_i)      = logsigmoid(-z_i)
        log_p = F.logsigmoid(cont_logits)            # [B, Q-1]
        log_one_minus_p = F.logsigmoid(-cont_logits)  # [B, Q-1]

        # Cumulative log-product: log_p_cum[..., i] = sum_{j<=i} log p_j.
        log_p_cum = torch.cumsum(log_p, dim=-1)  # [B, Q-1]

        # For k < Q-1: log P(L=k) = (sum_{i<k} log p_i) + log(1 - p_k)
        # The "sum_{i<k}" prefix-sum is log_p_cum shifted right by one with a
        # leading zero (sum over empty set = 0).
        zeros_prefix = torch.zeros_like(log_p_cum[..., :1])
        log_p_prefix = torch.cat([zeros_prefix, log_p_cum[..., :-1]], dim=-1)  # [B, Q-1]
        log_first = log_p_prefix + log_one_minus_p  # [B, Q-1]
        # For k == Q-1: log P(L=Q-1) = sum_{i=0..Q-2} log p_i = log_p_cum[..., -1:]
        log_last = log_p_cum[..., -1:]  # [B, 1]
        length_log_probs = torch.cat([log_first, log_last], dim=-1)  # [B, Q]
        # Returning log-probs as "logits" is fine because Categorical(logits=x)
        # = Categorical(logits=x + const), and softmax(log_probs) recovers the
        # original probs exactly.
        return length_log_probs.to(head_out.dtype)

    # ------------------------------------------------------------------ sampling

    def temperature_for_step(self, step: int) -> float:
        """Return the temperature for a given (global) training ``step``.

        Uses the piecewise-constant ``temperature_schedule`` registered at
        construction time with the semantics "starting at this step, use
        this temperature". If no schedule was provided, returns ``1.0``.
        """
        n = int(self.temperature_steps.numel())
        if n == 0:
            return 1.0
        # Find the largest milestone whose step <= ``step``. Because we
        # enforced milestone[0] == 0 in __init__, this always finds at
        # least one entry for any non-negative ``step``.
        steps_cpu = self.temperature_steps.detach().cpu().tolist()
        temps_cpu = self.temperature_values.detach().cpu().tolist()
        s = int(step)
        idx = 0
        for i, ms in enumerate(steps_cpu):
            if ms <= s:
                idx = i
            else:
                break
        return float(temps_cpu[idx])

    def _resolve_temperature(
        self,
        temperature: Optional[float],
        step: Optional[int],
    ) -> float:
        """Pick the effective temperature for sampling.

        Precedence: explicit ``temperature`` > ``step``-indexed schedule > 1.0.
        """
        if temperature is not None:
            t = float(temperature)
            if t <= 0.0:
                raise ValueError(f"temperature must be > 0, got {t}")
            return t
        if step is not None:
            return self.temperature_for_step(step)
        return 1.0

    def sample(
        self,
        logits: torch.Tensor,
        deterministic: bool = False,
        temperature: Optional[float] = None,
        step: Optional[int] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample a class index from the categorical distribution.

        Args:
            logits: ``[B, Q]`` raw logits (or log-probs for ``head_type="bernoulli"``).
            deterministic: If True, return ``argmax`` regardless of temperature.
                The returned ``log_prob`` / ``probs`` are still computed from
                the temperature-scaled distribution so they remain consistent
                with the sampling distribution.
            temperature: Optional explicit sampling temperature ``T > 0``.
                Logits are divided by ``T`` before the Categorical is built
                (``T > 1`` → flatter, ``T < 1`` → sharper). Overrides ``step``.
            step: Optional global training step; if provided (and ``temperature``
                is not), the temperature is looked up from
                ``temperature_schedule`` via :meth:`temperature_for_step`.

        Returns:
            ``(class_idx [B] long, log_prob [B] float, probs [B, Q] float)``.
        """
        T = self._resolve_temperature(temperature, step)
        logits_f32 = logits.to(torch.float32)
        if T != 1.0:
            logits_f32 = logits_f32 / T
        dist = torch.distributions.Categorical(logits=logits_f32)
        if deterministic:
            class_idx = logits_f32.argmax(dim=-1)
        else:
            class_idx = dist.sample()
        log_prob = dist.log_prob(class_idx)
        probs = dist.probs
        return class_idx.to(torch.long), log_prob, probs

    def log_prob(
        self,
        logits: torch.Tensor,
        class_idx: torch.Tensor,
        temperature: Optional[float] = None,
        step: Optional[int] = None,
    ) -> torch.Tensor:
        """Recompute log-prob for an externally provided class index (for actor update).

        Pass the same ``temperature`` / ``step`` used at sampling time to get
        a log-prob under the *sampling* distribution; omit both for the
        un-tempered distribution (T=1).
        """
        T = self._resolve_temperature(temperature, step)
        logits_f32 = logits.to(torch.float32)
        if T != 1.0:
            logits_f32 = logits_f32 / T
        dist = torch.distributions.Categorical(logits=logits_f32)
        return dist.log_prob(class_idx.to(torch.long))

    def entropy(
        self,
        logits: torch.Tensor,
        temperature: Optional[float] = None,
        step: Optional[int] = None,
    ) -> torch.Tensor:
        """Categorical entropy ``[B]`` (optionally under the tempered distribution)."""
        T = self._resolve_temperature(temperature, step)
        logits_f32 = logits.to(torch.float32)
        if T != 1.0:
            logits_f32 = logits_f32 / T
        dist = torch.distributions.Categorical(logits=logits_f32)
        return dist.entropy()

    def steps_from_class(self, class_idx: torch.Tensor) -> torch.Tensor:
        """Map class indices ``[B]`` (long) to executed step counts ``[B]`` (long)."""
        return self.execute_steps[class_idx.to(torch.long)]
