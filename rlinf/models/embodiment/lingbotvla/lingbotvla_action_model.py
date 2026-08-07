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

import json
import math
import os
import random
import time
from dataclasses import dataclass
from typing import Any, Literal, Optional

import numpy as np
import torch
import torch.nn as nn
import yaml
from lingbotvla.data.vla_data.transform import (
    Normalizer,
    prepare_images,
    prepare_language,
    prepare_state,
)
from lingbotvla.models import build_processor
from lingbotvla.models.module_utils import load_model_weights
from lingbotvla.models.vla.pi0.modeling_lingbot_vla import (
    LingbotVlaPolicy,
    make_att_2d_masks,
)
from PIL import Image
from torch.utils._pytree import tree_map
from transformers import AutoConfig

from rlinf.models.embodiment.base_policy import BasePolicy, ForwardType
from rlinf.models.embodiment.modules.action_chunk_length_head import (
    ActionChunkLengthHead,
)
from rlinf.models.embodiment.modules.explore_noise_net import ExploreNoiseNet
from rlinf.models.embodiment.modules.value_head import ValueHead
from rlinf.utils.logging import get_logger
from rlinf.utils.nested_dict_process import copy_dict_tensor


@dataclass
class Observation:
    image: Any
    state: Any
    prompt: Optional[Any] = None
    wrist_images: Optional[Any] = None
    env_seeds: Optional[Any] = None

    @classmethod
    def from_dict(cls, d: dict):
        return cls(
            image=d.get("image"),
            state=d.get("state"),
            prompt=d.get("prompt"),
            wrist_images=d.get("wrist_images"),
            env_seeds=d.get("env_seeds"),
        )


ROBOTWIN_ENV_TO_REP_STATE_INDICES = list(range(6)) + list(range(7, 13)) + [6] + [13]
ROBOTWIN_REP_PADDED_STATE_INDICES = (
    list(range(12)) + list(range(73, 75)) + list(range(12, 14)) + list(range(14, 73))
)
ROBOTWIN_MODEL_TO_ENV_ACTION_INDICES = list(range(6)) + [14] + list(range(6, 12)) + [15]


class LingbotvlaActionModel(nn.Module, BasePolicy):
    """
    LingbotVLA model wrapper for Reinforcement Learning (GRPO/PPO) & SFT.
    Strictly adapted to RLinf's OpenPI ecosystem without code simplification.
    """

    @property
    def _no_split_modules(self) -> list[str]:
        no_split_modules = [
            "Qwen2DecoderLayer",
            "Qwen2_5_VLDecoderLayer",
            "Qwen2_5_VLVisionBlock",
        ]
        if getattr(self.config, "noise_method", "flow_sde") == "flow_noise":
            no_split_modules.append("ExploreNoiseNet")
        if self._length_head_enabled():
            no_split_modules.append("ActionChunkLengthHead")
        return no_split_modules

    @property
    def _no_split_names(self) -> list[str]:
        names = [
            "visual",
            "embed_tokens",
            "action_in_proj",
            "action_out_proj",
            "state_proj",
            "lm_head",
            "depth_align_embs",
            "value_head",
            # Action-expert-side small modules. Listed unconditionally so that
            # action_expert-only RL (where the surrounding decoder layer is
            # frozen but these modules stay trainable) gets correct FSDP unit
            # boundaries. In other modes these become no-op extra unit splits
            # with negligible overhead.
            "action_time_mlp_in",
            "action_time_mlp_out",
            "time_mlp_in",
            "time_mlp_out",
            "qwen_expert_norm",
        ]
        if self._length_head_enabled():
            names.append("length_head")
        return names

    def _length_head_enabled(self) -> bool:
        cfg = getattr(self, "config", None)
        if cfg is None:
            return False
        length_head_cfg = getattr(cfg, "length_head", None)
        if length_head_cfg is None:
            return False
        return bool(getattr(length_head_cfg, "enabled", False))

    def _length_only_rl(self) -> bool:
        """True iff length head is enabled AND backbone is frozen.

        In this mode the diffusion path is fully deterministic (all-eval) and
        the actor recompute pass skips ``get_log_prob_value`` entirely — only
        the length head is updated by RL.
        """
        if not self._length_head_enabled():
            return False
        return bool(getattr(self.config.length_head, "freeze_backbone", True))

    def _mark_action_expert_fsdp_wrap_names(self):
        """Rename ambiguously-named action-expert submodules for FSDP wrap.

        The default ``_fsdp_wrap_name`` is the module's last attribute-name
        segment. For the action-expert's final norm that yields ``"norm"``,
        which collides with every other norm in the model and cannot be
        safely added to ``_no_split_names``. We retag it as
        ``"qwen_expert_norm"`` so the matching entry in ``_no_split_names``
        lands on this module alone.

        Called unconditionally — in modes that don't need the override this
        is a harmless string assignment.
        """
        qwen_expert_norm = getattr(
            self.vla_model.model.qwenvl_with_expert.qwen_expert.model,
            "norm",
            None,
        )
        if qwen_expert_norm is not None:
            qwen_expert_norm._fsdp_wrap_name = "qwen_expert_norm"

    def train(self, mode: bool = True):
        """Switch train/eval mode, keeping frozen submodules in eval.

        ``nn.Module.train`` recurses into every child, so a single
        ``self.model.train()`` call from the actor worker re-enables train mode
        on submodules we explicitly froze at construction time (see
        ``lingbotvla/__init__.py`` for ``train_expert_only`` and the
        ``length_head.freeze_backbone`` branch in ``__init__`` below). For
        dropout-0 backbones like Qwen2.5-VL this is currently a no-op
        numerically, but it makes the contract explicit and survives
        configuration changes (e.g. enabling attention dropout on a future
        backbone) without silently breaking train/inference consistency.
        """
        super().train(mode)

        if not mode:
            # Caller already wants eval everywhere; nothing extra to do.
            return self

        # Case 1: train_expert_only — freeze and eval the Qwen2.5-VL backbone,
        # keep the action expert in train mode.
        lingbotvla_cfg = getattr(
            self.config, "lingbotvla", getattr(self.config, "lingbot", self.config)
        )
        if bool(getattr(lingbotvla_cfg, "train_expert_only", False)):
            try:
                self.vla_model.model.qwenvl_with_expert.qwenvl.eval()
            except AttributeError:
                # Defensive: if the submodule path changes or the model is
                # FSDP-wrapped in a way that hides it, fall through silently
                # rather than break training.
                pass

        # Case 2: length-only RL — both the VLM and the action expert are
        # frozen; only the length head trains. Keep the entire vla_model in
        # eval so its forward path stays deterministic.
        length_head_cfg = getattr(self.config, "length_head", None)
        if (
            length_head_cfg is not None
            and bool(getattr(length_head_cfg, "enabled", False))
            and bool(getattr(length_head_cfg, "freeze_backbone", True))
        ):
            self.vla_model.eval()
            if hasattr(self, "value_head"):
                self.value_head.eval()
            if hasattr(self, "noise_head"):
                self.noise_head.eval()

        return self

    def __init__(self, config, torch_dtype=torch.bfloat16):
        super().__init__()
        self.config = config
        self.torch_dtype = torch_dtype
        self.logger = get_logger()
        self.global_step = 0

        assert not (
            getattr(self.config, "double_layer", False)
            and getattr(self.config, "joint_logprob", False)
        ), "double_layer and joint_logprob can not be set at the same time"

        lingbotvla_cfg = getattr(
            config, "lingbotvla", getattr(config, "lingbot", config)
        )
        model_path = getattr(config, "model_path", None)
        config_path = getattr(lingbotvla_cfg, "config_path", None) or model_path
        if not config_path:
            raise ValueError(
                "LingbotVLA requires actor.model.model_path or "
                "actor.model.lingbotvla.config_path for RoboTwin SFT loading."
            )

        from lerobot.configs.policies import PreTrainedConfig

        training_config = self._load_training_config(config_path, model_path)
        data_config = training_config.get("data", {})
        training_model_config = dict(training_config["model"])
        training_model_config.update(training_config["train"])

        qwen_config = PreTrainedConfig.from_pretrained(config_path)

        for key, value in training_model_config.items():
            setattr(qwen_config, key, getattr(qwen_config, key, value))

        qwen_config.attention_implementation = "eager"
        qwen_config.tokenizer_path = config.tokenizer_path
        qwen_config.loss_type = getattr(qwen_config, "loss_type", "L1_fm")
        qwen_config.align_params = getattr(qwen_config, "align_params", {})
        qwen_config.norm_qkv = getattr(qwen_config, "norm_qkv", False)
        qwen_config = self._merge_qwen_config(
            qwen_config, AutoConfig.from_pretrained(config.tokenizer_path)
        )
        if training_config["model"].get("vocab_size", 0) != 0:
            qwen_config.vocab_size = training_config["model"]["vocab_size"]

        self.action_dim = int(
            getattr(qwen_config, "action_dim", getattr(config, "action_dim", 14))
        )
        self.action_chunk = int(
            getattr(
                qwen_config,
                "chunk_size",
                getattr(
                    qwen_config,
                    "n_action_steps",
                    getattr(config, "num_action_chunks", 50),
                ),
            )
        )
        self.action_env_dim = int(getattr(config, "action_env_dim", self.action_dim))
        self.num_steps = int(getattr(config, "num_steps", 10))
        self.noise_method = getattr(config, "noise_method", "flow_sde")
        self.image_size = int(data_config.get("img_size", 224))

        qwen_config.action_dim = self.action_dim
        qwen_config.n_action_steps = self.action_chunk
        qwen_config.max_action_dim = int(getattr(qwen_config, "max_action_dim", 75))
        qwen_config.max_state_dim = int(getattr(qwen_config, "max_state_dim", 75))

        # NOTE: `eval=True` here is unrelated to `nn.Module.eval()` (dropout/BN
        # inference mode). It is plumbed down to `Qwen2Model.__init__`, where it
        # replaces `_init_weights` with a no-op so the subsequent `post_init()`
        # call skips HuggingFace's random weight initialization. Since the
        # weights are immediately overwritten by `load_model_weights(...)` from
        # `model_path` below, skipping init saves construction time and avoids
        # an extra bf16 peak-memory spike. It does NOT affect training: the
        # train/eval mode toggle, requires_grad, and gradient flow all behave
        # normally afterward. (Only unsafe if `model_path` is empty and no
        # other code path loads weights — then params stay uninitialized.)
        self.vla_model = LingbotVlaPolicy(
            config=qwen_config, tokenizer_path=config.tokenizer_path, eval=True
        ).to(self.torch_dtype)

        if model_path:
            import sys

            print(
                f"[{os.path.basename(__file__)}:{sys._getframe().f_lineno}] Loading model weights from {model_path}",
                file=sys.stderr,
                flush=True,
            )
            load_model_weights(
                self.vla_model,
                model_path,
                init_device="cuda",
                post_training=True,
                adanorm_time=getattr(qwen_config, "adanorm_time", True),
            )

        self.use_vlm_value = getattr(self.config, "value_after_vlm", False) and getattr(
            self.config, "add_value_head", False
        )
        if getattr(self.config, "add_value_head", False):
            proj_width = self.vla_model.model.config.proj_width
            value_head_hidden_sizes = (
                (1024, 512, 256)
                if "pi05" in getattr(self.config, "config_name", "")
                else (512, 256, 128)
            )
            self.value_head = ValueHead(
                input_dim=proj_width,
                hidden_sizes=value_head_hidden_sizes,
                output_dim=1,
                activation="relu",
                bias_last=True,
            ).to(self.torch_dtype)

        # noise head for flow-noise
        if self.noise_method == "flow_noise":
            self.noise_head = ExploreNoiseNet(
                in_dim=self.vla_model.model.config.proj_width,
                out_dim=self.action_dim,
                hidden_dims=[128, 64],
                activation_type="tanh",
                noise_logvar_range=getattr(
                    self.config, "noise_logvar_range", [0.08, 0.16]
                ),
                noise_scheduler_type="learn",
            ).to(self.torch_dtype)

        # lightweight policy head: classify how many of the predicted action
        # steps to actually execute on the robot (RL-trained on top of a
        # frozen VLA backbone).
        self.length_head: Optional[ActionChunkLengthHead] = None
        if self._length_head_enabled():
            length_head_cfg = self.config.length_head
            execute_steps = getattr(length_head_cfg, "execute_steps", None)
            if execute_steps is not None:
                execute_steps = list(execute_steps)
            embed_dim = getattr(length_head_cfg, "embed_dim", None)
            # prefix_output dim (VLM hidden) vs suffix_hidden dim (action expert
            # hidden = proj_width). On qwen2.5-vl 3B these are 2048 vs 768.
            qwenvl_with_expert_cfg = (
                self.vla_model.model.qwenvl_with_expert.config
            )
            vlm_hidden_dim = qwenvl_with_expert_cfg.qwenvl_config.hidden_size
            suffix_hidden_dim = self.vla_model.model.config.proj_width
            self.length_head = ActionChunkLengthHead(
                vlm_dim=vlm_hidden_dim,
                suffix_dim=suffix_hidden_dim,
                action_dim=self.action_env_dim,
                action_chunk=self.action_chunk,
                num_classes=int(getattr(length_head_cfg, "num_classes", 5)),
                execute_steps=execute_steps,
                embed_dim=embed_dim if embed_dim else None,
                num_layers=int(getattr(length_head_cfg, "num_layers", 1)),
                nhead=int(getattr(length_head_cfg, "nhead", 8)),
                dim_feedforward=getattr(length_head_cfg, "dim_feedforward", None),
                dropout=float(getattr(length_head_cfg, "dropout", 0.0)),
                init_mode=str(getattr(length_head_cfg, "init_mode", "normal")),
                max_class_init_prob=float(
                    getattr(length_head_cfg, "max_class_init_prob", 0.7)
                ),
                head_type=str(getattr(length_head_cfg, "head_type", "vanilla")),
                temperature_schedule=getattr(
                    length_head_cfg, "temperature_schedule", None
                ),
            ).to(self.torch_dtype)

            if bool(getattr(length_head_cfg, "freeze_backbone", True)):
                self.vla_model.requires_grad_(False)
                if hasattr(self, "value_head"):
                    self.value_head.requires_grad_(False)
                if hasattr(self, "noise_head"):
                    self.noise_head.requires_grad_(False)

        for name, module in self.named_modules():
            path_parts = name.split(".")
            setattr(module, "_fsdp_wrap_name", path_parts[-1] if path_parts else name)

        # Override the default last-segment name for the action-expert-side
        # final RMSNorm, whose default `_fsdp_wrap_name="norm"` would clash
        # with every other norm in the model. Done unconditionally so that
        # the `"qwen_expert_norm"` entry in `_no_split_names` lands precisely
        # on this one module across all training modes.
        self._mark_action_expert_fsdp_wrap_names()

        self.processor = build_processor(config.tokenizer_path)
        self.language_tokenizer = self.processor.tokenizer
        self.image_processor = self.processor.image_processor

        stats_json_path = getattr(
            lingbotvla_cfg,
            "stats_path",
            os.path.join(
                os.environ.get("LINGBOT_VLA_PATH", ""),
                "assets/norm_stats/robotwin_all_new.json",
            ),
        )
        if not os.path.exists(stats_json_path):
            raise FileNotFoundError(
                f"LingbotVLA RoboTwin SFT stats file not found: {stats_json_path}"
            )
        with open(stats_json_path, "r") as f:
            raw_stats = json.load(f)

        self.norm_stats = raw_stats.get("norm_stats", raw_stats.get("stats", raw_stats))
        norm_type = data_config.get("norm_type", "bounds_99_woclip")
        self.normalizer = Normalizer(
            norm_stats=self.norm_stats,
            from_file=True,
            data_type="robotwin_rep",
            norm_type={
                "observation.images.cam_high": "identity",
                "observation.images.cam_left_wrist": "identity",
                "observation.images.cam_right_wrist": "identity",
                "observation.state": norm_type,
                "action": norm_type,
            },
        )

    def _load_training_config(self, config_path: str, model_path: Optional[str]):
        candidate_paths = [os.path.join(config_path, "lingbotvla_cli.yaml")]
        if model_path and os.path.abspath(model_path) != os.path.abspath(config_path):
            candidate_paths.append(os.path.join(model_path, "lingbotvla_cli.yaml"))

        training_config_path = next(
            (path for path in candidate_paths if os.path.exists(path)), None
        )
        if training_config_path is None:
            raise FileNotFoundError(
                "LingbotVLA RoboTwin SFT requires lingbotvla_cli.yaml in "
                f"config_path/model_path. Checked: {candidate_paths}"
            )

        with open(training_config_path, "r") as f:
            training_config = yaml.safe_load(f)

        for section in ("model", "train", "data"):
            if section not in training_config:
                raise KeyError(
                    f"Missing `{section}` in LingbotVLA training config: "
                    f"{training_config_path}"
                )
        return training_config

    def _merge_qwen_config(self, policy_config, qwen_config):
        config_dict = (
            qwen_config.to_dict() if hasattr(qwen_config, "to_dict") else qwen_config
        )
        text_keys = {
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "rms_norm_eps",
            "rope_theta",
            "vocab_size",
            "max_position_embeddings",
            "hidden_act",
            "tie_word_embeddings",
            "tokenizer_path",
        }
        for key in text_keys:
            if key in config_dict:
                setattr(policy_config, key, config_dict[key])

        if "vision_config" not in config_dict:
            raise KeyError("Qwen AutoConfig is missing `vision_config`.")
        policy_config.vision_config = qwen_config.vision_config
        return policy_config

    def _to_chw_uint8_image(self, image):
        if isinstance(image, torch.Tensor):
            image = image.detach().cpu()
            arr = image.numpy()
        elif isinstance(image, np.ndarray):
            arr = image
        else:
            raise TypeError(f"Unsupported image type: {type(image)}")

        if arr.ndim != 3:
            raise ValueError(f"Expected 3D image tensor/array, got shape {arr.shape}")

        if arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
            arr = np.transpose(arr, (1, 2, 0))
        if arr.shape[-1] == 1:
            arr = np.repeat(arr, 3, axis=-1)
        if arr.shape[-1] != 3:
            raise ValueError(
                f"Expected RGB image with 3 channels, got shape {arr.shape}"
            )

        if np.issubdtype(arr.dtype, np.floating):
            if arr.max() <= 1.0 and arr.min() >= 0.0:
                arr = arr * 255.0
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        elif arr.dtype == np.uint16:
            arr = (arr / 257).astype(np.uint8)
        elif arr.dtype != np.uint8:
            arr = arr.astype(np.uint8)

        pil_img = Image.fromarray(arr).convert("RGB")
        pil_img = pil_img.resize((self.image_size, self.image_size), Image.BILINEAR)
        return torch.from_numpy(np.array(pil_img)).permute(2, 0, 1).contiguous()

    def _reorder_env_state_to_robotwin_rep(self, state: torch.Tensor) -> torch.Tensor:
        if state.shape[-1] <= max(ROBOTWIN_ENV_TO_REP_STATE_INDICES):
            raise ValueError(
                "LingbotVLA RoboTwin SFT expects at least 14 state dims before "
                f"robotwin_rep reorder, got {state.shape[-1]}."
            )
        indices = torch.as_tensor(
            ROBOTWIN_ENV_TO_REP_STATE_INDICES, device=state.device, dtype=torch.long
        )
        return state.index_select(-1, indices)

    def _reorder_rep_state_for_model(self, state: torch.Tensor) -> torch.Tensor:
        if state.shape[-1] <= max(ROBOTWIN_REP_PADDED_STATE_INDICES):
            raise ValueError(
                "LingbotVLA RoboTwin SFT expects padded state with at least 75 dims, "
                f"got {state.shape[-1]}."
            )
        indices = torch.as_tensor(
            ROBOTWIN_REP_PADDED_STATE_INDICES, device=state.device, dtype=torch.long
        )
        return state.index_select(-1, indices)

    def _select_env_action_dims(self, action_tensor: torch.Tensor) -> torch.Tensor:
        if action_tensor.shape[-1] <= max(ROBOTWIN_MODEL_TO_ENV_ACTION_INDICES):
            raise ValueError(
                "LingbotVLA RoboTwin SFT expects action tensor with at least 16 dims "
                f"before env action reorder, got {action_tensor.shape[-1]}."
            )
        indices = torch.as_tensor(
            ROBOTWIN_MODEL_TO_ENV_ACTION_INDICES,
            device=action_tensor.device,
            dtype=torch.long,
        )
        return action_tensor.index_select(-1, indices)[..., : self.action_env_dim]

    def gradient_checkpointing_enable(self, **kwargs):
        if hasattr(self.vla_model, "gradient_checkpointing_enable"):
            self.vla_model.gradient_checkpointing_enable(**kwargs)

    def set_global_step(self, global_step):
        self.global_step = global_step

    def obs_processor(self, env_obs):
        processed_obs = {
            "image": env_obs.get("main_images", env_obs.get("prep_images")),
            "prompt": env_obs.get("task_descriptions", env_obs.get("prompt")),
        }
        if env_obs.get("env_seeds", None) is not None:
            processed_obs["env_seeds"] = env_obs["env_seeds"]
        if "calvin" in getattr(self.config, "config_name", ""):
            state = env_obs["states"]
            processed_obs["observation/state_ee_pos"] = state[:, :3]
            processed_obs["observation/state_ee_rot"] = state[:, 3:6]
            processed_obs["observation/state_gripper"] = state[:, 6:7]
            processed_obs["state"] = state
        else:
            processed_obs["state"] = env_obs.get("states", env_obs.get("prep_state"))

        if "wrist_images" in env_obs and env_obs["wrist_images"] is not None:
            processed_obs["wrist_images"] = env_obs["wrist_images"]

        return processed_obs

    def _preprocess_observation(self, observation: Observation):
        device = next(self.parameters()).device

        imgs = observation.image
        states_raw = observation.state

        batch_size = (
            states_raw.shape[0] if hasattr(states_raw, "shape") else len(states_raw)
        )
        instruction = (
            observation.prompt if observation.prompt is not None else [""] * batch_size
        )
        wrist_images = getattr(observation, "wrist_images", [])

        if isinstance(states_raw, torch.Tensor):
            states_tensor = states_raw.detach().cpu().to(dtype=torch.float32)
        else:
            states_tensor = torch.from_numpy(np.stack(states_raw)).to(
                dtype=torch.float32
            )

        prep_images_list, prep_img_masks_list = [], []
        lang_tokens_list, lang_masks_list, prep_state_list = [], [], []

        for i in range(batch_size):
            curr_img = self._to_chw_uint8_image(imgs[i])
            curr_left = curr_img
            curr_right = curr_img
            if (
                wrist_images is not None
                and len(wrist_images) > i
                and wrist_images[i] is not None
            ):
                if len(wrist_images[i]) > 0 and wrist_images[i][0] is not None:
                    curr_left = self._to_chw_uint8_image(wrist_images[i][0])

                if len(wrist_images[i]) > 1 and wrist_images[i][1] is not None:
                    curr_right = self._to_chw_uint8_image(wrist_images[i][1])

            reordered_state = self._reorder_env_state_to_robotwin_rep(states_tensor[i])
            norm_obs = self.normalizer.normalize(
                {
                    "observation.state": reordered_state,
                }
            )

            processor_obs = {
                "image": {
                    "base_0_rgb": curr_img,
                    "left_wrist_0_rgb": curr_left,
                    "right_wrist_0_rgb": curr_right,
                },
                "state": norm_obs["observation.state"].to(torch.float32),
                "prompt": [instruction[i]],
            }

            prep_state = prepare_state(
                self.vla_model.model.config, processor_obs
            ).unsqueeze(0)
            lang_tokens, lang_masks = prepare_language(
                self.vla_model.model.config, self.language_tokenizer, processor_obs
            )

            prep_images, prep_img_masks, _ = prepare_images(
                self.vla_model.model.config, self.image_processor, processor_obs
            )

            prep_images_list.append(prep_images)
            prep_img_masks_list.append(prep_img_masks)
            lang_tokens_list.append(lang_tokens.unsqueeze(0))
            lang_masks_list.append(lang_masks.unsqueeze(0))
            prep_state_list.append(prep_state)

        batched_images = torch.stack(prep_images_list, dim=0).to(
            device, dtype=self.torch_dtype
        )
        batched_img_masks = torch.stack(prep_img_masks_list, dim=0).to(device)
        lang_tokens = torch.cat(lang_tokens_list, dim=0).to(device)
        lang_masks = torch.cat(lang_masks_list, dim=0).to(device)
        state = torch.cat(prep_state_list, dim=0).to(device, dtype=self.torch_dtype)

        return [batched_images], [batched_img_masks], lang_tokens, lang_masks, state

    def output_transform(self, outputs: dict) -> dict:
        action_pred = (
            self._select_env_action_dims(outputs["actions"][:, : self.action_chunk, :])
            .to(torch.float32)
            .cpu()
            .numpy()
        )
        unnorm_data = self.normalizer.unnormalize({"action": action_pred})
        outputs["actions"] = torch.from_numpy(unnorm_data["action"])
        return outputs

    def predict_action_batch(
        self,
        env_obs,
        mode: Literal["train", "eval"] = "train",
        compute_values=True,
        **kwargs,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        # Eval-only sub-component timing flag, forwarded by the rollout worker
        # from `runner.profile_eval_timing`. Popped here so it doesn't leak
        # into sample_actions/sac_forward's **kwargs path.
        _profile_timing = bool(kwargs.pop("_profile_timing", False))
        processed_obs = self.obs_processor(env_obs)
        observation = Observation.from_dict(processed_obs)

        is_dsrl_train = getattr(self.config, "use_dsrl", False) and mode == "train"
        if is_dsrl_train:
            dsrl_obs = {"images": [env_obs["main_images"]], "states": env_obs["states"]}
            noise_actions, noise_logprob, _ = self.sac_forward(
                dsrl_obs, train=False, mode=mode
            )
            outputs = self.sample_actions(
                observation,
                noise=noise_actions,
                mode="eval",
                compute_values=compute_values,
                _profile_timing=_profile_timing,
            )
            real_actions = self.output_transform(
                {"actions": outputs["actions"], "state": observation.state}
            )["actions"].numpy()

            actions = real_actions
            prev_logprobs = noise_logprob
            prev_values = outputs.get("prev_values")
            forward_action = noise_actions
        else:
            outputs = self.sample_actions(
                observation,
                mode=mode,
                compute_values=compute_values,
                _profile_timing=_profile_timing,
            )
            actions = self.output_transform(
                {"actions": outputs["actions"], "state": observation.state}
            )["actions"].numpy()

            prev_logprobs = outputs["prev_logprobs"]
            prev_values = outputs["prev_values"]
            forward_action = None

        forward_inputs = {
            "chains": outputs["chains"].cpu(),
            "denoise_inds": outputs["denoise_inds"].cpu(),
            "lang_tokens": outputs["lang_tokens"].cpu(),
            "lang_masks": outputs["lang_masks"].cpu(),
        }
        if forward_action is not None:
            forward_inputs["action"] = forward_action

        if "length_class" in outputs:
            forward_inputs["length_class"] = outputs["length_class"].cpu()
            # `length_execute_steps` is a [Q] constant mapping (same for every
            # sample). Expand it to [B, Q] so the rollout worker's batch-dim
            # split (`torch.split(..., dim=0)`) doesn't choke on it — the
            # forward_inputs contract requires dim 0 == batch.
            bsize = outputs["length_class"].shape[0]
            forward_inputs["length_execute_steps"] = (
                outputs["length_execute_steps"]
                .detach()
                .to(torch.long)
                .unsqueeze(0)
                .expand(bsize, -1)
                .contiguous()
                .cpu()
            )
            # Cache the (frozen-backbone) features the length head needs so the
            # actor recompute path doesn't have to re-run the VLA forward.
            forward_inputs["prefix_output"] = outputs["prefix_output"].cpu()
            forward_inputs["prefix_pad_masks"] = outputs["prefix_pad_masks"].cpu()
            forward_inputs["suffix_hidden_last"] = outputs[
                "suffix_hidden_last"
            ].cpu()
            # Piggy-back length-head prev logprobs / probs through forward_inputs
            # because RolloutResult / Trajectory don't yet expose explicit fields
            # for them (deferred to a follow-up PR). dim 0 == B satisfies the
            # forward_inputs split contract; downstream `stack_list_of_dict_tensor`
            # will stack across chunks into [B, T_chunks] / [B, T_chunks, Q].
            if "length_logprob" in outputs:
                forward_inputs["length_prev_logprobs"] = (
                    outputs["length_logprob"].detach().to(torch.float32).cpu()
                )
            if "length_probs" in outputs:
                forward_inputs["length_prev_probs"] = (
                    outputs["length_probs"].detach().to(torch.float32).cpu()
                )

        cloned_obs = copy_dict_tensor(
            {
                k: v
                for k, v in env_obs.items()
                if k not in ["task_descriptions", "prompt"] and v is not None
            }
        )
        forward_inputs.update(cloned_obs)

        result = {
            "prev_logprobs": prev_logprobs.to(torch.float32)
            if torch.is_tensor(prev_logprobs)
            else prev_logprobs,
            "prev_values": prev_values.to(torch.float32)
            if torch.is_tensor(prev_values)
            else prev_values,
            "forward_inputs": forward_inputs,
        }
        if "length_logprob" in outputs:
            result["length_prev_logprobs"] = outputs["length_logprob"].to(
                torch.float32
            )
            result["length_prev_probs"] = outputs["length_probs"].to(torch.float32)
            result["length_class"] = outputs["length_class"]
            result["length_execute_steps"] = outputs["length_execute_steps"]
        # Propagate optional fine-grained eval timings (set by sample_actions
        # under mode="eval"). Absent on the train path.
        if "_denoise_loop_ms" in outputs:
            result["_denoise_loop_ms"] = outputs["_denoise_loop_ms"]
        if "_length_head_ms" in outputs:
            result["_length_head_ms"] = outputs["_length_head_ms"]
        return actions, result

    def sample_noise(self, shape, device, generator: torch.Generator | None = None):
        """Sample i.i.d. standard-normal noise.

        - If ``generator`` is None (training rollout path): use the global
          default RNG so that flow-matching exploration stays on-policy.
        - If ``generator`` is provided (eval path): draw from this local
          generator on its host device, then move to ``device`` so the
          starting noise becomes bit-wise reproducible across runs.
        """
        if generator is None:
            return torch.randn(shape, device=device)
        gen_device = generator.device
        sample = torch.randn(shape, device=gen_device, generator=generator)
        if sample.device != device:
            sample = sample.to(device)
        return sample

    @torch.no_grad()
    def sample_actions(
        self,
        observation: Observation,
        noise=None,
        mode="train",
        compute_values=True,
        _profile_timing: bool = False,
    ) -> dict[str, Any]:
        """Do a full inference forward and compute the action"""
        bsize = (
            observation.state.shape[0]
            if hasattr(observation.state, "shape")
            else len(observation.state)
        )
        device = next(self.parameters()).device
        num_steps = self.num_steps
        max_act_dim = self.vla_model.model.config.max_action_dim
        if noise is None:
            actions_shape = (
                bsize,
                getattr(self.config, "action_horizon", self.action_chunk),
                max_act_dim,
            )
            # Eval: optionally derive a per-episode CPU generator from
            # observation.env_seeds so the flow-matching starting noise (and
            # therefore the rollout) is bit-wise reproducible across runs.
            # Toggle via algorithm.deterministic_eval_noise (default: True).
            # Train: always keep the global RNG to preserve on-policy
            # exploration and GRPO group diversity.
            env_seeds = getattr(observation, "env_seeds", None)
            deterministic_eval = bool(
                getattr(self.config, "deterministic_eval_noise", True)
            )
            if (
                mode == "eval"
                and deterministic_eval
                and env_seeds is not None
            ):
                if torch.is_tensor(env_seeds):
                    seeds_list = env_seeds.detach().to(torch.long).cpu().tolist()
                else:
                    seeds_list = [int(s) for s in env_seeds]
                noise_chunks = []
                row_shape = actions_shape[1:]
                for s in seeds_list:
                    g = torch.Generator(device="cpu").manual_seed(
                        int(s) & 0x7FFFFFFFFFFFFFFF
                    )
                    noise_chunks.append(
                        torch.randn(row_shape, generator=g, dtype=torch.float32)
                    )
                noise = (
                    torch.stack(noise_chunks, dim=0)
                    .to(device)
                    .to(self.torch_dtype)
                )
            else:
                noise = self.sample_noise(actions_shape, device)
        else:
            noise = noise.to(self.torch_dtype)
            if noise.shape[-1] < max_act_dim:
                pad_noise = self.sample_noise(
                    (*noise.shape[:-1], max_act_dim - noise.shape[-1]), device
                )
                noise = torch.cat([noise, pad_noise], dim=-1)

        images, img_masks, lang_tokens, lang_masks, state = (
            self._preprocess_observation(observation)
        )
        state = self._reorder_rep_state_for_model(state)

        vla_images = images[0] if isinstance(images, list) else images
        vla_img_masks = img_masks[0] if isinstance(img_masks, list) else img_masks

        prefix_embs, prefix_pad_masks, prefix_att_masks = (
            self.vla_model.model.embed_prefix(
                vla_images, vla_img_masks, lang_tokens, lang_masks, False
            )
        )
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1

        outputs, past_key_values = self.vla_model.model.qwenvl_with_expert.forward(
            attention_mask=prefix_att_2d_masks,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
            fill_kv_cache=True,
        )
        prefix_output = outputs[0] if isinstance(outputs, (list, tuple)) else outputs

        x_t = noise
        chains = []
        log_probs = []
        values = []
        chains.append(x_t)

        if self.use_vlm_value:
            values_vlm = self.get_value_from_vlm(prefix_output, prefix_pad_masks)

        if getattr(self.config, "joint_logprob", False):
            initial_log_prob = self.get_logprob_norm(
                x_t, torch.zeros_like(noise), torch.ones_like(noise)
            )
            log_probs.append(initial_log_prob)

        if self._length_only_rl():
            # Backbone is frozen and only the length head is RL-trained.
            # Diffusion log-probs are unused, so make every step deterministic
            # (pure ODE) — exploration is fully delegated to the length head.
            denoise_inds = torch.tensor([-1] * num_steps, device=device)
        elif mode == "train":
            if getattr(self.config, "joint_logprob", False):
                denoise_inds = torch.arange(num_steps, device=device)
            else:
                if getattr(self.config, "ignore_last", False):
                    denoise_inds = torch.tensor(
                        [random.randint(0, num_steps - 2)] * num_steps, device=device
                    )
                else:
                    denoise_inds = torch.tensor(
                        [random.randint(0, num_steps - 1)] * num_steps, device=device
                    )
        else:
            denoise_inds = torch.tensor([-1] * num_steps, device=device)
        denoise_inds = denoise_inds[None].repeat(bsize, 1)

        suffix_out_last = None
        # ---- Eval-only fine-grained timing: denoise loop vs length head ----
        _timing_on = mode == "eval" and _profile_timing
        if _timing_on and torch.cuda.is_available():
            torch.cuda.synchronize()
        _denoise_t0 = time.perf_counter() if _timing_on else 0.0
        for idx in range(num_steps):
            if idx == denoise_inds[0][idx]:
                sample_mode = "train"
            else:
                sample_mode = "eval"
            x_t_mean, x_t_std, value_t, suffix_out = self.sample_mean_var_val(
                x_t,
                idx,
                state,
                prefix_pad_masks,
                past_key_values,
                sample_mode,
                num_steps,
                compute_values,
            )
            x_t = x_t_mean + self.sample_noise(x_t.shape, device) * x_t_std
            log_prob = self.get_logprob_norm(x_t, x_t_mean, x_t_std)

            values.append(value_t)
            chains.append(x_t)
            log_probs.append(log_prob)
            if idx == num_steps - 1:
                suffix_out_last = suffix_out
        if _timing_on:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            _denoise_ms = (time.perf_counter() - _denoise_t0) * 1000.0
        else:
            _denoise_ms = None

        x_0 = x_t
        chains = torch.stack(chains, dim=1)

        log_probs = self._select_env_action_dims(
            torch.stack(log_probs, dim=1)[:, :, : self.action_chunk, :]
        )
        if getattr(self.config, "joint_logprob", False):
            log_probs = log_probs.mean(dim=1)
        else:
            log_probs = log_probs[
                torch.arange(log_probs.shape[0]),
                denoise_inds[:, 0],
            ]

        if self.use_vlm_value:
            values = values_vlm[:, None]
        else:
            values = torch.stack(values, dim=1).mean(dim=-1, keepdim=True)

        result = {
            "actions": x_0,
            "chains": chains,
            "prev_logprobs": log_probs,
            "prev_values": values,
            "denoise_inds": denoise_inds,
            "lang_tokens": lang_tokens,
            "lang_masks": lang_masks,
        }

        if self.length_head is not None:
            assert suffix_out_last is not None, (
                "suffix_out_last must be captured at the final denoising step"
            )
            if _timing_on and torch.cuda.is_available():
                torch.cuda.synchronize()
            _lh_t0 = time.perf_counter() if _timing_on else 0.0
            # Feed length head with env-ordered actions (so gripper at model
            # indices 14/15 is exposed at env indices 6/13) but keep them in
            # normalized space — matches the scale of ``suffix_out_last`` and
            # avoids an extra unnormalize variant on the PPO recompute path.
            length_logits = self.length_head(
                prefix_output,
                prefix_pad_masks,
                self._select_env_action_dims(x_0[:, : self.action_chunk]),
                suffix_out_last[:, : self.action_chunk],
            )
            length_class, length_logprob, length_probs = self.length_head.sample(
                length_logits,
                deterministic=(mode != "train"),
                # Apply the temperature schedule only during training rollout;
                # eval runs deterministically and is unaffected by temperature.
                step=(self.global_step if mode == "train" else None),
            )
            if _timing_on:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                result["_length_head_ms"] = (
                    time.perf_counter() - _lh_t0
                ) * 1000.0
            result["length_class"] = length_class
            result["length_logprob"] = length_logprob.to(torch.float32)
            result["length_probs"] = length_probs.to(torch.float32)
            result["length_execute_steps"] = (
                self.length_head.execute_steps.detach().clone()
            )
            # Cache backbone features for the actor recompute path so it can
            # skip the VLA forward entirely (backbone is frozen).
            result["prefix_output"] = prefix_output
            result["prefix_pad_masks"] = prefix_pad_masks
            result["suffix_hidden_last"] = suffix_out_last[:, : self.action_chunk]
        # Always surface the denoise-loop timing (None when not measured)
        # so the caller doesn't have to special-case missing keys.
        if _denoise_ms is not None:
            result["_denoise_loop_ms"] = _denoise_ms

        return result

    def sample_mean_var_val(
        self,
        x_t,
        idx,
        state,
        prefix_pad_masks,
        past_key_values,
        mode,
        denoise_steps,
        compute_values=True,
    ):
        bsize = state.shape[0]
        device = state.device
        if isinstance(idx, int):
            idx = torch.tensor(idx).expand(bsize)

        if getattr(self.config, "noise_anneal", False):
            noise_start, noise_end, anneal_steps = getattr(
                self.config, "noise_params", [0.7, 0.3, 400]
            )
            noise_level = (
                noise_start
                + (noise_end - noise_start)
                * min(self.global_step, anneal_steps)
                / anneal_steps
            )
            noise_level = torch.tensor(noise_level).to(device)
        else:
            noise_level = torch.tensor(getattr(self.config, "noise_level", 0.5)).to(
                device
            )

        timesteps = torch.linspace(1, 1 / denoise_steps, denoise_steps, device=device)
        timesteps = torch.cat([timesteps, torch.tensor([0.0], device=device)])

        t_input = timesteps[idx]
        delta = timesteps[idx] - timesteps[idx + 1]

        suffix_out = self.get_suffix_out(
            state,
            prefix_pad_masks,
            past_key_values,
            x_t,
            t_input,
        )
        v_t = self.vla_model.model.action_out_proj(suffix_out)

        if (
            getattr(self.config, "add_value_head", False)
            and compute_values
            and not getattr(self.config, "value_after_vlm", False)
        ):
            if getattr(self.config, "chunk_critic_input", False):
                suffix_out_value = torch.mean(
                    suffix_out[:, : self.action_chunk], dim=1, keepdim=False
                )
            else:
                suffix_out_value = torch.mean(suffix_out, dim=1, keepdim=False)
            if getattr(self.config, "detach_critic_input", False):
                suffix_out_value = suffix_out_value.detach()
            value_t = self.value_head(suffix_out_value)[:, 0]
        else:
            value_t = torch.zeros((bsize), device=device, dtype=self.torch_dtype)

        delta = delta[:, None, None].expand_as(x_t)
        t_input = t_input[:, None, None].expand_as(x_t)
        x0_pred = x_t - v_t * t_input
        x1_pred = x_t + v_t * (1 - t_input)

        if mode == "eval":
            x0_weight = 1 - (t_input - delta)
            x1_weight = t_input - delta
            x_t_std = torch.zeros_like(t_input)
        elif mode == "train":
            if self.noise_method == "flow_sde":
                sigmas = (
                    noise_level
                    * torch.sqrt(
                        timesteps
                        / (1 - torch.where(timesteps == 1, timesteps[1], timesteps))
                    )[:-1]
                )
                sigma_i = sigmas[idx][:, None, None].expand_as(x_t)
                x0_weight = torch.ones_like(t_input) - (t_input - delta)
                x1_weight = t_input - delta - sigma_i**2 * delta / (2 * t_input)
                x_t_std = torch.sqrt(delta) * sigma_i
            elif self.noise_method == "flow_cps":
                pi = torch.pi
                cos_term = torch.cos(pi * noise_level / 2).to(device)
                sin_term = torch.sin(pi * noise_level / 2).to(device)
                x0_weight = torch.ones_like(t_input) - (t_input - delta)
                x1_weight = (t_input - delta) * cos_term
                x_t_std = (t_input - delta) * sin_term
            elif self.noise_method == "flow_noise":
                x0_weight = 1 - (t_input - delta)
                x1_weight = t_input - delta
                x_t_std = self.noise_head(suffix_out)
            else:
                raise ValueError(f"Invalid noise method: {self.noise_method}")
        x_t_mean = x0_pred * x0_weight + x1_pred * x1_weight
        return x_t_mean, x_t_std, value_t, suffix_out

    def get_suffix_out(
        self, state, prefix_pad_masks, past_key_values, x_t, timestep, expert_imgs=None
    ):
        x_t_padded = x_t.to(self.torch_dtype)

        time_embs, suffix_embs, suffix_pad_masks, suffix_att_masks = (
            self.vla_model.model.embed_suffix(state, x_t_padded, timestep, expert_imgs)
        )

        suffix_len = suffix_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]

        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(
            batch_size, suffix_len, prefix_len
        )
        suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)

        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1

        outputs_embeds, _ = self.vla_model.model.qwenvl_with_expert.forward(
            attention_mask=full_att_2d_masks,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=[None, suffix_embs],
            use_cache=True,
            fill_kv_cache=False,
            ada_cond=time_embs
            if getattr(self.vla_model.model.config, "adanorm_time", False)
            else None,
        )
        suffix_out = outputs_embeds[1]

        return suffix_out[:, -self.action_chunk :]

    def get_logprob_norm(self, sample, mu, sigma):
        sample = sample.to(torch.float32)
        mu = mu.to(torch.float32)
        sigma = sigma.to(torch.float32)

        mask = sigma == 0
        sigma_safe = torch.where(mask, torch.ones_like(sigma), sigma)

        if getattr(self.config, "safe_get_logprob", False):
            log_prob = -0.5 * torch.pow((sample - mu) / sigma_safe, 2)
            log_prob = torch.where(mask, torch.zeros_like(log_prob), log_prob)
        else:
            constant_term = -torch.log(sigma_safe) - 0.5 * torch.log(
                2 * torch.pi * torch.ones_like(sample)
            )
            exponent_term = -0.5 * torch.pow((sample - mu) / sigma_safe, 2)
            log_prob = constant_term + exponent_term
            log_prob = torch.where(mask, torch.zeros_like(log_prob), log_prob)

        return log_prob

    def get_log_prob_value(
        self,
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        state,
        chains,
        denoise_inds,
        compute_values=False,
        return_prefix=False,
    ):
        bsize = state.shape[0]
        vla_images = images[0] if isinstance(images, list) else images
        vla_img_masks = img_masks[0] if isinstance(img_masks, list) else img_masks

        prefix_embs, prefix_pad_masks, prefix_att_masks = (
            self.vla_model.model.embed_prefix(
                vla_images, vla_img_masks, lang_tokens, lang_masks, False
            )
        )
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1

        outputs, past_key_values = self.vla_model.model.qwenvl_with_expert.forward(
            attention_mask=prefix_att_2d_masks,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
            fill_kv_cache=True,
        )
        prefix_output = outputs[0] if isinstance(outputs, (list, tuple)) else outputs

        chains_log_probs = []
        chains_values = []
        chains_entropy = []

        if getattr(self.config, "joint_logprob", False):
            num_steps = self.num_steps
            initial_log_prob = self.get_logprob_norm(
                chains[:, 0],
                torch.zeros_like(chains[:, 0]),
                torch.ones_like(chains[:, 0]),
            )
            initial_entropy = self.gaussian_entropy(torch.ones_like(chains[:, 0]))
            chains_log_probs.append(initial_log_prob)
            chains_entropy.append(initial_entropy)
        else:
            num_steps = 1

        for idx in range(num_steps):
            denoise_ind = denoise_inds[:, idx]
            chains_pre = chains[torch.arange(bsize), denoise_ind]
            chains_next = chains[torch.arange(bsize), denoise_ind + 1]

            x_t_mean, x_t_std, value_t, _ = self.sample_mean_var_val(
                chains_pre,
                denoise_ind,
                state,
                prefix_pad_masks,
                past_key_values,
                "train",
                self.num_steps,
                compute_values,
            )

            log_probs = self.get_logprob_norm(chains_next, x_t_mean, x_t_std)
            entropy = self.gaussian_entropy(x_t_std)
            chains_log_probs.append(log_probs)
            chains_entropy.append(entropy)

            if not getattr(self.config, "value_after_vlm", False):
                chains_values.append(value_t)

        if getattr(self.config, "value_after_vlm", False):
            if getattr(self.config, "add_value_head", False):
                chains_values.append(
                    self.get_value_from_vlm(prefix_output, prefix_pad_masks)
                )
            else:
                chains_values.append(
                    torch.zeros(bsize, device=state.device, dtype=self.torch_dtype)
                )

        chains_log_probs = torch.stack(chains_log_probs, dim=1)
        chains_values = torch.stack(chains_values, dim=1)

        if self.noise_method == "flow_noise":
            chains_entropy = torch.stack(chains_entropy, dim=1)
        else:
            chains_entropy = torch.zeros_like(chains_log_probs)

        if return_prefix:
            return (
                chains_log_probs,
                chains_values,
                chains_entropy,
                prefix_output,
                prefix_pad_masks,
            )
        return chains_log_probs, chains_values, chains_entropy

    def get_value_from_vlm(self, prefix_output, prefix_pad_masks):
        mask = prefix_pad_masks.unsqueeze(-1).to(prefix_output.dtype)
        sum_hidden = (prefix_output * mask).sum(dim=1)
        valid_token_count = mask.sum(dim=1).clamp(min=1e-6)
        prefix_out_value = sum_hidden / valid_token_count
        values_vlm = self.value_head(prefix_out_value.to(self.torch_dtype)).squeeze(-1)
        return values_vlm

    def gaussian_entropy(self, sigma):
        mask = sigma == 0
        sigma_safe = torch.where(mask, torch.ones_like(sigma), sigma)
        entropy = 0.5 * torch.log(2 * math.pi * math.e * (sigma_safe**2))
        return entropy

    def forward(self, forward_type=ForwardType.DEFAULT, **kwargs):
        if forward_type == ForwardType.SFT:
            return self.sft_forward(**kwargs)
        elif forward_type == ForwardType.DEFAULT:
            return self.default_forward(**kwargs)
        else:
            raise NotImplementedError

    def sft_forward(self, data, **kwargs):
        device = next(iter(self.vla_model.model.parameters())).device

        data = tree_map(
            lambda x: (
                torch.as_tensor(x, device=device).contiguous()
                if isinstance(x, torch.Tensor)
                else x
            ),
            data,
        )

        dtype = self.torch_dtype
        images = data["images"].to(dtype)
        state = data["state"].to(dtype)
        actions = data["actions"].to(dtype)

        total_loss, loss_vla, loss_depth, loss_dict, depth_preds = self.vla_model(
            images=images,
            img_masks=data["img_masks"],
            state=state,
            lang_tokens=data["lang_tokens"],
            lang_masks=data["lang_masks"],
            actions=actions,
            use_ki=False,
            norm_qkv=self.vla_model.model.config.norm_qkv,
        )
        return {"loss": total_loss, "l1_loss": loss_vla, **loss_dict}

    def _length_only_forward(
        self, forward_inputs: dict[str, torch.Tensor]
    ) -> dict[str, Any]:
        """Recompute length-head log-prob / entropy from cached backbone features.

        Used in length-only RL (frozen backbone). Skips the VLA forward
        entirely — only the length head is run.
        """
        device = next(self.length_head.parameters()).device
        dtype = self.torch_dtype
        prefix_output = forward_inputs["prefix_output"].to(device=device, dtype=dtype)
        prefix_pad_masks = forward_inputs["prefix_pad_masks"].to(device=device)
        suffix_hidden_last = forward_inputs["suffix_hidden_last"].to(
            device=device, dtype=dtype
        )
        chains = forward_inputs["chains"].to(device=device, dtype=dtype)
        # Mirror the rollout-side input to the length head: env-ordered (so
        # gripper is included) but kept in normalized space.
        final_action = self._select_env_action_dims(
            chains[:, -1, : self.action_chunk]
        )

        length_logits = self.length_head(
            prefix_output, prefix_pad_masks, final_action, suffix_hidden_last
        )
        length_class = forward_inputs["length_class"].to(
            device=device, dtype=torch.long
        )
        length_logprobs = self.length_head.log_prob(
            length_logits, length_class, step=self.global_step
        )
        length_entropy = self.length_head.entropy(
            length_logits, step=self.global_step
        )

        bsize = chains.shape[0]
        return {
            # Keep the keys the runner expects, even if they're zeros — the
            # diffusion-side terms aren't used in length-only RL.
            "logprobs": torch.zeros(
                bsize, self.action_chunk, self.action_env_dim,
                device=device, dtype=torch.float32,
            ),
            "values": torch.zeros(bsize, device=device, dtype=torch.float32),
            "entropy": torch.zeros(bsize, 1, device=device, dtype=torch.float32),
            "length_logprobs": length_logprobs.to(torch.float32),
            "length_entropy": length_entropy.to(torch.float32),
            # Scalar tensor of the temperature actually used in this update;
            # exposed so the actor worker can log it without re-deriving the
            # schedule.
            "length_temperature": torch.tensor(
                self.length_head.temperature_for_step(self.global_step),
                device=device,
                dtype=torch.float32,
            ),
        }

    def default_forward(
        self,
        forward_inputs: dict[str, torch.Tensor],
        **kwargs,
    ) -> dict[str, Any]:
        # Fast path: in length-only RL, the backbone is frozen and rollout
        # already cached the prefix / suffix hidden features we need. The
        # actor only updates the length head, so we can skip the VLA forward
        # entirely.
        if (
            self._length_only_rl()
            and "length_class" in forward_inputs
            and "prefix_output" in forward_inputs
            and "suffix_hidden_last" in forward_inputs
        ):
            return self._length_only_forward(forward_inputs)

        compute_values = kwargs.get("compute_values", False)
        chains = forward_inputs["chains"]
        denoise_inds = forward_inputs["denoise_inds"]

        obs_dict = {
            "image": forward_inputs.get(
                "main_images",
                forward_inputs.get("prep_images", forward_inputs.get("images")),
            ),
            "state": forward_inputs.get("states", forward_inputs.get("prep_state")),
        }
        if "wrist_images" in forward_inputs:
            obs_dict["wrist_images"] = forward_inputs["wrist_images"]

        observation = Observation.from_dict(obs_dict)

        images, img_masks, _, _, state = self._preprocess_observation(
            observation
        )
        state = self._reorder_rep_state_for_model(state)

        lang_tokens = forward_inputs["lang_tokens"]
        lang_masks = forward_inputs["lang_masks"]

        need_prefix = self.length_head is not None and (
            "length_class" in forward_inputs
        )

        if need_prefix:
            log_probs, value_t, entropy, prefix_output, prefix_pad_masks = (
                self.get_log_prob_value(
                    images,
                    img_masks,
                    lang_tokens,
                    lang_masks,
                    state,
                    chains,
                    denoise_inds,
                    compute_values,
                    return_prefix=True,
                )
            )
        else:
            log_probs, value_t, entropy = self.get_log_prob_value(
                images,
                img_masks,
                lang_tokens,
                lang_masks,
                state,
                chains,
                denoise_inds,
                compute_values,
            )

        log_probs = self._select_env_action_dims(
            log_probs[:, :, : self.action_chunk, :]
        )
        entropy = self._select_env_action_dims(entropy[:, :, : self.action_chunk, :])

        log_probs = log_probs.mean(dim=1)
        entropy = entropy.mean(dim=[1, 2, 3], keepdim=False)[:, None]
        value_t = value_t.mean(dim=-1, keepdim=False)

        result = {
            "logprobs": log_probs.to(torch.float32),
            "values": value_t.to(torch.float32),
            "entropy": entropy.to(torch.float32),
        }

        if need_prefix:
            # Recompute the length-head categorical from the freshly recomputed
            # VLM features and the *stored* final action (last entry of chains).
            # ``suffix_hidden_last`` is reused from the rollout-time cache: the
            # length head was designed to take it as a frozen feature (the
            # frozen-backbone fast path does the same). If the backbone is
            # unfrozen, this means the head's suffix-conditioning is computed
            # against the rollout-time hidden rather than a fresh one — a
            # deliberate trade-off to avoid an extra denoising forward here.
            final_action = self._select_env_action_dims(
                chains[:, -1, : self.action_chunk]
            )
            suffix_hidden_last = forward_inputs["suffix_hidden_last"].to(
                device=prefix_output.device, dtype=self.torch_dtype
            )
            length_logits = self.length_head(
                prefix_output,
                prefix_pad_masks,
                final_action,
                suffix_hidden_last,
            )
            length_class = forward_inputs["length_class"].to(
                device=length_logits.device, dtype=torch.long
            )
            length_logprobs = self.length_head.log_prob(
                length_logits, length_class, step=self.global_step
            )
            length_entropy = self.length_head.entropy(
                length_logits, step=self.global_step
            )
            result["length_logprobs"] = length_logprobs.to(torch.float32)
            result["length_entropy"] = length_entropy.to(torch.float32)
            # Scalar tensor of the temperature used in this update (exposed
            # for metric logging in the actor worker).
            result["length_temperature"] = torch.tensor(
                self.length_head.temperature_for_step(self.global_step),
                device=length_logits.device,
                dtype=torch.float32,
            )

        return result
