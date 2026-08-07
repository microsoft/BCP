# Copyright 2025 The RLinf Authors.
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

import asyncio
import json
import os
import time
from collections import defaultdict
from typing import Any, Literal

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from rlinf.data.embodied_io_struct import (
    ChunkStepResult,
    EmbodiedRolloutResult,
    EnvOutput,
    RolloutResult,
    Trajectory,
)
from rlinf.envs import get_env_cls
from rlinf.envs.action_utils import prepare_actions
from rlinf.envs.wrappers import RecordVideo
from rlinf.scheduler import Channel, Cluster, Worker
from rlinf.utils.comm_mapping import CommMapper
from rlinf.utils.metric_utils import compute_split_num
from rlinf.utils.nested_dict_process import (
    copy_dict_tensor,
    split_dict,
    update_nested_cfg,
)
from rlinf.utils.placement import HybridComponentPlacement


class EnvWorker(Worker):
    def __init__(self, cfg: DictConfig):
        Worker.__init__(self)

        self.cfg = cfg
        self.train_video_cnt = 0
        self.eval_video_cnt = 0
        self.should_stop = False

        self.env_list = []
        self.eval_env_list = []

        self.last_obs_list = []
        self.last_intervened_info_list = []
        self.rollout_epoch = self.cfg.algorithm.get("rollout_epoch", 1)
        self._component_placement = HybridComponentPlacement(cfg, Cluster())

        self.collect_transitions = self.cfg.rollout.get("collect_transitions", False)
        self.collect_prev_infos = self.cfg.rollout.get("collect_prev_infos", True)
        self.stage_num = self.cfg.rollout.pipeline_stage_num

        self.reward_mode = self.cfg.get("reward", {}).get("reward_mode", "per_step")
        self.use_reward_model = self.cfg.get("reward", {}).get(
            "use_reward_model", False
        )
        self.use_realworld_reward = self.cfg.get("reward", {}).get(
            "standalone_realworld", False
        )
        self.use_external_reward_model = (
            self.use_reward_model and not self.use_realworld_reward
        )
        if self.use_external_reward_model:
            self.reward_weight = self.cfg.reward.get("reward_weight", 1.0)
            self.env_reward_weight = self.cfg.reward.get("env_reward_weight", 0.0)

        # Env configurations
        self.enable_offload = self.cfg.env.train.get("enable_offload", False)
        self.only_eval = getattr(self.cfg.runner, "only_eval", False)
        self.enable_eval = self.cfg.runner.val_check_interval > 0 or self.only_eval
        if not self.only_eval:
            self.train_num_envs_per_stage = (
                self.cfg.env.train.total_num_envs // self._world_size // self.stage_num
            )
        if self.enable_eval:
            self.eval_num_envs_per_stage = (
                self.cfg.env.eval.total_num_envs // self._world_size // self.stage_num
            )
        self.n_train_chunk_steps = (
            self.cfg.env.train.max_steps_per_rollout_epoch
            // self.cfg.actor.model.num_action_chunks
        )
        self.n_eval_chunk_steps = (
            self.cfg.env.eval.max_steps_per_rollout_epoch
            // self.cfg.actor.model.num_action_chunks
        )
        self.actor_split_num = self.get_actor_split_num()

        # ---- first_call eval mode ----
        # When enabled, the very first action chunk of each eval epoch is
        # truncated to ``first_call.f`` steps (every env runs the same f).
        # Subsequent chunks within the epoch are executed in full (or follow
        # the length head if enabled). This is implemented by overriding
        # per_env_steps to a length-f vector on ``eval_step == 0``.
        eval_first_call_cfg = self.cfg.env.eval.get("first_call", {})
        self.eval_first_call_enabled = bool(
            eval_first_call_cfg.get("enabled", False)
        )
        if self.eval_first_call_enabled:
            self.eval_first_call_f = int(eval_first_call_cfg.get("f", 0))
            num_chunks = int(self.cfg.actor.model.num_action_chunks)
            assert 1 <= self.eval_first_call_f <= num_chunks, (
                f"env.eval.first_call.f={self.eval_first_call_f} must be in "
                f"[1, num_action_chunks={num_chunks}]"
            )
        else:
            self.eval_first_call_f = None

        if not self.only_eval:
            self.train_prev_done: list[torch.Tensor] = [
                torch.zeros(self.train_num_envs_per_stage, dtype=torch.bool)
                for _ in range(self.stage_num)
            ]
        if self.enable_eval:
            self.eval_prev_done: list[torch.Tensor] = [
                torch.zeros(self.eval_num_envs_per_stage, dtype=torch.bool)
                for _ in range(self.stage_num)
            ]

        # ---- Per-episode VLA inference-stats logging (eval only) ----
        self.collect_inference_stats = bool(
            self.cfg.env.eval.get("collect_inference_stats", False)
        )
        if self.collect_inference_stats and self.enable_eval:
            assert not bool(self.cfg.env.eval.auto_reset), (
                "env.eval.collect_inference_stats currently requires "
                "env.eval.auto_reset=False (each epoch must be one fresh "
                "episode per env slot)."
            )
        self._inference_stats_fp = None  # opened lazily in evaluate()

    def init_worker(self):
        # breakpoint()
        self.dst_rank_map = self._setup_dst_rank_map()
        self.src_rank_map = self._setup_src_rank_map()

        self.log_info(f"Env worker initialized with dst_rank_map: {self.dst_rank_map}")
        self.log_info(f"Env worker initialized with src_rank_map: {self.src_rank_map}")

        # This is a barrier to ensure all envs' initial setup upon import is done
        # Essential for RealWorld env to ensure initial ROS node setup is done
        self.broadcast(
            True,
            groups=[(self._group_name, list(range(self._world_size)))],
        )

        self.update_env_cfg()

        # Multi-task sampler (head rank only meaningful; other ranks broadcast in).
        self._init_task_sampler()

        if not self.only_eval:
            train_env_cls = get_env_cls(self.cfg.env.train.env_type, self.cfg.env.train)
            self.env_list = self._setup_env_and_wrappers(
                env_cls=train_env_cls,
                env_cfg=self.cfg.env.train,
                num_envs_per_stage=self.train_num_envs_per_stage,
            )
        if self.enable_eval:
            eval_env_cls = get_env_cls(self.cfg.env.eval.env_type, self.cfg.env.eval)
            self.eval_env_list = self._setup_env_and_wrappers(
                env_cls=eval_env_cls,
                env_cfg=self.cfg.env.eval,
                num_envs_per_stage=self.eval_num_envs_per_stage,
            )

        if not self.only_eval:
            self._init_env()

    def _init_task_sampler(self):
        """Initialize the per-train-step task sampler (multi-task RL).

        Two operating modes are supported:

        - **task_groups mode** (preferred for horizon-heterogeneous multi-task):
          The user provides ``env.train.multitask.task_groups`` — a list of
          buckets, each with its own ``max_steps_per_rollout_epoch`` /
          ``max_episode_steps`` / ``tasks``. Every train step picks **one
          bucket** (shuffled-queue rotation), samples ``tasks_per_step`` tasks
          inside that bucket (with replacement if the bucket has fewer than
          ``tasks_per_step`` entries), and updates the env's per-step horizon
          so all 8 ranks share the same ``n_train_chunk_steps`` /
          ``max_episode_steps`` for this step.

        - **task_pool mode** (legacy, single horizon):
          Flat ``env.train.multitask.task_pool`` list — sampler uses either
          a shuffled queue or balance-by-counter. Horizon stays fixed at the
          YAML's ``env.train.max_steps_per_rollout_epoch``.

        No-op (``_multitask_enabled = False``) when the block is missing or
        ``enabled: false`` — preserves the single-task code path bit-for-bit.
        """
        mt_cfg = (
            self.cfg.env.train.get("multitask", {}) if not self.only_eval else {}
        )
        self._multitask_enabled = bool(mt_cfg.get("enabled", False))
        if not self._multitask_enabled:
            return

        self._tasks_per_step = int(mt_cfg.get("tasks_per_step", self._world_size))
        assert self._tasks_per_step == self._world_size, (
            f"tasks_per_step ({self._tasks_per_step}) must equal env world_size "
            f"({self._world_size}) under the one-rank-one-task design."
        )
        self._task_rng = torch.Generator()
        self._task_rng.manual_seed(int(mt_cfg.get("sampler_seed", 0)))

        # Per-(stage_id, task_name) seed cursor — survives set_task() so the
        # same task on the same rank/stage doesn't restart from seed index 0
        # on every visit. Saved before switching tasks (to capture where the
        # previous task left off) and restored right after set_task() rebuilds
        # the env. ``_prev_step_task`` is the task this rank ran last step.
        # Multi-task only — single-task path never enters this branch.
        self._per_task_seed_cursor: dict[tuple[int, str], int] = {}
        self._prev_step_task: str | None = None

        # task_groups mode takes precedence when present.
        task_groups_cfg = mt_cfg.get("task_groups", None)
        if task_groups_cfg is not None and len(task_groups_cfg) > 0:
            self._sampler_mode = "task_groups"
            # Normalize to a list of plain dicts so we don't rely on OmegaConf
            # attribute access deep in the hot path.
            self._task_groups: list[dict] = []
            for grp in task_groups_cfg:
                grp_dict = (
                    OmegaConf.to_container(grp, resolve=True)
                    if not isinstance(grp, dict)
                    else dict(grp)
                )
                tasks = list(grp_dict.get("tasks", []))
                assert len(tasks) > 0, (
                    f"task_groups entry has empty 'tasks' list: {grp_dict}"
                )
                msrpe = int(grp_dict["max_steps_per_rollout_epoch"])
                mes = int(grp_dict["max_episode_steps"])
                assert msrpe % self.cfg.actor.model.num_action_chunks == 0, (
                    f"task_groups[{grp_dict.get('id', '?')}]: "
                    f"max_steps_per_rollout_epoch={msrpe} must be divisible by "
                    f"num_action_chunks={self.cfg.actor.model.num_action_chunks}"
                )
                self._task_groups.append(
                    {
                        "id": grp_dict.get("id", len(self._task_groups)),
                        "tasks": tasks,
                        "max_steps_per_rollout_epoch": msrpe,
                        "max_episode_steps": mes,
                    }
                )
            self._group_queue: list[int] = []
            # Per-(group, task) train-step counter for diagnostics + per-task
            # wandb dashboards. Keyed by task name for easy lookup.
            self._task_train_counter: dict[str, int] = {
                t: 0 for grp in self._task_groups for t in grp["tasks"]
            }
            # Per-group counter (how many train steps this bucket has been
            # selected for) — useful when buckets are very uneven in size.
            self._group_train_counter: dict[int, int] = {
                grp["id"]: 0 for grp in self._task_groups
            }
            return

        # Legacy task_pool mode.
        self._sampler_mode = "task_pool"
        task_pool = list(mt_cfg.get("task_pool", []))
        assert len(task_pool) > 0, (
            "env.train.multitask.enabled=True but neither task_groups nor "
            "task_pool was provided."
        )
        self._task_pool: list[str] = task_pool
        self._balance_by_counter = bool(mt_cfg.get("balance_by_counter", False))
        self._task_train_counter = {t: 0 for t in self._task_pool}
        self._task_queue: list[str] = []

    def _refill_group_queue(self):
        perm = torch.randperm(len(self._task_groups), generator=self._task_rng).tolist()
        self._group_queue = [self._task_groups[i]["id"] for i in perm]

    def _sample_step_group(self) -> dict:
        """Pop the next bucket (shuffle-queue rotation across all task_groups)."""
        if not self._group_queue:
            self._refill_group_queue()
        gid = self._group_queue.pop(0)
        # Linear scan is fine — _task_groups is small (~10 buckets).
        for grp in self._task_groups:
            if grp["id"] == gid:
                return grp
        raise RuntimeError(f"task_group id {gid} not found in _task_groups.")

    def _sample_tasks_from_group(self, grp: dict) -> list[str]:
        """Sample ``tasks_per_step`` task names from ``grp['tasks']``.

        - If the bucket has >= tasks_per_step entries: random subset without
          replacement (random permutation, take first N).
        - If smaller: shuffled full list, then fill the remaining slots by
          uniform random replacement from the same list. Concretely: 7-task
          bucket → all 7 + 1 repeat; 5-task bucket → all 5 + 3 repeats;
          6-task bucket → all 6 + 2 repeats. Matches the user's spec.
        """
        tasks = grp["tasks"]
        N = self._tasks_per_step
        if len(tasks) >= N:
            perm = torch.randperm(len(tasks), generator=self._task_rng).tolist()
            return [tasks[i] for i in perm[:N]]

        # Bucket smaller than N: include every task at least once, then top up.
        perm = torch.randperm(len(tasks), generator=self._task_rng).tolist()
        chosen = [tasks[i] for i in perm]
        while len(chosen) < N:
            idx = int(
                torch.randint(0, len(tasks), (1,), generator=self._task_rng).item()
            )
            chosen.append(tasks[idx])
        return chosen

    def _refill_task_queue(self):
        perm = torch.randperm(len(self._task_pool), generator=self._task_rng).tolist()
        self._task_queue = [self._task_pool[i] for i in perm]

    def _sample_step_tasks(self) -> list[str]:
        """Legacy task_pool sampler (single-horizon mode)."""
        if not self._multitask_enabled:
            return []

        if self._balance_by_counter:
            tagged = [
                (
                    self._task_train_counter[t],
                    int(
                        torch.randint(
                            0, 1 << 30, (1,), generator=self._task_rng
                        ).item()
                    ),
                    t,
                )
                for t in self._task_pool
            ]
            tagged.sort()
            chosen = [t for _, _, t in tagged[: self._tasks_per_step]]
            return chosen

        chosen: list[str] = []
        while len(chosen) < self._tasks_per_step:
            if not self._task_queue:
                self._refill_task_queue()
            chosen.append(self._task_queue.pop(0))
        return chosen

    @Worker.timer("sample_and_set_step_tasks")
    def sample_and_set_step_tasks(self) -> dict | None:
        """Train-step boundary hook: sample tasks + horizon, broadcast, switch.

        Multi-task RL entry point. Invoked by the runner at the START of each
        train step (before ``interact``). All ranks must call it.

        In ``task_groups`` mode the returned dict contains the step's horizon
        params so the runner can forward them to the rollout worker (which
        otherwise wouldn't see the per-step horizon change and would deadlock
        the env↔rollout lockstep loop).

        Returns:
            dict | None: ``None`` in single-task mode. Otherwise a dict with
            keys:
                - ``task``: this rank's assigned task name (str)
                - ``counter``: per-task train-step counter (int)
                - ``n_train_chunk_steps``: the step's chunk-loop length
                - ``max_steps_per_rollout_epoch``: the step's env horizon
                - ``max_episode_steps``: the step's per-env truncation cap
                - ``group_id``: the bucket id (task_groups mode) or ``None``
        """
        if not getattr(self, "_multitask_enabled", False):
            return None

        # ---- rank 0: sample + bump counters + pack the payload ----
        if self._rank == 0:
            if self._sampler_mode == "task_groups":
                grp = self._sample_step_group()
                tasks = self._sample_tasks_from_group(grp)
                msrpe = grp["max_steps_per_rollout_epoch"]
                mes = grp["max_episode_steps"]
                gid = grp["id"]
                self._group_train_counter[gid] = (
                    self._group_train_counter.get(gid, 0) + 1
                )
            else:
                tasks = self._sample_step_tasks()
                # Legacy path: horizon stays at YAML-configured single value.
                msrpe = int(self.cfg.env.train.max_steps_per_rollout_epoch)
                mes = int(self.cfg.env.train.max_episode_steps)
                gid = None

            assert len(tasks) == self._world_size, (
                f"sampler returned {len(tasks)} tasks, expected {self._world_size}."
            )
            # Bump per-task counter eagerly so balance-by-counter / diagnostics
            # see this round's selections before the next sample.
            for t in tasks:
                self._task_train_counter[t] = (
                    self._task_train_counter.get(t, 0) + 1
                )
            counters = [self._task_train_counter[t] for t in tasks]
            n_train_chunk_steps = msrpe // self.cfg.actor.model.num_action_chunks
            payload = {
                "tasks": tasks,
                "counters": counters,
                "n_train_chunk_steps": int(n_train_chunk_steps),
                "max_steps_per_rollout_epoch": int(msrpe),
                "max_episode_steps": int(mes),
                "group_id": gid,
            }
        else:
            payload = None

        payload = self.broadcast(
            payload,
            groups=[(self._group_name, list(range(self._world_size)))],
        )

        my_task = payload["tasks"][self._rank]
        my_counter = payload["counters"][self._rank]
        msrpe = payload["max_steps_per_rollout_epoch"]
        mes = payload["max_episode_steps"]
        n_chunks = payload["n_train_chunk_steps"]

        # Push the step's horizon into self.cfg so downstream reads (e.g.
        # EmbodiedRolloutResult(max_episode_length=...) in _run_interact_once,
        # truncation in RoboTwinEnv.chunk_step via self.cfg.max_episode_steps)
        # all see the same value. self.cfg is a DictConfig; attribute writes
        # propagate to every reader sharing the same object.
        self.cfg.env.train.max_steps_per_rollout_epoch = msrpe
        self.cfg.env.train.max_episode_steps = mes
        self.n_train_chunk_steps = n_chunks

        # Switch every pipeline-stage train env on this rank to my_task. Also
        # propagate the step's max_episode_steps into each underlying
        # RoboTwinEnv.cfg so its per-env truncation check sees the new cap.
        for stage_id in range(self.stage_num):
            env = self.env_list[stage_id]
            target = env
            for _ in range(8):
                if hasattr(target, "set_task"):
                    # ---- Save the previous task's seed cursor BEFORE we
                    # tear down its VectorEnv, so the next visit to that task
                    # resumes from where it left off (post finish_rollout's
                    # update_reset_state_ids advance) instead of restarting
                    # from 0. Keyed by (stage_id, task) so different pipeline
                    # stages keep independent cursors.
                    prev_task = self._prev_step_task
                    if (
                        prev_task is not None
                        and prev_task != my_task
                        and hasattr(target, "_current_seed_index")
                    ):
                        self._per_task_seed_cursor[(stage_id, prev_task)] = int(
                            target._current_seed_index
                        )

                    # ---- Look up my_task's saved cursor (if any) and feed
                    # it INTO set_task so the cursor is applied BEFORE the
                    # VectorEnv is pivoted. Doing it after set_task() is too
                    # late: _init_reset_state_ids has already reset the
                    # cursor to 0 AND drained the first num_group seeds
                    # into reset_state_ids, which SubEnvs have already
                    # setup_task'd against — so a post-pivot write to
                    # _current_seed_index wouldn't take effect until the
                    # next train step. First visit → key absent → pass None
                    # → set_task leaves the fresh cursor=0 alone (matches
                    # previous behavior on cold start).
                    saved = self._per_task_seed_cursor.get((stage_id, my_task))
                    target.set_task(my_task, seed_cursor=saved)
                    # set_task does not touch max_episode_steps (which is an
                    # env-level / not task-level field). Push it explicitly.
                    if hasattr(target, "cfg"):
                        target.cfg.max_episode_steps = mes
                    break
                if hasattr(target, "env"):
                    target = target.env
                else:
                    self.log_warning(
                        f"set_task: stage {stage_id} env has no set_task; "
                        f"skipping multi-task switch on this stage."
                    )
                    break

        # Remember which task this rank is running for the next call so we
        # can save its cursor before switching away.
        self._prev_step_task = my_task

        self.log_info(
            f"[multitask] rank={self._rank} task={my_task} (counter={my_counter}) "
            f"group_id={payload['group_id']} n_chunks={n_chunks} "
            f"max_steps_per_rollout_epoch={msrpe} max_episode_steps={mes}"
        )
        # Return the horizon payload so the runner (rank 0's return value) can
        # forward it to the rollout worker. Non-0 ranks' return values are
        # ignored by the runner.
        return {
            "task": my_task,
            "counter": my_counter,
            "n_train_chunk_steps": n_chunks,
            "max_steps_per_rollout_epoch": msrpe,
            "max_episode_steps": mes,
            "group_id": payload["group_id"],
        }

    def update_env_cfg(self):
        if not self.only_eval:
            # train env
            train_override_cfgs = self.cfg.env.train.get("override_cfgs", None)
            if train_override_cfgs is not None:
                assert len(train_override_cfgs) > self._rank, (
                    f"{len(train_override_cfgs)=} > {self._rank=}"
                )

                general_train_override_cfg = OmegaConf.to_container(
                    self.cfg.env.train.get("override_cfg", {}), resolve=True
                )
                override_cfg = OmegaConf.to_container(
                    train_override_cfgs[self._rank], resolve=True
                ).copy()

                base_cfg = {}
                base_cfg = update_nested_cfg(base_cfg, general_train_override_cfg)
                base_cfg = update_nested_cfg(base_cfg, override_cfg)
                setattr(self.cfg.env.train, "override_cfg", OmegaConf.create(base_cfg))
        self._inject_realworld_reward_cfg(self.cfg.env.train)
        eval_override_cfgs = self.cfg.env.eval.get("override_cfgs", None)
        if eval_override_cfgs is not None:
            assert len(eval_override_cfgs) > self._rank, (
                f"{len(eval_override_cfgs)=} > {self._rank=}"
            )

            general_eval_override_cfg = OmegaConf.to_container(
                self.cfg.env.eval.get("override_cfg", {}), resolve=True
            )
            eval_override_cfg = OmegaConf.to_container(
                eval_override_cfgs[self._rank], resolve=True
            ).copy()
            base_eval_cfg = {}
            base_eval_cfg = update_nested_cfg(base_eval_cfg, general_eval_override_cfg)
            base_eval_cfg = update_nested_cfg(base_eval_cfg, eval_override_cfg)
            setattr(self.cfg.env.eval, "override_cfg", OmegaConf.create(base_eval_cfg))
        self._inject_realworld_reward_cfg(self.cfg.env.eval)

    def _inject_realworld_reward_cfg(self, env_cfg: DictConfig):
        if not (self.use_reward_model and self.use_realworld_reward):
            return
        if env_cfg.env_type != "realworld":
            return

        reward_placements = self._component_placement.get_strategy(
            "reward"
        ).get_placement(Cluster())
        assert len(reward_placements) > 0, (
            "Reward placement must contain at least one worker."
        )
        reward_placement = reward_placements[0]
        reward_hardware_ranks = self._component_placement.get_hardware_ranks("reward")
        assert len(reward_hardware_ranks) > 0, (
            "Reward placement must contain at least one hardware rank."
        )

        override_cfg = OmegaConf.to_container(
            env_cfg.get("override_cfg", {}), resolve=True
        )
        override_cfg["use_reward_model"] = True
        override_cfg["reward_worker_cfg"] = OmegaConf.to_container(
            self.cfg.reward, resolve=True
        )
        override_cfg["reward_worker_hardware_rank"] = reward_hardware_ranks[0]
        override_cfg["reward_worker_node_rank"] = reward_placement.cluster_node_rank
        override_cfg["reward_worker_node_group"] = reward_placement.node_group_label
        override_cfg["reward_image_key"] = env_cfg.main_image_key
        setattr(env_cfg, "override_cfg", OmegaConf.create(override_cfg))

    def _setup_env_and_wrappers(self, env_cls, env_cfg, num_envs_per_stage: int):
        env_list = []

        for stage_id in range(self.stage_num):
            env = env_cls(
                cfg=env_cfg,
                num_envs=num_envs_per_stage,
                seed_offset=self._rank * self.stage_num + stage_id,
                total_num_processes=self._world_size * self.stage_num,
                worker_info=self.worker_info,
            )
            if env_cfg.video_cfg.save_video:
                env = RecordVideo(env, env_cfg.video_cfg)
            if env_cfg.get("data_collection", None) and getattr(
                env_cfg.data_collection, "enabled", False
            ):
                from rlinf.envs.wrappers import CollectEpisode

                env = CollectEpisode(
                    env,
                    save_dir=env_cfg.data_collection.save_dir,
                    rank=self._rank,
                    num_envs=num_envs_per_stage,
                    export_format=getattr(
                        env_cfg.data_collection, "export_format", "pickle"
                    ),
                    robot_type=getattr(env_cfg.data_collection, "robot_type", "panda"),
                    fps=getattr(env_cfg.data_collection, "fps", 10),
                    only_success=getattr(
                        env_cfg.data_collection, "only_success", False
                    ),
                    stats_sample_ratio=getattr(
                        env_cfg.data_collection, "stats_sample_ratio", 0.1
                    ),
                    finalize_interval=getattr(
                        env_cfg.data_collection, "finalize_interval", 100
                    ),
                )
            env_list.append(env)
        return env_list

    def _setup_dst_rank_map(self) -> dict[str, list[tuple[int, int]]]:
        """Compute destination rank map for this env worker.

        This mapping supports both one-to-many and many-to-one env/rollout/reward layouts.
        The returned ranks are used as communication counterparts for both sending
        env outputs and receiving results from rollout and reward workers.

        Returns:
            Destination rank map for this env worker.
            The key is the channel name (e.g. "rollout_train", "reward_train", "rollout_eval"), and the value is a ordered list of tuples of (dst_rank, batch_size).
        """
        dst_rank_map = {}
        if not self.only_eval:
            dst_rank_map = {
                "rollout_train": CommMapper.get_dst_ranks(
                    batch_size=self.cfg.env.train.total_num_envs // self.stage_num,
                    src_world_size=self._component_placement.get_world_size("env"),
                    dst_world_size=self._component_placement.get_world_size("rollout"),
                    src_rank=self._rank,
                ),
            }
            if self.cfg.get("reward", {}).get("use_reward_model", False):
                dst_rank_map.update(
                    {
                        "reward_train": CommMapper.get_dst_ranks(
                            batch_size=self.cfg.env.train.total_num_envs
                            // self.stage_num,
                            src_world_size=self._component_placement.get_world_size(
                                "env"
                            ),
                            dst_world_size=self._component_placement.get_world_size(
                                "reward"
                            ),
                            src_rank=self._rank,
                        ),
                    }
                )

        if self.enable_eval:
            dst_rank_map.update(
                {
                    "rollout_eval": CommMapper.get_dst_ranks(
                        batch_size=self.cfg.env.eval.total_num_envs // self.stage_num,
                        src_world_size=self._component_placement.get_world_size("env"),
                        dst_world_size=self._component_placement.get_world_size(
                            "rollout"
                        ),
                        src_rank=self._rank,
                    ),
                }
            )
        return dst_rank_map

    def _setup_src_rank_map(self) -> dict[str, list[tuple[int, int]]]:
        """Compute source rank map for this env worker.

        This mapping supports both one-to-many and many-to-one env/rollout/reward layouts.
        The returned ranks are used as communication counterparts for both receiving results from rollout and reward workers and sending action chunks.

        Returns:
            Source rank map for this env worker.
            The key is the channel name (e.g. "rollout_train", "reward_train", "rollout_eval"), and the value is a ordered list of tuples of (src_rank, batch_size).
        """
        src_rank_map = {}
        if not self.only_eval:
            src_rank_map = {
                "rollout_train": CommMapper.get_src_ranks(
                    batch_size=self.cfg.env.train.total_num_envs // self.stage_num,
                    src_world_size=self._component_placement.get_world_size("rollout"),
                    dst_world_size=self._component_placement.get_world_size("env"),
                    dst_rank=self._rank,
                ),
            }
            if self.cfg.get("reward", {}).get("use_reward_model", False):
                src_rank_map.update(
                    {
                        "reward_train": CommMapper.get_src_ranks(
                            batch_size=self.cfg.env.train.total_num_envs
                            // self.stage_num,
                            src_world_size=self._component_placement.get_world_size(
                                "reward"
                            ),
                            dst_world_size=self._component_placement.get_world_size(
                                "env"
                            ),
                            dst_rank=self._rank,
                        ),
                    }
                )
        if self.enable_eval:
            src_rank_map.update(
                {
                    "rollout_eval": CommMapper.get_src_ranks(
                        batch_size=self.cfg.env.eval.total_num_envs // self.stage_num,
                        src_world_size=self._component_placement.get_world_size(
                            "rollout"
                        ),
                        dst_world_size=self._component_placement.get_world_size("env"),
                        dst_rank=self._rank,
                    ),
                }
            )
        return src_rank_map

    def _init_env(self):
        for i in range(self.stage_num):
            if self.cfg.env.train.auto_reset:
                extracted_obs, _ = self.env_list[i].reset()
                self.last_obs_list.append(extracted_obs)
                self.last_intervened_info_list.append((None, None))
            if self.enable_offload and hasattr(self.env_list[i], "offload"):
                self.env_list[i].offload()

    @Worker.timer("env_interact_step")
    def env_interact_step(
        self,
        chunk_actions: torch.Tensor,
        stage_id: int,
        per_env_steps: torch.Tensor | None = None,
    ) -> tuple[EnvOutput, dict[str, Any]]:
        """
        This function is used to interact with the environment.
        """
        chunk_actions = prepare_actions(
            raw_chunk_actions=chunk_actions,
            env_type=self.cfg.env.train.env_type,
            model_type=self.cfg.actor.model.model_type,
            num_action_chunks=self.cfg.actor.model.num_action_chunks,
            action_dim=self.cfg.actor.model.action_dim,
            policy=self.cfg.actor.model.get("policy_setup", None),
            wm_env_type=self.cfg.env.train.get("wm_env_type", None),
        )
        env_info = {}

        obs_list, chunk_rewards, chunk_terminations, chunk_truncations, infos_list = (
            self.env_list[stage_id].chunk_step(
                chunk_actions, per_env_steps=per_env_steps
            )
        )
        if isinstance(obs_list, (list, tuple)):
            extracted_obs = obs_list[-1] if obs_list else None
        if isinstance(infos_list, (list, tuple)):
            infos = infos_list[-1] if infos_list else None
        chunk_dones = torch.logical_or(chunk_terminations, chunk_truncations)
        final_obs = (
            self._build_chunk_final_obs(obs_list, infos_list)
            if self.use_external_reward_model
            else infos["final_observation"]
            if isinstance(infos, dict) and "final_observation" in infos
            else None
        )
        if not self.cfg.env.train.auto_reset:
            if self.cfg.env.train.ignore_terminations:
                if chunk_truncations[:, -1].any():
                    assert chunk_truncations[:, -1].all()
                    if "episode" in infos:
                        for key in infos["episode"]:
                            env_info[key] = infos["episode"][key].cpu()
            else:
                if "episode" in infos:
                    for key in infos["episode"]:
                        env_info[key] = infos["episode"][key].cpu()
        elif chunk_dones.any():
            if "final_info" in infos:
                final_info = infos["final_info"]
                for key in final_info["episode"]:
                    env_info[key] = final_info["episode"][key][chunk_dones[:, -1]].cpu()

        intervene_actions = (
            infos["intervene_action"] if "intervene_action" in infos else None
        )
        intervene_flags = infos["intervene_flag"] if "intervene_flag" in infos else None
        if self.cfg.env.train.auto_reset and chunk_dones.any():
            if "intervene_action" in infos["final_info"]:
                intervene_actions = infos["final_info"]["intervene_action"]
                intervene_flags = infos["final_info"]["intervene_flag"]

        env_output = EnvOutput(
            obs=extracted_obs,
            final_obs=final_obs,
            rewards=chunk_rewards,
            dones=chunk_dones,
            terminations=chunk_terminations,
            truncations=chunk_truncations,
            intervene_actions=intervene_actions,
            intervene_flags=intervene_flags,
            valid_mask=(
                infos.get("chunk_valid_mask")
                if isinstance(infos, dict)
                else None
            ),
        )
        return env_output, env_info

    def env_evaluate_step(
        self,
        raw_actions: torch.Tensor,
        stage_id: int,
        per_env_steps: torch.Tensor | None = None,
        is_last_eval_step: bool = False,
    ) -> tuple[EnvOutput, dict[str, Any]]:
        """
        This function is used to evaluate the environment.
        """
        chunk_actions = prepare_actions(
            raw_chunk_actions=raw_actions,
            env_type=self.cfg.env.eval.env_type,
            model_type=self.cfg.actor.model.model_type,
            num_action_chunks=self.cfg.actor.model.num_action_chunks,
            action_dim=self.cfg.actor.model.action_dim,
            policy=self.cfg.actor.model.get("policy_setup", None),
            wm_env_type=self.cfg.env.eval.get("wm_env_type", None),
        )
        env_info = {}

        # ---- Sim chunk_step latency timing (eval) ----
        _sim_timing_on = bool(
            self.cfg.runner.get("profile_eval_timing", False)
        )
        if _sim_timing_on:
            _sim_t0 = time.perf_counter()
        obs_list, _, chunk_terminations, chunk_truncations, infos_list = (
            self.eval_env_list[stage_id].chunk_step(
                chunk_actions, per_env_steps=per_env_steps
            )
        )
        if _sim_timing_on:
            _sim_t1 = time.perf_counter()
            _sim_num_envs = chunk_actions.shape[0]
            _sim_chunk_len = chunk_actions.shape[1]
            if per_env_steps is None:
                _sim_steps_str = f"steps_per_env={_sim_chunk_len}"
            else:
                _pes = (
                    per_env_steps.detach().cpu().tolist()
                    if isinstance(per_env_steps, torch.Tensor)
                    else list(per_env_steps)
                )
                _sim_steps_str = f"steps_per_env={_pes}"
            self.log_info(
                f"[sim_chunk] mode=eval stage={stage_id} "
                f"num_envs={_sim_num_envs} chunk_len={_sim_chunk_len} "
                f"{_sim_steps_str} "
                f"wall={(_sim_t1 - _sim_t0) * 1000:.2f}ms "
                f"per_env={((_sim_t1 - _sim_t0) * 1000 / max(_sim_num_envs, 1)):.2f}ms"
            )
        if isinstance(obs_list, (list, tuple)):
            extracted_obs = obs_list[-1] if obs_list else None
        if isinstance(infos_list, (list, tuple)):
            infos = infos_list[-1] if infos_list else None
        chunk_dones = torch.logical_or(chunk_terminations, chunk_truncations)
        final_obs = (
            self._build_chunk_final_obs(obs_list, infos_list)
            if self.use_external_reward_model
            else infos["final_observation"]
            if isinstance(infos, dict) and "final_observation" in infos
            else None
        )

        current_dones = chunk_dones.any(dim=1)  # [num_envs] bool
        prev = self.eval_prev_done[stage_id]
        newly_done = current_dones & ~prev.to(current_dones.device)
        self.eval_prev_done[stage_id] = current_dones.clone()

        # Flush mask:
        #   - Normally: envs that just transitioned to done this chunk.
        #   - On the last eval chunk: also include any env that has never been
        #     done throughout the whole eval loop (length head may pick small
        #     chunks so the env never reaches max_episode_steps and never
        #     truncates). Without this flush, their episode metrics would be
        #     silently dropped.
        flush_mask = newly_done
        if is_last_eval_step:
            never_done = ~prev.to(current_dones.device) & ~current_dones
            flush_mask = newly_done | never_done

        if flush_mask.any():
            if "final_info" in infos:
                final_info = infos["final_info"]
                for key in final_info["episode"]:
                    # final_info only has the just-reset envs' final stats;
                    # for never-done envs, fall back to current infos["episode"].
                    if is_last_eval_step and "episode" in infos:
                        merged = infos["episode"][key].clone()
                        # Overwrite reset envs with their pre-reset final stats.
                        nd_mask = newly_done.to(merged.device)
                        if nd_mask.any():
                            merged[nd_mask] = final_info["episode"][key][nd_mask].to(
                                merged.dtype
                            )
                        env_info[key] = merged[flush_mask].cpu()
                    else:
                        env_info[key] = final_info["episode"][key][flush_mask].cpu()
            elif "episode" in infos:
                for key in infos["episode"]:
                    env_info[key] = infos["episode"][key][flush_mask].cpu()

        env_output = EnvOutput(
            obs=extracted_obs,
            final_obs=final_obs,
            dones=chunk_dones,
            terminations=chunk_terminations,
            truncations=chunk_truncations,
            valid_mask=(
                infos.get("chunk_valid_mask")
                if isinstance(infos, dict)
                else None
            ),
        )
        return env_output, env_info

    def _build_chunk_final_obs(self, obs_list, infos_list):
        """Build per-env terminal observations for a whole chunk.

        Matches the old wrapper semantics:
        - default to the last rollout observation for each env
        - if an env terminated earlier in the chunk, replace that env's observation
          with the true `final_observation` captured at that substep
        """
        if not isinstance(obs_list, (list, tuple)) or len(obs_list) == 0:
            return None

        last_obs = obs_list[-1]
        if not isinstance(last_obs, dict):
            return None

        merged_final_obs = copy_dict_tensor(last_obs)

        if not isinstance(infos_list, (list, tuple)):
            return merged_final_obs

        for step_infos in infos_list:
            if not isinstance(step_infos, dict):
                continue
            if (
                "final_observation" not in step_infos
                or "_final_observation" not in step_infos
            ):
                continue

            final_obs = step_infos["final_observation"]
            reset_mask = step_infos["_final_observation"]
            if final_obs is None or reset_mask is None:
                continue
            reset_mask = (
                reset_mask.detach().cpu().numpy()
                if isinstance(reset_mask, torch.Tensor)
                else np.asarray(reset_mask)
            )
            done_mask = (
                reset_mask.any(axis=-1)
                if reset_mask.ndim > 1
                else reset_mask.astype(bool)
            )
            if not done_mask.any():
                continue

            for key, value in merged_final_obs.items():
                if key not in final_obs:
                    continue

                final_value = final_obs[key]
                if isinstance(value, torch.Tensor) and isinstance(
                    final_value, torch.Tensor
                ):
                    dst_mask = torch.as_tensor(done_mask, device=value.device)
                    src_mask = dst_mask.to(device=final_value.device)
                    merged_final_obs[key][dst_mask] = final_value[src_mask]
                elif isinstance(value, np.ndarray) and isinstance(
                    final_value, np.ndarray
                ):
                    merged_final_obs[key][done_mask] = final_value[done_mask]

        return merged_final_obs

    def _derive_per_env_steps(
        self, forward_inputs: dict[str, torch.Tensor] | None
    ) -> torch.Tensor | None:
        """Derive per-env execute steps [B] from a rollout_result's forward_inputs.

        Looks for ``length_class: [B]`` and ``length_execute_steps: [B, Q]`` keys
        produced by ``ActionChunkLengthHead``. Returns ``None`` when either key
        is absent (length head disabled / legacy rollout), in which case env
        will run the full chunk.
        """
        if not forward_inputs:
            return None
        length_class = forward_inputs.get("length_class")
        execute_steps = forward_inputs.get("length_execute_steps")
        if length_class is None or execute_steps is None:
            return None
        if not isinstance(length_class, torch.Tensor) or not isinstance(
            execute_steps, torch.Tensor
        ):
            return None
        # length_class: [B] long; execute_steps: [B, Q] long (broadcast at rollout)
        length_class_long = length_class.detach().to(torch.long).cpu()
        execute_steps_long = execute_steps.detach().to(torch.long).cpu()
        if execute_steps_long.dim() == 1:
            execute_steps_long = execute_steps_long.unsqueeze(0).expand(
                length_class_long.shape[0], -1
            )
        per_env_steps = execute_steps_long.gather(
            1, length_class_long.unsqueeze(1)
        ).squeeze(1)
        return per_env_steps

    def recv_chunk_actions(self, input_channel: Channel, mode="train") -> np.ndarray:
        """Receive and merge chunked actions for the current env worker.

        The method fetches one action shard from each mapped rollout source rank
        under a deterministic channel key pattern and concatenates them on the
        batch dimension.

        Args:
            input_channel: Channel carrying rollout->env action chunks.
            mode: Rollout mode, either ``"train"`` or ``"eval"``.

        Returns:
            Concatenated action chunk array with shape ``[num_envs_per_stage, ...]``.
        """
        assert mode in ["train", "eval"], f"{mode=} is not supported"
        src_ranks_and_sizes = self.src_rank_map[f"rollout_{mode}"]
        chunk_action = []
        for src_rank, expected_size in src_ranks_and_sizes:
            action_i = input_channel.get(
                key=CommMapper.build_channel_key(
                    src_rank, self._rank, extra=f"{mode}_actions"
                ),
            )
            if isinstance(action_i, torch.Tensor):
                action_i = action_i.detach().cpu().numpy()
            else:
                action_i = np.asarray(action_i)
            assert action_i.shape[0] == expected_size, (
                f"Expected action shard size {expected_size} from rollout rank {src_rank}, "
                f"got shape {action_i.shape}."
            )
            chunk_action.append(action_i)
        chunk_action = np.concatenate(chunk_action, axis=0)
        expected_total_size = sum(size for _, size in src_ranks_and_sizes)
        assert chunk_action.shape[0] == expected_total_size, (
            f"Expected concatenated action size {expected_total_size}, got {chunk_action.shape[0]}."
        )
        return chunk_action

    def recv_chunk_length(
        self, input_channel: Channel, mode: str = "eval"
    ) -> torch.Tensor | None:
        """Receive optional per-sample execute steps from rollout for eval.

        Mirrors :meth:`recv_chunk_actions`. Caller must only invoke this when
        the length head is enabled at the rollout side; otherwise the channel
        will not have the matching keys and the call will block.

        Returns:
            per_env_steps: [num_envs_per_stage] long.
        """
        assert mode in ["train", "eval"], f"{mode=} is not supported"
        src_ranks_and_sizes = self.src_rank_map[f"rollout_{mode}"]
        length_classes: list[torch.Tensor] = []
        execute_steps_list: list[torch.Tensor] = []
        for src_rank, expected_size in src_ranks_and_sizes:
            lc = input_channel.get(
                key=CommMapper.build_channel_key(
                    src_rank, self._rank, extra=f"{mode}_length_class"
                ),
            )
            les = input_channel.get(
                key=CommMapper.build_channel_key(
                    src_rank, self._rank, extra=f"{mode}_length_execute_steps"
                ),
            )
            if not isinstance(lc, torch.Tensor):
                lc = torch.as_tensor(lc, dtype=torch.long)
            if not isinstance(les, torch.Tensor):
                les = torch.as_tensor(les, dtype=torch.long)
            assert lc.shape[0] == expected_size, (
                f"Expected length_class shard size {expected_size} from rollout rank "
                f"{src_rank}, got shape {lc.shape}."
            )
            length_classes.append(lc.to(torch.long))
            execute_steps_list.append(les.to(torch.long))
        length_class = torch.cat(length_classes, dim=0)
        execute_steps = torch.cat(execute_steps_list, dim=0)
        if execute_steps.dim() == 1:
            execute_steps = execute_steps.unsqueeze(0).expand(
                length_class.shape[0], -1
            )
        per_env_steps = execute_steps.gather(
            1, length_class.unsqueeze(1)
        ).squeeze(1)
        return per_env_steps

    def _length_head_enabled(self) -> bool:
        """Whether the action-chunk-length head is enabled in config."""
        try:
            return bool(
                self.cfg.actor.model.get("length_head", {}).get("enabled", False)
            )
        except Exception:
            return False

    @Worker.timer("recv_rollout_results")
    def recv_rollout_results(
        self, input_channel: Channel, mode="train"
    ) -> RolloutResult:
        assert mode in ["train", "eval"], f"{mode=} is not supported"
        src_ranks_and_sizes = self.src_rank_map[f"rollout_{mode}"]
        rollout_results: list[RolloutResult] = []

        def _infer_rollout_batch_size(rollout_result: RolloutResult) -> int:
            for field_name in (
                "actions",
                "prev_logprobs",
                "prev_values",
                "bootstrap_values",
                "versions",
            ):
                value = getattr(rollout_result, field_name, None)
                if isinstance(value, torch.Tensor):
                    return value.shape[0]
            if rollout_result.forward_inputs:
                first_tensor = next(iter(rollout_result.forward_inputs.values()))
                if isinstance(first_tensor, torch.Tensor):
                    return first_tensor.shape[0]
            raise ValueError("Cannot infer batch size from rollout result.")

        for src_rank, expected_size in src_ranks_and_sizes:
            rollout_result = input_channel.get(
                key=CommMapper.build_channel_key(
                    src_rank, self._rank, extra=f"{mode}_rollout_results"
                ),
            )

            actual_size = _infer_rollout_batch_size(rollout_result)
            assert actual_size == expected_size, (
                f"Expected rollout result size {expected_size} from rollout rank {src_rank}, "
                f"got batch size {actual_size}."
            )

            rollout_results.append(rollout_result)

        return RolloutResult.merge_rollout_results(rollout_results)

    @Worker.timer("compute_bootstrap_rewards")
    def compute_bootstrap_rewards(
        self,
        env_output: EnvOutput,
        bootstrap_values: torch.Tensor | None,
        reward_model_output: torch.Tensor | None,
    ) -> torch.Tensor | None:
        rewards = env_output.rewards
        if rewards is None:
            return None

        if reward_model_output is not None:
            reward_model_output = reward_model_output.to(rewards.dtype)
            rewards = (
                self.env_reward_weight * rewards
                + self.reward_weight * reward_model_output
            )

        adjusted_rewards = rewards.clone()
        if (
            bootstrap_values is None
            or not self.cfg.env.train.auto_reset
            or env_output.dones is None
        ):
            return adjusted_rewards

        bootstrap_type = self.cfg.algorithm.get("bootstrap_type", "standard")
        if bootstrap_type == "standard":
            last_step_truncations = env_output.truncations[:, -1]
        else:
            last_step_truncations = env_output.dones[:, -1]

        if not last_step_truncations.any():
            return adjusted_rewards

        final_values = torch.zeros_like(adjusted_rewards[:, -1], dtype=torch.float32)
        final_values[last_step_truncations] = (
            bootstrap_values[last_step_truncations].reshape(-1).to(torch.float32)
        )
        adjusted_rewards[:, -1] += self.cfg.algorithm.gamma * final_values
        return adjusted_rewards

    def finish_rollout(self, mode="train"):
        # reset
        if mode == "train":
            for i in range(self.stage_num):
                if self.cfg.env.train.video_cfg.save_video and isinstance(
                    self.env_list[i], RecordVideo
                ):
                    self.env_list[i].flush_video()
                self.env_list[i].update_reset_state_ids()
        elif mode == "eval":
            for i in range(self.stage_num):
                if self.cfg.env.eval.video_cfg.save_video and isinstance(
                    self.eval_env_list[i], RecordVideo
                ):
                    self.eval_env_list[i].flush_video()
                if not self.cfg.env.eval.auto_reset:
                    self.eval_env_list[i].update_reset_state_ids()

    def send_env_batch(
        self,
        rollout_channel: Channel,
        env_batch: dict[str, Any],
        mode: Literal["train", "eval"] = "train",
    ) -> None:
        """Send split env batches to mapped rollout ranks.

        Each destination rank receives one split batch via a stable key built from
        ``src_rank``, ``dst_rank`` and ``mode``.

        Args:
            rollout_channel: Channel carrying env->rollout outputs.
            env_batch: Env output dictionary for one pipeline stage.
            mode: Rollout mode, either ``"train"`` or ``"eval"``.
        """
        assert mode in ["train", "eval"], f"{mode=} is not supported"
        dst_ranks_and_sizes = self.dst_rank_map[f"rollout_{mode}"]
        split_sizes = [size for _, size in dst_ranks_and_sizes]
        env_batches = split_dict(env_batch, split_sizes)
        for (rank, _), env_batch_i in zip(dst_ranks_and_sizes, env_batches):
            rollout_channel.put(
                item=env_batch_i,
                key=CommMapper.build_channel_key(self._rank, rank, extra=f"{mode}_obs"),
            )

    def send_reward_input(
        self,
        send_channel: Channel,
        reward_input: dict[str, torch.Tensor],
        mode: Literal["train", "eval"] = "train",
    ):
        dst_ranks_and_sizes = self.dst_rank_map[f"reward_{mode}"]
        split_sizes = [size for _, size in dst_ranks_and_sizes]
        reward_input_batches = split_dict(reward_input, split_sizes)
        for (rank, _), reward_input_i in zip(dst_ranks_and_sizes, reward_input_batches):
            send_channel.put(
                item=reward_input_i,
                key=CommMapper.build_channel_key(
                    self._rank, rank, extra=f"{mode}_reward_input"
                ),
                async_op=True,
            )

    @Worker.timer("recv_reward_results")
    def recv_reward_results(self, recv_channel: Channel) -> torch.Tensor:
        reward_results: list[torch.Tensor] = []
        src_ranks_and_sizes = self.src_rank_map["reward_train"]
        for src_rank, expected_size in src_ranks_and_sizes:
            rewards = recv_channel.get(
                key=CommMapper.build_channel_key(
                    src_rank, self._rank, extra="reward_output"
                ),
            )
            actual_size = rewards.shape[0]
            assert actual_size == expected_size, (
                f"Expected reward result size {expected_size} from reward rank {src_rank}, "
                f"got batch size {actual_size}."
            )
            reward_results.append(rewards)
        return torch.cat(reward_results, dim=0)

    @Worker.timer("get_reward_model_output")
    def get_reward_model_output(
        self,
        env_output: EnvOutput,
        send_channel: Channel,
        recv_channel: Channel,
        last_run: bool = False,
    ):
        if self.reward_mode == "per_step":
            reward_input_obs = (
                env_output.final_obs
                if env_output.final_obs is not None
                else env_output.obs
            )
        elif self.reward_mode == "terminal" and env_output.final_obs is not None:
            reward_input_obs = env_output.final_obs
        else:
            return None

        reward_input = {"images": reward_input_obs["main_images"]}
        if last_run:
            reward_input.update(
                {
                    "last_run": torch.ones(
                        (self.train_num_envs_per_stage, 1), dtype=torch.bool
                    )
                }
            )
        self.send_reward_input(send_channel=send_channel, reward_input=reward_input)
        reward_output = self.recv_reward_results(recv_channel=recv_channel)
        if self.reward_mode != "terminal" or reward_output is None:
            return reward_output
        return self._scatter_terminal_reward_output(
            env_output=env_output, reward_output=reward_output
        )

    def _scatter_terminal_reward_output(
        self,
        env_output: EnvOutput,
        reward_output: torch.Tensor,
    ) -> torch.Tensor:
        if env_output.rewards is None or env_output.dones is None:
            return reward_output

        done_envs = env_output.dones.any(dim=1)
        sparse_rewards = torch.zeros_like(env_output.rewards, dtype=reward_output.dtype)
        if not done_envs.any():
            return sparse_rewards

        done_steps = env_output.dones.to(torch.int64).argmax(dim=1)
        sparse_rewards[done_envs, done_steps[done_envs]] = (
            reward_output[done_envs].reshape(-1).to(sparse_rewards.dtype)
        )
        return sparse_rewards

    def bootstrap_step(self) -> list[EnvOutput]:
        def get_zero_dones() -> torch.Tensor:
            return (
                torch.zeros((self.train_num_envs_per_stage,), dtype=bool)
                .unsqueeze(1)
                .repeat(1, self.cfg.actor.model.num_action_chunks)
            )

        env_outputs: list[EnvOutput] = []
        if not self.cfg.env.train.auto_reset:
            for stage_id in range(self.stage_num):
                self.env_list[stage_id].is_start = True
                extracted_obs, infos = self.env_list[stage_id].reset()
                dones = get_zero_dones()
                terminations = dones.clone()
                truncations = dones.clone()

                env_output = EnvOutput(
                    obs=extracted_obs,
                    dones=dones,
                    terminations=terminations,
                    truncations=truncations,
                    final_obs=infos["final_observation"]
                    if "final_observation" in infos
                    else None,
                    intervene_actions=None,
                    intervene_flags=None,
                )
                env_outputs.append(env_output)
        else:
            dones = get_zero_dones()
            terminations = dones.clone()
            truncations = dones.clone()

            for stage_id in range(self.stage_num):
                env_output = EnvOutput(
                    obs=self.last_obs_list[stage_id],
                    rewards=None,
                    dones=dones,
                    terminations=terminations,
                    truncations=truncations,
                    intervene_actions=self.last_intervened_info_list[stage_id][0],
                    intervene_flags=self.last_intervened_info_list[stage_id][1],
                )
                env_outputs.append(env_output)

        return env_outputs

    def record_env_metrics(
        self, env_metrics: dict[str, list], env_info: dict[str, Any], epoch: int
    ):
        for key, value in env_info.items():
            if (
                not self.cfg.env.train.auto_reset
                and not self.cfg.env.train.ignore_terminations
            ):
                if key in env_metrics and len(env_metrics[key]) > epoch:
                    env_metrics[key][epoch] = value
                else:
                    env_metrics[key].append(value)
            else:
                env_metrics[key].append(value)

    def store_last_obs_and_intervened_info(self, env_output_list: list[EnvOutput]):
        self.last_obs_list = [env_output.obs for env_output in env_output_list]
        self.last_intervened_info_list = [
            (env_output.intervene_actions, env_output.intervene_flags)
            for env_output in env_output_list
        ]

    async def send_rollout_trajectories(
        self, rollout_result: EmbodiedRolloutResult, channel: Channel
    ):
        trajectories: Trajectory = rollout_result.to_splited_trajectories(
            self.actor_split_num
        )
        for trajectory in trajectories:
            channel.put(trajectory, async_op=True)

    @Worker.timer("run_interact_once")
    async def _run_interact_once(
        self,
        input_channel: Channel,
        rollout_channel: Channel,
        reward_channel: Channel | None,
        actor_channel: Channel | None,
        *,
        cooperative_yield: bool,
    ) -> dict[str, torch.Tensor]:
        self.rollout_results: list[EmbodiedRolloutResult] = [
            EmbodiedRolloutResult(
                max_episode_length=self.cfg.env.train.max_episode_steps,
            )
            for _ in range(self.stage_num)
        ]
        env_metrics = defaultdict(list)

        for epoch in range(self.rollout_epoch):
            env_outputs = self.bootstrap_step()
            for stage_id in range(self.stage_num):
                env_output: EnvOutput = env_outputs[stage_id]
                env_batch = env_output.to_dict()
                self.send_env_batch(
                    rollout_channel,
                    {
                        "obs": env_batch["obs"],
                        "final_obs": env_batch["final_obs"],
                    },
                )

            for chunk_step_idx in range(self.n_train_chunk_steps):
                for stage_id in range(self.stage_num):
                    if cooperative_yield:
                        await asyncio.sleep(0)

                    env_output = env_outputs[stage_id]
                    curr_obs = env_output.obs
                    if env_output.intervene_actions is not None:
                        self.rollout_results[stage_id].update_last_actions(
                            env_output.intervene_actions,
                            env_output.intervene_flags,
                        )

                    reward_model_output = None
                    if reward_channel is not None and chunk_step_idx != 0:
                        reward_model_output = self.get_reward_model_output(
                            env_output,
                            send_channel=reward_channel,
                            recv_channel=input_channel,
                        )
                        if reward_model_output is not None:
                            env_metrics["reward_model_output"].append(
                                reward_model_output.detach().float().reshape(-1).cpu()
                            )

                    rollout_result = self.recv_rollout_results(
                        input_channel, mode="train"
                    )
                    rewards = self.compute_bootstrap_rewards(
                        env_output, rollout_result.bootstrap_values, reward_model_output
                    )
                    chunk_step_result = ChunkStepResult(
                        actions=rollout_result.forward_inputs.get("action", None),
                        prev_logprobs=rollout_result.prev_logprobs
                        if self.collect_prev_infos
                        else None,
                        prev_values=rollout_result.prev_values
                        if self.collect_prev_infos
                        else None,
                        forward_inputs=rollout_result.forward_inputs,
                        versions=rollout_result.versions,
                        dones=env_output.dones,
                        truncations=env_output.truncations,
                        terminations=env_output.terminations,
                        rewards=rewards,
                        valid_mask=env_output.valid_mask,
                    )
                    self.rollout_results[stage_id].append_step_result(chunk_step_result)
                    if rollout_result.save_flags is not None:
                        self.rollout_results[stage_id].mark_last_step_with_flags(
                            rollout_result.save_flags
                        )

                    per_env_steps = self._derive_per_env_steps(
                        rollout_result.forward_inputs
                    )
                    env_output, env_info = self.env_interact_step(
                        rollout_result.actions, stage_id, per_env_steps=per_env_steps
                    )
                    env_batch = env_output.to_dict()
                    self.send_env_batch(
                        rollout_channel,
                        {
                            "obs": env_batch["obs"],
                            "final_obs": env_batch["final_obs"],
                        },
                    )
                    if self.collect_transitions:
                        next_obs = (
                            env_output.final_obs
                            if env_output.dones.any() and self.cfg.env.train.auto_reset
                            else env_output.obs
                        )
                        self.rollout_results[stage_id].append_transitions(
                            curr_obs, next_obs
                        )

                    env_outputs[stage_id] = env_output
                    self.record_env_metrics(env_metrics, env_info, epoch)

            for stage_id in range(self.stage_num):
                env_output = env_outputs[stage_id]
                if env_output.intervene_actions is not None:
                    self.rollout_results[stage_id].update_last_actions(
                        env_output.intervene_actions,
                        env_output.intervene_flags,
                    )

                reward_model_output = None
                if reward_channel is not None:
                    last_run = epoch == self.rollout_epoch - 1
                    reward_model_output = self.get_reward_model_output(
                        env_output,
                        send_channel=reward_channel,
                        recv_channel=input_channel,
                        last_run=last_run,
                    )
                    if reward_model_output is not None:
                        env_metrics["reward_model_output"].append(
                            reward_model_output.detach().float().reshape(-1).cpu()
                        )
                rollout_result = self.recv_rollout_results(input_channel, mode="train")
                rewards = self.compute_bootstrap_rewards(
                    env_output, rollout_result.bootstrap_values, reward_model_output
                )
                chunk_step_result = ChunkStepResult(
                    prev_values=rollout_result.prev_values
                    if self.collect_prev_infos
                    else None,
                    dones=env_output.dones,
                    truncations=env_output.truncations,
                    terminations=env_output.terminations,
                    rewards=rewards,
                    valid_mask=env_output.valid_mask,
                )
                self.rollout_results[stage_id].append_step_result(chunk_step_result)

            self.store_last_obs_and_intervened_info(env_outputs)
            self.finish_rollout()

        if actor_channel is not None:
            for stage_id in range(self.stage_num):
                await self.send_rollout_trajectories(
                    self.rollout_results[stage_id], actor_channel
                )

        for key, value in env_metrics.items():
            env_metrics[key] = torch.cat(value, dim=0).contiguous().cpu()

        return env_metrics

    @Worker.timer("interact")
    async def interact(
        self,
        input_channel: Channel,
        rollout_channel: Channel,
        reward_channel: Channel | None,
        actor_channel: Channel | None = None,
    ):
        # breakpoint()
        env_metrics = await self._run_interact_once(
            input_channel,
            rollout_channel,
            reward_channel,
            actor_channel,
            cooperative_yield=False,
        )

        for env in self.env_list:
            if self.enable_offload and hasattr(env, "offload"):
                env.offload()

        return env_metrics

    def _inference_stats_open(self, eval_tag: str | None) -> None:
        """Open the per-rank JSONL sink under <log_path>/inference_stats/.

        Lazy: only called when ``collect_inference_stats`` is on. One file per
        rank per evaluate() call; appends across epochs within the call. The
        ``eval_tag`` (when present) is folded into the filename so consecutive
        eval rounds within a single training run don't overwrite each other.
        """
        if not self.collect_inference_stats:
            return
        save_dir = os.path.join(
            str(self.cfg.runner.logger.log_path), "inference_stats"
        )
        os.makedirs(save_dir, exist_ok=True)
        tag = f"_{eval_tag}" if eval_tag else ""
        path = os.path.join(save_dir, f"rank{self._rank:04d}{tag}.jsonl")
        self._inference_stats_fp = open(path, "a", buffering=1)  # line-buffered
        self.log_info(f"[inference_stats] writing per-episode stats to {path}")

    def _inference_stats_close(self) -> None:
        if self._inference_stats_fp is not None:
            try:
                self._inference_stats_fp.flush()
                self._inference_stats_fp.close()
            finally:
                self._inference_stats_fp = None

    def _inference_stats_reset_epoch(
        self, stage_id: int, num_envs: int
    ) -> dict[str, Any]:
        """Build a fresh per-epoch state dict for one pipeline stage.

        ``done`` flips True the first time an env reports `dones.any()` within
        the epoch; once True the env stops accumulating (we only record the
        FIRST episode per env per epoch — multi-episode tracking would require
        identity tracking across auto_resets that the env doesn't expose).
        """
        return {
            "stage_id": stage_id,
            "num_envs": num_envs,
            # `done` = terminations | truncations (cumulative). Used to FREEZE
            # an env's counters once its first episode ends — required under
            # auto_reset=True so a truncated env's auto-reset re-rollout
            # doesn't keep accruing to the same slot.
            "done": torch.zeros(num_envs, dtype=torch.bool),
            # `terminated` = terminations only (cumulative). Used only for
            # the ended_via label, so we can tell "real task end" apart from
            # "hit the time horizon". Don't use this for freezing — failed
            # episodes would never freeze.
            "terminated": torch.zeros(num_envs, dtype=torch.bool),
            "n_inferences": torch.zeros(num_envs, dtype=torch.long),
            "total_steps": torch.zeros(num_envs, dtype=torch.long),
            "per_chunk_actions": [[] for _ in range(num_envs)],
            "seeds": [None] * num_envs,  # populated post-reset via _capture_seeds
        }

    def _inference_stats_capture_seeds(
        self, state: dict[str, Any], obs: dict[str, Any] | None
    ) -> None:
        """Pull per-env seeds from a post-reset obs dict into ``state['seeds']``.

        ``obs['env_seeds']`` is the canonical per-env seed tensor exposed by
        the embodied envs (RoboTwin, ManiSkill, etc.) and is what
        ``MultiStepRolloutWorker._collect_eval_chunk`` reads to label the
        per-episode npy files. We mirror that source so the JSONL and the
        npy dataset stay consistent.
        """
        if not self.collect_inference_stats or obs is None:
            return
        seeds_t = obs.get("env_seeds") if isinstance(obs, dict) else None
        if seeds_t is None:
            return
        try:
            seeds_list = seeds_t.detach().cpu().to(torch.long).tolist()
        except AttributeError:
            seeds_list = [int(s) for s in seeds_t]
        n = min(len(seeds_list), state["num_envs"])
        for i in range(n):
            state["seeds"][i] = int(seeds_list[i])

    def _inference_stats_update(
        self,
        state: dict[str, Any],
        per_env_steps: torch.Tensor | None,
        env_output: EnvOutput,
        num_action_chunks: int,
    ) -> None:
        """Record one chunk of inference for every still-active env in this stage.

        Action count per env = per_env_steps (length head) OR num_action_chunks
        (no length head). Real consumed steps come from valid_mask when the
        env provides one (it gets shorter than the action count if the env
        truncated mid-chunk on done); otherwise we trust the action count.
        Post-update, any env whose ``dones[:, k]`` fires this chunk is marked
        done so its counters freeze at the episode boundary; ``terminated``
        is tracked separately (terminations only) to label ended_via at flush
        time without conflating "task ended" with "horizon hit".
        """
        if not self.collect_inference_stats:
            return

        num_envs = state["num_envs"]
        active = ~state["done"]
        if not active.any():
            return

        # Per-env requested action count for this chunk
        if per_env_steps is not None:
            req = per_env_steps.detach().cpu().to(torch.long)
        else:
            req = torch.full((num_envs,), int(num_action_chunks), dtype=torch.long)

        # Real consumed steps: prefer valid_mask (per-step bool [B, Q]) since
        # it reflects mid-chunk truncation on done. Fall back to req.
        if env_output.valid_mask is not None:
            consumed = env_output.valid_mask.detach().cpu().to(torch.long).sum(dim=1)
        else:
            consumed = req.clone()

        for i in range(num_envs):
            if not bool(active[i]):
                continue
            state["n_inferences"][i] += 1
            state["total_steps"][i] += int(consumed[i].item())
            state["per_chunk_actions"][i].append(int(req[i].item()))

        # Freeze on dones (terminations | truncations). Without this, a
        # truncated env auto-resets and the next chunk's stats land in the
        # same slot. Tag `terminated` separately so ended_via can distinguish
        # genuine task end from horizon-truncation.
        if env_output.dones is not None:
            ended = env_output.dones.detach().cpu().any(dim=1)
            state["done"] = state["done"] | ended
        if env_output.terminations is not None:
            term = env_output.terminations.detach().cpu().any(dim=1)
            state["terminated"] = state["terminated"] | term

    def _inference_stats_flush_epoch(
        self,
        state: dict[str, Any],
        epoch: int,
        eval_tag: str | None,
    ) -> None:
        """Write one JSON line per env slot for the epoch that just ended.

        ``ended_via`` is ``"success"`` if the env reached a true terminal
        state within the epoch (task done — success/explicit-failure),
        ``"failure"`` otherwise (only truncated, or never done at all).
        """
        if not self.collect_inference_stats or self._inference_stats_fp is None:
            return
        for i in range(state["num_envs"]):
            ended_via = "success" if bool(state["terminated"][i]) else "failure"
            record = {
                "rank": int(self._rank),
                "stage_id": int(state["stage_id"]),
                "env_slot": i,
                "epoch": int(epoch),
                "eval_tag": eval_tag,
                "seed": state["seeds"][i],
                "n_inferences": int(state["n_inferences"][i].item()),
                "total_steps": int(state["total_steps"][i].item()),
                "per_chunk_actions": state["per_chunk_actions"][i],
                "ended_via": ended_via,
            }
            self._inference_stats_fp.write(json.dumps(record) + "\n")

    def evaluate(
        self,
        input_channel: Channel,
        rollout_channel: Channel,
        eval_tag: str | None = None,
    ):
        # breakpoint()
        eval_metrics = defaultdict(list)

        # ---- Inference-stats sink (env.eval.collect_inference_stats) ----
        # Per-stage running state. Assumes env.eval.auto_reset=False (asserted
        # in __init__): each epoch is one independent episode per env, so we
        # reset state per-epoch and flush per-epoch.
        inf_states: list[dict[str, Any]] | None = None
        if self.collect_inference_stats:
            self._inference_stats_open(eval_tag)
            inf_states = [
                self._inference_stats_reset_epoch(
                    stage_id, self.eval_num_envs_per_stage
                )
                for stage_id in range(self.stage_num)
            ]

        # Push the eval_tag into each SubEnv's VectorEnv before any reset()
        # so the per-episode mp4 files get bucketed under
        # <eval_video_save_dir>/<eval_tag>/ instead of overwriting the
        # previous round's videos. Walk through gym.Wrapper.env to reach
        # the underlying RobotwinEnv (it may be wrapped by RecordVideo).
        for stage_id in range(self.stage_num):
            env = self.eval_env_list[stage_id]
            for _ in range(8):  # bounded unwrap to avoid pathological loops
                if hasattr(env, "set_eval_tag"):
                    try:
                        env.set_eval_tag(eval_tag)
                    except Exception as e:
                        self.log_warning(
                            f"set_eval_tag failed on stage {stage_id}: {e}"
                        )
                    break
                if hasattr(env, "env"):
                    env = env.env
                else:
                    break

        for eval_rollout_epoch in range(self.cfg.algorithm.eval_rollout_epoch):
            if self.collect_inference_stats and eval_rollout_epoch > 0:
                # Every epoch is a fresh episode under auto_reset=False;
                # drop the previous epoch's counters before they conflate.
                inf_states = [
                    self._inference_stats_reset_epoch(
                        stage_id, self.eval_num_envs_per_stage
                    )
                    for stage_id in range(self.stage_num)
                ]
            if not self.cfg.env.eval.auto_reset or eval_rollout_epoch == 0:
                for stage_id in range(self.stage_num):
                    self.eval_env_list[stage_id].is_start = True
                    self.eval_prev_done[stage_id] = torch.zeros(
                        self.eval_num_envs_per_stage, dtype=torch.bool
                    )
                    extracted_obs, infos = self.eval_env_list[stage_id].reset()
                    if self.collect_inference_stats:
                        # Capture this epoch's per-env seeds (post-reset) so
                        # records can be cross-referenced with eval-data npys
                        # and per-episode mp4s, which use the same key.
                        self._inference_stats_capture_seeds(
                            inf_states[stage_id], extracted_obs
                        )
                    env_output = EnvOutput(
                        obs=extracted_obs,
                        final_obs=infos["final_observation"]
                        if "final_observation" in infos
                        else None,
                    )
                    env_batch = env_output.to_dict()
                    self.send_env_batch(
                        rollout_channel,
                        {
                            "obs": env_batch["obs"],
                            "final_obs": env_batch["final_obs"],
                        },
                        mode="eval",
                    )

            for eval_step in range(self.n_eval_chunk_steps):
                for stage_id in range(self.stage_num):
                    raw_chunk_actions = self.recv_chunk_actions(
                        input_channel, mode="eval"
                    )
                    per_env_steps = (
                        self.recv_chunk_length(input_channel, mode="eval")
                        if self._length_head_enabled()
                        else None
                    )
                    # first_call eval mode: on the first chunk of every epoch,
                    # force every env to execute only the first f actions of
                    # the received chunk. Overrides length-head output (length
                    # head is expected to be disabled when first_call is on,
                    # but we don't hard-fail to keep the override simple).
                    if (
                        self.eval_first_call_enabled
                        and eval_step == 0
                    ):
                        num_envs_in_chunk = int(raw_chunk_actions.shape[0])
                        per_env_steps = torch.full(
                            (num_envs_in_chunk,),
                            int(self.eval_first_call_f),
                            dtype=torch.long,
                        )
                    is_last_chunk_in_epoch = eval_step == self.n_eval_chunk_steps - 1
                    is_last_epoch = (
                        eval_rollout_epoch
                        == self.cfg.algorithm.eval_rollout_epoch - 1
                    )
                    # When auto_reset=False, each epoch is an independent eval
                    # window (reset at the start of every epoch), so flush at
                    # the end of every epoch's last chunk. When auto_reset=True,
                    # episode state persists across epochs and only the final
                    # epoch's last chunk acts as the implicit truncation point.
                    if self.cfg.env.eval.auto_reset:
                        is_last_eval_step = is_last_epoch and is_last_chunk_in_epoch
                    else:
                        is_last_eval_step = is_last_chunk_in_epoch
                    env_output, env_info = self.env_evaluate_step(
                        raw_chunk_actions,
                        stage_id,
                        per_env_steps=per_env_steps,
                        is_last_eval_step=is_last_eval_step,
                    )

                    if self.collect_inference_stats:
                        self._inference_stats_update(
                            inf_states[stage_id],
                            per_env_steps,
                            env_output,
                            int(self.cfg.actor.model.num_action_chunks),
                        )

                    for key, value in env_info.items():
                        eval_metrics[key].append(value)

                    if self.cfg.env.eval.auto_reset:
                        if (
                            eval_rollout_epoch
                            == self.cfg.algorithm.eval_rollout_epoch - 1
                            and eval_step == self.n_eval_chunk_steps - 1
                        ):
                            continue
                    else:
                        if eval_step == self.n_eval_chunk_steps - 1:
                            continue
                    env_batch = env_output.to_dict()
                    self.send_env_batch(
                        rollout_channel,
                        {
                            "obs": env_batch["obs"],
                            "final_obs": env_batch["final_obs"],
                        },
                        mode="eval",
                    )

            if self.collect_inference_stats:
                # Flush this epoch's per-env episode stats (auto_reset=False).
                for stage_id in range(self.stage_num):
                    self._inference_stats_flush_epoch(
                        inf_states[stage_id], eval_rollout_epoch, eval_tag
                    )
            self.finish_rollout(mode="eval")

        self._inference_stats_close()
        for stage_id in range(self.stage_num):
            # Drain RoboTwin per-SubEnv eval-video ffmpeg pipes synchronously
            # before the Ray actor potentially shuts down. Without this, the
            # last epoch's mp4s can be left without their moov atom when the
            # worker is SIGKILL'd, which makes them look truncated to most
            # players. Walk through gym.Wrapper.env to reach the underlying
            # RoboTwin env (it may be wrapped by RecordVideo).
            env = self.eval_env_list[stage_id]
            for _ in range(8):  # bounded unwrap to avoid pathological loops
                if hasattr(env, "flush_eval_videos"):
                    try:
                        env.flush_eval_videos()
                    except Exception as e:
                        self.log_warning(
                            f"flush_eval_videos failed on stage {stage_id}: {e}"
                        )
                    break
                if hasattr(env, "env"):
                    env = env.env
                else:
                    break

            if self.cfg.env.eval.get("enable_offload", False) and hasattr(
                self.eval_env_list[stage_id], "offload"
            ):
                self.eval_env_list[stage_id].offload()

        for key, value in eval_metrics.items():
            eval_metrics[key] = torch.cat(value, dim=0).contiguous().cpu()

        return eval_metrics

    def get_actor_split_num(self):
        send_num = self._component_placement.get_world_size("env") * self.stage_num
        recv_num = self._component_placement.get_world_size("actor")
        split_num = compute_split_num(recv_num, send_num)
        return split_num
