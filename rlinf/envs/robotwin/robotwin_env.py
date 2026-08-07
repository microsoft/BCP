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

import json
import os
from typing import Optional, Union

import gymnasium as gym
import numpy as np
import torch
import torch.multiprocessing as mp
from omegaconf import OmegaConf
from PIL import Image

from rlinf.envs.utils import center_crop_image, list_of_dict_to_dict_of_list

__all__ = ["RoboTwinEnv"]


# Per-task step limit table. Hard-copied verbatim from RoboTwin upstream's
# authoritative ``RoboTwin/task_config/_eval_step_limit.yml`` so the multi-task
# ``set_task`` hook can refresh ``task_config.step_lim`` when switching tasks
# without doing any filesystem I/O at runtime. Keep in sync if RoboTwin
# upstream updates the YAML.
_TASK_STEP_LIMITS: dict[str, int] = {
    "adjust_bottle": 400,
    "beat_block_hammer": 400,
    "blocks_ranking_rgb": 1200,
    "blocks_ranking_size": 1200,
    "click_alarmclock": 400,
    "click_bell": 400,
    "dump_bin_bigbin": 600,
    "grab_roller": 400,
    "handover_block": 800,
    "handover_mic": 600,
    "lift_pot": 400,
    "move_can_pot": 400,
    "move_playingcard_away": 400,
    "move_stapler_pad": 400,
    "hanging_mug": 900,
    "open_laptop": 700,
    "open_microwave": 1500,
    "pick_diverse_bottles": 400,
    "pick_dual_bottles": 400,
    "place_a2b_left": 400,
    "place_a2b_right": 400,
    "place_bread_basket": 700,
    "place_bread_skillet": 500,
    "place_can_basket": 700,
    "place_cans_plasticbox": 800,
    "place_container_plate": 400,
    "place_dual_shoes": 600,
    "place_empty_cup": 500,
    "place_fan": 400,
    "place_burger_fries": 500,
    "place_mouse_pad": 400,
    "place_object_basket": 700,
    "place_object_scale": 400,
    "place_object_stand": 400,
    "place_phone_stand": 400,
    "move_pillbottle_pad": 400,
    "place_shoe": 500,
    "press_stapler": 400,
    "put_bottles_dustbin": 1700,
    "put_object_cabinet": 700,
    "rotate_qrcode": 400,
    "scan_object": 500,
    "shake_bottle": 700,
    "shake_bottle_horizontally": 700,
    "stack_blocks_three": 1200,
    "stack_blocks_two": 800,
    "stack_bowls_three": 1200,
    "stack_bowls_two": 900,
    "stamp_seal": 400,
    "turn_switch": 400,
}


class RoboTwinEnv(gym.Env):
    def __init__(
        self,
        cfg,
        num_envs,
        seed_offset,
        total_num_processes,
        worker_info,
        record_metrics=True,
    ):
        env_seed = cfg.seed
        self.seed = env_seed + seed_offset
        self.num_envs = num_envs
        self.seed_offset = seed_offset
        self.total_num_processes = total_num_processes
        self.worker_info = worker_info
        self.auto_reset = cfg.auto_reset
        self.use_rel_reward = cfg.use_rel_reward
        self.ignore_terminations = cfg.ignore_terminations

        self.group_size = cfg.group_size
        self.num_group = self.num_envs // self.group_size
        self.use_fixed_reset_state_ids = cfg.use_fixed_reset_state_ids
        self.use_custom_reward = cfg.use_custom_reward

        self.video_cfg = cfg.video_cfg

        self.cfg = cfg
        self.record_metrics = record_metrics
        self._is_start = True

        self.task_name = cfg.task_config.task_name

        self.center_crop = cfg.get("center_crop", False)
        self._init_reset_state_ids()

        self._init_env()

        self.prev_step_reward = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self.device
        )
        if self.record_metrics:
            self._init_metrics()
            self._elapsed_steps = torch.zeros(
                self.num_envs, dtype=torch.long, device=self.device
            )

    def _init_env(self):
        mp.set_start_method("spawn", force=True)
        os.environ["ASSETS_PATH"] = self.cfg.assets_path

        from robotwin.envs.vector_env import VectorEnv

        env_seeds = self.reset_state_ids.tolist()

        self.venv = VectorEnv(
            task_config=OmegaConf.to_container(self.cfg.task_config, resolve=True),
            n_envs=self.num_envs,
            env_seeds=env_seeds,
        )

    @property
    def device(self):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @property
    def elapsed_steps(self):
        return self._elapsed_steps

    @property
    def is_start(self):
        return self._is_start

    @is_start.setter
    def is_start(self, value):
        self._is_start = value

    def _init_metrics(self):
        self.success_once = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.bool
        )
        self.fail_once = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.bool
        )
        self.returns = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.float32
        )
        # Tracks whether any step has been recorded since the last reset.
        # Used by _log_per_seed_results_at_reset to skip the very first
        # reset (when success_once is freshly zero and not yet meaningful)
        # without being confused by env_worker.evaluate flipping
        # is_start=True before each per-epoch reset under auto_reset=False.
        self._has_episode_data = torch.zeros(
            self.num_envs, dtype=torch.bool
        )

    def _reset_metrics(self, env_idx=None):
        if env_idx is not None:
            mask = torch.zeros(self.num_envs, dtype=bool, device=self.device)
            mask[env_idx] = True
            self.prev_step_reward[mask] = 0.0
            if self.record_metrics:
                self.success_once[mask] = False
                self.fail_once[mask] = False
                self.returns[mask] = 0
                self._elapsed_steps[env_idx] = 0
                if hasattr(self, "_has_episode_data"):
                    cpu_mask = mask.detach().cpu()
                    self._has_episode_data[cpu_mask] = False
        else:
            self.prev_step_reward[:] = 0
            if self.record_metrics:
                self.success_once[:] = False
                self.fail_once[:] = False
                self.returns[:] = 0.0
                self._elapsed_steps[:] = 0
                if hasattr(self, "_has_episode_data"):
                    self._has_episode_data[:] = False

    def _record_metrics(self, step_reward, infos):
        episode_info = {}
        self.returns += step_reward
        if hasattr(self, "_has_episode_data"):
            self._has_episode_data[:] = True
        if "success" in infos:
            if isinstance(infos["success"], list):
                infos["success"] = torch.as_tensor(
                    np.array(infos["success"]).reshape(-1), device=self.device
                )
            self.success_once = self.success_once | infos["success"]
            episode_info["success_once"] = self.success_once.clone()
        episode_info["return"] = self.returns.clone()
        episode_info["episode_len"] = self.elapsed_steps.clone()
        episode_info["reward"] = episode_info["return"] / episode_info["episode_len"]
        infos["episode"] = episode_info
        return infos

    def center_and_crop(self, image, center_crop=False):
        image = np.array(image)

        image = Image.fromarray(image).convert("RGB")
        if center_crop:
            image = center_crop_image(image)
        return np.array(image)

    def _extract_obs_image(self, raw_obs):
        batch_images = []
        batch_wrist_images = []
        batch_states = []
        batch_instructions = []
        for obs in raw_obs:
            batch_images.append(
                self.center_and_crop(obs["full_image"], center_crop=self.center_crop)
            )
            wrist_images = []
            if "left_wrist_image" in obs and obs["left_wrist_image"] is not None:
                wrist_images.append(
                    self.center_and_crop(
                        obs["left_wrist_image"], center_crop=self.center_crop
                    )
                )
            if "right_wrist_image" in obs and obs["right_wrist_image"] is not None:
                wrist_images.append(
                    self.center_and_crop(
                        obs["right_wrist_image"], center_crop=self.center_crop
                    )
                )
            if len(wrist_images) > 0:
                batch_wrist_images.append(
                    torch.stack([torch.from_numpy(img) for img in wrist_images])
                )
            batch_states.append(obs["state"])
            batch_instructions.append(obs["instruction"])

        batch_images = torch.stack([torch.from_numpy(img) for img in batch_images])
        if len(batch_wrist_images) > 0:
            batch_wrist_images = torch.stack(batch_wrist_images)
        else:
            batch_wrist_images = None
        batch_states = torch.stack([torch.from_numpy(state) for state in batch_states])

        extracted_obs = {
            "main_images": batch_images,
            "wrist_images": batch_wrist_images,
            "states": batch_states,
            "task_descriptions": batch_instructions,
        }
        # Expose the per-sub-env reset seed so downstream policies (e.g. flow-
        # matching VLA) can derive a deterministic noise generator during eval.
        # Always provided as a CPU LongTensor of shape (num_envs,).
        if hasattr(self, "reset_state_ids"):
            extracted_obs["env_seeds"] = (
                self.reset_state_ids.detach().to(torch.long).cpu().clone()
            )

        return extracted_obs

    def _calc_step_reward(self, terminations):
        reward = self.cfg.reward_coef * terminations

        reward_diff = reward - self.prev_step_reward
        self.prev_step_reward = reward

        if self.use_rel_reward:
            return reward_diff
        else:
            return reward

    def _cal_chunk_rewards(
        self, step_reward, chunk_step, terminations, infos, per_env_steps=None
    ):
        # Steps left after the effective end position. When per_env_steps is
        # provided, the per-env effective end index is per_env_steps[i] - 1.
        if per_env_steps is None:
            n_steps_to_run = np.array([[0] for _ in range(self.num_envs)])
            n_steps_to_run = torch.as_tensor(
                np.array(n_steps_to_run).reshape(-1), device=self.device
            )
        else:
            # steps_left such that start_idx = chunk_step - steps_left - 1 == k_i - 1
            # → steps_left = chunk_step - k_i
            per_env_steps_t = torch.as_tensor(
                np.asarray(per_env_steps, dtype=np.int64).reshape(-1),
                device=self.device,
            )
            n_steps_to_run = (chunk_step - per_env_steps_t).to(torch.long)

        chunk_rewards = torch.zeros(self.num_envs, chunk_step, device=self.device)
        for env_id in range(self.num_envs):
            steps_left = n_steps_to_run[env_id]
            reward = step_reward[env_id]
            start_idx = chunk_step - steps_left - 1

            if terminations[env_id] and start_idx > 0:
                if self.use_rel_reward:
                    chunk_rewards[env_id, start_idx] = reward
                else:
                    chunk_rewards[env_id, start_idx:] = reward

        return chunk_rewards

    def reset(
        self,
        env_idx: Optional[Union[int, list[int]]] = None,
        env_seeds=None,
    ):
        # Snapshot the just-finished episodes BEFORE _reset_metrics clears
        # success_once. We rely on a per-env _has_episode_data flag rather
        # than _is_start because env_worker.evaluate flips is_start=True
        # before every per-epoch reset under auto_reset=False, which would
        # otherwise mask all but the last batch.
        self._log_per_seed_results_at_reset(env_idx)

        if self._is_start:
            self._is_start = False

        env_seeds = self.reset_state_ids.tolist() if env_seeds is None else env_seeds

        self.venv.reset(env_idx=env_idx, env_seeds=env_seeds)
        raw_obs = self.venv.get_obs()
        infos = {}

        self._reset_metrics(env_idx)

        extracted_obs = self._extract_obs_image(raw_obs)

        # Snapshot the seeds actually used to start the upcoming episode batch.
        # _log_per_seed_results_at_reset reads this snapshot rather than
        # self.reset_state_ids, because finish_rollout() rotates reset_state_ids
        # between epochs while success_once still refers to the prior batch.
        # Without the snapshot, the printed (seed, success) pairs would be
        # misaligned by one rotation under auto_reset=False.
        seeds_now = self.reset_state_ids.detach().to(torch.long).cpu().clone()
        if not hasattr(self, "_episode_seeds") or self._episode_seeds.shape != seeds_now.shape:
            self._episode_seeds = seeds_now
        elif env_idx is None:
            self._episode_seeds = seeds_now
        else:
            idx_list = [env_idx] if isinstance(env_idx, int) else list(env_idx)
            for i in idx_list:
                self._episode_seeds[i] = seeds_now[i]

        return extracted_obs, infos

    def step(
        self, actions: Union[torch.Tensor, np.ndarray, dict] = None, auto_reset=True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        if actions is None:
            assert self._is_start, "Actions must be provided after the first reset."

        if isinstance(actions, torch.Tensor):
            actions = actions.cpu().numpy()
        elif isinstance(actions, dict):
            actions = actions.get("actions", actions)

        # [n_envs, horizon, action_dim]
        if len(actions.shape) == 2:
            # [n_envs, action_dim] -> [n_envs, 1, action_dim]
            actions = actions[:, None, :]

        raw_obs, step_reward, terminations, truncations, info_list = self.venv.step(
            actions
        )
        extracted_obs = self._extract_obs_image(raw_obs)
        infos = list_of_dict_to_dict_of_list(info_list)

        if isinstance(terminations, list):
            terminations = torch.as_tensor(
                np.array(terminations).reshape(-1), device=self.device
            )
        if isinstance(truncations, list):
            truncations = torch.as_tensor(
                np.array(truncations).reshape(-1), device=self.device
            )

        if self.use_custom_reward:
            step_reward = self._calc_step_reward(terminations)
        else:
            if isinstance(step_reward, list):
                step_reward = torch.as_tensor(
                    np.array(step_reward, dtype=np.float32).reshape(-1),
                    device=self.device,
                )

        self._elapsed_steps += actions.shape[1]
        truncated = self._elapsed_steps >= self.cfg.max_episode_steps
        if truncated.any():
            truncations = torch.logical_or(truncated, truncations)

        infos = self._record_metrics(step_reward, infos)

        if self.ignore_terminations:
            terminations[:] = False
            if self.record_metrics:
                if "success" in infos:
                    infos["episode"]["success_at_end"] = infos["success"].clone()

        dones = torch.logical_or(terminations, truncations)

        _auto_reset = auto_reset and self.auto_reset
        if dones.any() and _auto_reset:
            extracted_obs, infos = self._handle_auto_reset(dones, extracted_obs, infos)

        return extracted_obs, step_reward, terminations, truncations, infos

    def chunk_step(self, chunk_actions, per_env_steps=None):
        if isinstance(chunk_actions, torch.Tensor):
            chunk_actions = chunk_actions.cpu().numpy()

        # chunk_actions: [num_envs, chunk_step, action_dim]
        num_envs = chunk_actions.shape[0]
        chunk_step = chunk_actions.shape[1]
        obs_list = []
        infos_list = []

        # Resolve per-env execute steps. If unspecified, every env runs the
        # full chunk (back-compat with non-length-head pipelines).
        if per_env_steps is None:
            per_env_steps_np = np.full((num_envs,), chunk_step, dtype=np.int64)
            heterogeneous = False
        else:
            if isinstance(per_env_steps, torch.Tensor):
                per_env_steps_np = per_env_steps.detach().cpu().numpy().astype(np.int64)
            else:
                per_env_steps_np = np.asarray(per_env_steps, dtype=np.int64)
            per_env_steps_np = np.clip(per_env_steps_np, 1, chunk_step)
            heterogeneous = bool(np.any(per_env_steps_np != chunk_step))

        if not heterogeneous:
            # Original homogeneous path -- single call to VectorEnv.step.
            # raw_obs, step_reward, terminations, truncations, info_list = (
            #     self.venv.single_step(chunk_actions)
            # )
            raw_obs, step_reward, terminations, truncations, info_list = (
                self.venv.step(chunk_actions)
            )
        else:
            # Per-env heterogeneous lengths: drive each sub-env with its own
            # truncated action slice via the VectorEnv's existing thread pool.
            # We bypass VectorEnv.step to keep RoboTwin upstream untouched.
            from concurrent.futures import as_completed

            sub_envs = self.venv.envs
            assert len(sub_envs) == num_envs, (
                f"VectorEnv has {len(sub_envs)} sub-envs but chunk_actions has "
                f"batch dim {num_envs}."
            )
            futures = {}
            for i in range(num_envs):
                k_i = int(per_env_steps_np[i])
                action_i = chunk_actions[i, :k_i]  # [k_i, A]
                # futures[i] = self.venv.env_thread_pool.submit(
                #     sub_envs[i].single_step, action_i
                # )
                futures[i] = self.venv.env_thread_pool.submit(
                    sub_envs[i].step, action_i
                )

            results = [None] * num_envs
            for fut in as_completed(list(futures.values()), timeout=600):
                # Map future back to its env index.
                for env_idx, f in futures.items():
                    if f is fut:
                        try:
                            results[env_idx] = fut.result()
                        except Exception as e:
                            raise RuntimeError(f"SubEnv {env_idx} step error: {e}")
                        break

            raw_obs = [r["obs"] for r in results]
            step_reward = [r["reward"] for r in results]
            terminations = [r["terminated"] for r in results]
            truncations = [r["truncated"] for r in results]
            info_list = [r["info"] for r in results]

        extracted_obs = self._extract_obs_image(raw_obs)
        infos = list_of_dict_to_dict_of_list(info_list)
        obs_list.append(extracted_obs)
        infos_list.append(infos)
        if isinstance(terminations, list):
            terminations = torch.as_tensor(
                np.array(terminations).reshape(-1), device=self.device
            )
        if isinstance(truncations, list):
            truncations = torch.as_tensor(
                np.array(truncations).reshape(-1), device=self.device
            )

        if self.use_custom_reward:
            step_reward = self._calc_step_reward(terminations)
        else:
            if isinstance(step_reward, list):
                step_reward = torch.as_tensor(
                    np.array(step_reward, dtype=np.float32).reshape(-1),
                    device=self.device,
                )

        # chunk_rewards is computed against the padded chunk_step; for the
        # heterogeneous case we re-route the per-env terminal reward to the
        # per-env effective end position k_i - 1 via _cal_chunk_rewards' arg.
        chunk_rewards = self._cal_chunk_rewards(
            step_reward,
            chunk_step,
            terminations,
            infos,
            per_env_steps=per_env_steps_np,
        )

        # Per-env elapsed step accounting (each env advanced by its own k_i).
        per_env_steps_t = torch.as_tensor(
            per_env_steps_np, dtype=self._elapsed_steps.dtype, device=self.device
        )
        self._elapsed_steps += per_env_steps_t
        truncated = self._elapsed_steps >= self.cfg.max_episode_steps
        if truncated.any():
            truncations = torch.logical_or(truncated, truncations)

        infos = self._record_metrics(step_reward, infos)

        if self.ignore_terminations:
            terminations[:] = False
            if self.record_metrics:
                if "success" in infos:
                    infos["episode"]["success_at_end"] = infos["success"].clone()

        past_dones = torch.logical_or(terminations, truncations)
        if past_dones.any() and self.auto_reset:
            obs_list[-1], infos_list[-1] = self._handle_auto_reset(
                past_dones, obs_list[-1], infos_list[-1]
            )

        # Pad terminations / truncations / valid_mask to [num_envs, chunk_step].
        # Effective end position is per_env_steps_np[i] - 1.
        chunk_terminations = torch.zeros((num_envs, chunk_step))
        chunk_truncations = torch.zeros((num_envs, chunk_step))
        end_idx = torch.as_tensor(per_env_steps_np - 1, dtype=torch.long)
        env_arange = torch.arange(num_envs, dtype=torch.long)
        chunk_terminations[env_arange, end_idx] = terminations.to(
            chunk_terminations.dtype
        ).cpu()
        chunk_truncations[env_arange, end_idx] = truncations.to(
            chunk_truncations.dtype
        ).cpu()

        chunk_valid_mask = torch.zeros((num_envs, chunk_step), dtype=torch.bool)
        # mask[i, :k_i] = True
        step_arange = torch.arange(chunk_step, dtype=torch.long).unsqueeze(0)
        per_env_steps_cpu = torch.as_tensor(per_env_steps_np, dtype=torch.long).unsqueeze(
            1
        )
        chunk_valid_mask = step_arange < per_env_steps_cpu
        # Surface valid_mask to callers via the last step's infos dict; EnvWorker
        # picks it up to populate EnvOutput.valid_mask.
        if isinstance(infos_list[-1], dict):
            infos_list[-1]["chunk_valid_mask"] = chunk_valid_mask

        return (
            obs_list,
            chunk_rewards,
            chunk_terminations,
            chunk_truncations,
            infos_list,
        )

    def _log_per_seed_results_at_reset(self, env_idx=None):
        """Print (rank, env_id, trial_seed, success_once) for episodes that
        are about to be reset. Called from reset() BEFORE _reset_metrics
        clears success_once. Covers both auto_reset=True (sub-slice reset)
        and auto_reset=False (whole-batch reset between epochs).

        Skips env slots that haven't accumulated any step since their last
        reset (i.e. the very first reset of the run).
        """
        if not self.record_metrics:
            return
        if not hasattr(self, "reset_state_ids"):
            return
        if not hasattr(self, "success_once"):
            return
        try:
            # Prefer the snapshot taken at the start of the just-finished
            # episode batch; fall back to reset_state_ids only when no
            # snapshot exists yet (i.e. very first reset of the run, where
            # has_data will filter everything out anyway).
            seeds_t = (
                self._episode_seeds
                if hasattr(self, "_episode_seeds")
                else self.reset_state_ids.detach().to(torch.long).cpu()
            )
            success_t = self.success_once.detach().to(torch.bool).cpu()
            has_data = (
                self._has_episode_data
                if hasattr(self, "_has_episode_data")
                else torch.ones(self.num_envs, dtype=torch.bool)
            )
            if env_idx is None:
                idx_list = list(range(self.num_envs))
            elif isinstance(env_idx, int):
                idx_list = [env_idx]
            else:
                idx_list = list(env_idx)
            rank = int(self.seed_offset)
            for env_id in idx_list:
                if not bool(has_data[env_id].item()):
                    continue
                seed = int(seeds_t[env_id].item())
                ok = bool(success_t[env_id].item())
                print(
                    f"[RoboTwin EPISODE] rank={rank} env_id={env_id} "
                    f"trial_seed={seed} success_once={int(ok)}",
                    flush=True,
                )
        except Exception as e:
            print(f"[RoboTwin EPISODE] logging failed: {e}", flush=True)

    def _handle_auto_reset(self, dones, extracted_obs, infos):
        final_obs = extracted_obs.copy()
        env_idx = torch.arange(0, self.num_envs, device=self.device)[dones]
        final_info = infos.copy()
        if self.cfg.is_eval:
            self.update_reset_state_ids(env_idx=env_idx)

        extracted_obs, infos = self.reset(env_idx=env_idx.tolist())
        # gymnasium calls it final observation but it really is just o_{t+1} or the true next observation
        infos["final_observation"] = final_obs
        infos["final_info"] = final_info
        infos["_final_info"] = dones
        infos["_final_observation"] = dones
        infos["_elapsed_steps"] = dones
        return extracted_obs, infos

    def close(self, clear_cache=True):
        if hasattr(self, "venv"):
            self.venv.close(clear_cache)

    def flush_eval_videos(self):
        """Drain the per-SubEnv eval-video ffmpeg pipes synchronously.

        Called by the runner at the end of evaluation so that the final
        epoch's mp4s get their moov atom written before the Ray actor is
        torn down. No-op if VectorEnv hasn't been built yet.
        """
        # Also flush the per-seed eval result log for the final batch, which
        # would otherwise be lost (there's no reset() after the last epoch).
        try:
            self._log_per_seed_results_at_reset(env_idx=None)
        except Exception as e:
            print(f"[RoboTwin EPISODE] final flush failed: {e}", flush=True)
        if hasattr(self, "venv") and hasattr(self.venv, "flush_eval_videos"):
            self.venv.flush_eval_videos()

    def set_eval_tag(self, eval_tag):
        """Set a per-evaluate-call subdirectory tag for eval video saving.

        When set, eval mp4s land under
        ``<eval_video_save_dir>/<eval_tag>/`` so that successive eval
        rounds (training-time val_check_interval, eval-only repeats)
        don't overwrite each other. No-op if VectorEnv hasn't been built.
        """
        if hasattr(self, "venv") and hasattr(self.venv, "set_eval_tag"):
            self.venv.set_eval_tag(eval_tag)

    def sample_action_space(self):
        return np.random.randn(self.num_envs, self.horizon, 14)

    def _init_reset_state_ids(self):
        # In eval mode we want the task subset evaluated to be deterministic
        # and independent of the number of EnvGroup processes: all ranks share
        # one shuffle of `success_seeds` (seeded with `cfg.seed`, NOT
        # `self.seed = cfg.seed + seed_offset`), then each rank takes a
        # disjoint slice. In train mode we keep the original per-rank shuffle
        # so training dynamics are unchanged.
        is_eval = bool(self.cfg.get("is_eval", False))

        if self.cfg.get("seeds_path", None) is not None and os.path.exists(
            self.cfg.seeds_path
        ):
            with open(self.cfg.seeds_path, "r") as f:
                data = json.load(f)
            success_seeds = data[self.task_name].get("success_seeds", None)
            if success_seeds is not None:
                success_seeds = torch.as_tensor(success_seeds, dtype=torch.long)
                self._generator = torch.Generator()
                shuffle_seed = int(self.cfg.seed) if is_eval else int(self.seed)
                self._generator.manual_seed(shuffle_seed)
                shuffled_indices = torch.randperm(
                    success_seeds.numel(), generator=self._generator
                )
                shuffled_seeds = success_seeds[shuffled_indices]
                # Drop last to make total divisible by num_group
                total_seeds = shuffled_seeds.numel()
                keep_count = (total_seeds // self.num_group) * self.num_group
                shuffled_seeds = shuffled_seeds[:keep_count]

                if is_eval:
                    # Disjoint per-rank slice so the union across ranks is a
                    # deterministic prefix-like subset of the shared shuffle.
                    P = max(int(self.total_num_processes), 1)
                    rank = int(self.seed_offset) % P
                    # Further drop to make slice boundaries align with num_group.
                    per_rank_groups = keep_count // (P * self.num_group)
                    per_rank = per_rank_groups * self.num_group
                    start = rank * per_rank
                    end = start + per_rank
                    self.success_seeds = shuffled_seeds[start:end]
                else:
                    self.success_seeds = shuffled_seeds
                self._current_seed_index = 0
            else:
                self.success_seeds = None
                self._current_seed_index = 0
        else:
            self.success_seeds = None
            self._current_seed_index = 0

        if not hasattr(self, "_generator"):
            self._generator = torch.Generator()
            self._generator.manual_seed(self.seed)
        self.update_reset_state_ids()

    def update_reset_state_ids(self, env_idx=None):
        if self.use_fixed_reset_state_ids and hasattr(self, "reset_state_ids"):
            return

        if env_idx is not None and hasattr(self, "reset_state_ids"):
            if self.success_seeds is not None:
                total_seeds = self.success_seeds.numel()
                indices = (
                    torch.arange(self.num_group, device=self.success_seeds.device)
                    + self._current_seed_index
                ) % total_seeds
                reset_state_ids = self.success_seeds[indices]
                reset_state_ids = reset_state_ids.repeat_interleave(
                    repeats=self.group_size
                )
                self._current_seed_index = (
                    self._current_seed_index + self.num_group
                ) % total_seeds
            else:
                reset_state_ids = torch.randint(
                    low=10000,
                    high=200000,
                    size=(self.num_group,),
                    generator=self._generator,
                )
                reset_state_ids = reset_state_ids.repeat_interleave(
                    repeats=self.group_size
                )
            for idx in env_idx:
                self.reset_state_ids[idx] = reset_state_ids[idx]
        else:
            if self.success_seeds is not None:
                total_seeds = self.success_seeds.numel()
                indices = (
                    torch.arange(self.num_group, device=self.success_seeds.device)
                    + self._current_seed_index
                ) % total_seeds
                reset_state_ids = self.success_seeds[indices]
                reset_state_ids = reset_state_ids.repeat_interleave(
                    repeats=self.group_size
                )
                self._current_seed_index = (
                    self._current_seed_index + self.num_group
                ) % total_seeds
            else:
                reset_state_ids = torch.randint(
                    low=10000,
                    high=200000,
                    size=(self.num_group,),
                    generator=self._generator,
                )
                reset_state_ids = reset_state_ids.repeat_interleave(
                    repeats=self.group_size
                )
            self.reset_state_ids = reset_state_ids

    def check_seeds(self, seeds):
        resutls = self.venv.check_seeds(seeds)

        return resutls

    def set_task(self, task_name: str, seed_cursor: int | None = None):
        """Switch this env (and its underlying VectorEnv) to a new RoboTwin task.

        Multi-task RL hook: called at the start of each train step by
        ``EnvWorker`` when ``env.train.multitask.enabled`` is True. Destroys the
        current SAPIEN VectorEnv, rebinds ``task_name``, refreshes the success-
        seed pool for the new task, and rebuilds the VectorEnv. Per-env metric
        buffers are cleared so the new task starts from a clean accounting state.

        No-op (with a debug log) if the requested task is already active —
        avoids the ~30s rebuild when the sampler happens to redraw the same
        task on consecutive steps.

        Args:
            task_name: RoboTwin task name (must have an entry under
                ``seeds_path`` JSON if seed-driven resets are used).
            seed_cursor: Optional position to resume this task's success-seed
                stream from. Set by ``EnvWorker.sample_and_set_step_tasks``
                using the cursor saved the last time this task was switched
                away from, so re-visits don't restart from seed-pool index 0
                every train step. **Must be applied before** the VectorEnv is
                pivoted, otherwise reset_state_ids has already been drawn
                from the wrong start and SubEnvs have already kicked off
                setup_task with the wrong seeds (changing
                _current_seed_index post-pivot only takes effect on the
                *next* finish_rollout → update_reset_state_ids call, which is
                a step late).
        """
        if task_name == self.task_name:
            return

        # Defensive: entering set_task means we are by definition on the
        # multi-task path, so make sure the multi_task flag is set on
        # both cfg.task_config and the live VectorEnv-owned args dict
        # (which SubEnv.setup_demo reads via **self.args). The YAML
        # already sets this; this belt-and-suspenders write keeps the
        # downstream SAPIEN-singleton invariant intact even if a config
        # forgets to declare it.
        self.cfg.task_config.multi_task = True
        if hasattr(self, "venv") and hasattr(self.venv, "args"):
            self.venv.args["multi_task"] = True

        # 1) Rebind task identity on both the env and the underlying cfg
        #    so downstream consumers (VectorEnv.switch_task, seeds lookup)
        #    see the new task. cfg is a DictConfig, so attribute assignment
        #    writes through. Also refresh task_config.step_lim from
        #    RoboTwin's authoritative per-task limit table — different
        #    tasks need very different horizons (e.g. click_bell=400 vs
        #    put_bottles_dustbin=1700) and SubEnv.reset feeds step_lim
        #    into setup_demo via self.args.
        self.task_name = task_name
        self.cfg.task_config.task_name = task_name
        if task_name in _TASK_STEP_LIMITS:
            self.cfg.task_config.step_lim = _TASK_STEP_LIMITS[task_name]
        else:
            print(
                f"[RoboTwinEnv.set_task] no step_lim entry for task "
                f"{task_name}; keeping previous value "
                f"{self.cfg.task_config.get('step_lim', None)}.",
                flush=True,
            )

        # 2) Refresh success_seeds for the new task and pick the first
        #    reset_state_ids batch from it (mirrors __init__).
        if hasattr(self, "reset_state_ids"):
            # Force update_reset_state_ids to re-roll even if
            # use_fixed_reset_state_ids is True (the seed pool is
            # task-specific).
            del self.reset_state_ids
        self._init_reset_state_ids()

        # 2b) If the caller (EnvWorker) remembered where this task left off,
        #     rewind the seed cursor to that point and re-roll
        #     reset_state_ids from there. _init_reset_state_ids always
        #     starts the cursor at 0 and immediately drains the first
        #     num_group entries into reset_state_ids; without re-rolling
        #     here those already-drawn seeds would be the ones SubEnvs
        #     setup_task'd against on this step, and the saved cursor
        #     wouldn't take effect until the next train step.
        if seed_cursor is not None and hasattr(self, "_current_seed_index"):
            self._current_seed_index = int(seed_cursor) % max(
                getattr(self, "success_seeds", torch.tensor([0])).numel(), 1
            ) if getattr(self, "success_seeds", None) is not None else int(seed_cursor)
            if hasattr(self, "reset_state_ids"):
                del self.reset_state_ids
            self.update_reset_state_ids()

        # 3) Pivot the existing VectorEnv to the new task IN-PLACE.
        #    Critically, this keeps SAPIEN's process-wide engine + renderer
        #    singletons alive and only rebuilds per-task scene/robot/
        #    camera/actors. The old path (venv.close + _init_env) built a
        #    second sapien.Engine in the same process, which corrupts
        #    SAPIEN's global Vulkan/PhysX state and crashes with SIGSEGV
        #    on every task switch.
        if hasattr(self, "venv"):
            new_seeds = self.reset_state_ids.tolist()
            # Keep the VectorEnv-owned args dict in sync with the new
            # step_lim, since SubEnv.reset reads self.args["step_lim"].
            if hasattr(self.venv, "args") and "step_lim" in self.cfg.task_config:
                self.venv.args["step_lim"] = self.cfg.task_config.step_lim
            self.venv.switch_task(task_name, new_env_seeds=new_seeds)
        else:
            # Cold-start fallback (shouldn't normally fire because
            # __init__ already builds venv).
            self._init_env()

        # 4) Reset per-env metric/state buffers — the previous task's
        #    rewards/success flags don't carry semantic meaning for the
        #    new task's episodes.
        self.prev_step_reward = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self.device
        )
        if self.record_metrics:
            self._init_metrics()
            self._elapsed_steps = torch.zeros(
                self.num_envs, dtype=torch.long, device=self.device
            )
        # Force the next reset() to behave like the very first reset of the
        # run, so _log_per_seed_results_at_reset doesn't print stale (seed,
        # success) pairs from the previous task.
        self._is_start = True
        if hasattr(self, "_episode_seeds"):
            del self._episode_seeds
