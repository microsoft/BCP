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

import logging
import os
import queue
import threading
import time
from collections import defaultdict
from typing import TYPE_CHECKING, Union

from omegaconf.dictconfig import DictConfig

from rlinf.scheduler import Channel
from rlinf.scheduler import WorkerGroupFuncResult as Handle
from rlinf.utils.distributed import ScopedTimer
from rlinf.utils.logging import get_logger
from rlinf.utils.metric_logger import MetricLogger
from rlinf.utils.metric_utils import compute_evaluate_metrics, print_metrics_table
from rlinf.utils.runner_utils import check_progress
from rlinf.utils.timers import Timer

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from rlinf.workers.actor.async_fsdp_sac_policy_worker import (
        AsyncEmbodiedSACFSDPPolicy,
    )
    from rlinf.workers.actor.fsdp_actor_worker import EmbodiedFSDPActor
    from rlinf.workers.actor.fsdp_nft_policy_worker import EmbodiedNFTFSDPPolicy
    from rlinf.workers.actor.fsdp_sac_policy_worker import EmbodiedSACFSDPPolicy
    from rlinf.workers.env.async_env_worker import AsyncEnvWorker
    from rlinf.workers.env.env_worker import EnvWorker
    from rlinf.workers.reward.reward_worker import EmbodiedRewardWorker
    from rlinf.workers.rollout.hf.async_huggingface_worker import (
        AsyncMultiStepRolloutWorker,
    )
    from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker


class EmbodiedRunner:
    def __init__(
        self,
        cfg: DictConfig,
        actor: Union[
            "EmbodiedFSDPActor",
            "EmbodiedNFTFSDPPolicy",
            "EmbodiedSACFSDPPolicy",
            "AsyncEmbodiedSACFSDPPolicy",
        ],
        rollout: Union["MultiStepRolloutWorker", "AsyncMultiStepRolloutWorker"],
        env: Union["EnvWorker", "AsyncEnvWorker"],
        reward: Union["EmbodiedRewardWorker"] = None,
        critic=None,
    ):
        self.cfg = cfg
        self.actor = actor
        self.rollout = rollout
        self.env = env
        self.critic = critic
        self.reward = reward
        self.weight_sync_interval = self.cfg.runner.weight_sync_interval
        # How often (in train steps) to re-sample multi-task tasks and refresh
        # the per-step horizon. Default 1 = switch every step.
        self.task_switch_interval = int(
            self.cfg.runner.get("task_switch_interval", 1)
        )
        # Data channels
        self.env_channel = Channel.create("Env")
        self.rollout_channel = Channel.create("Rollout")
        self.actor_channel = Channel.create("Actor")
        if self.reward is not None:
            self.reward_channel = Channel.create("Reward")
        else:
            self.reward_channel = None

        # this timer checks if we should stop training
        self.run_timer = Timer(None)  # Timer that checks if we should stop training

        self.consumed_samples = 0
        # the step here is GRPO step
        self.global_step = 0

        # compute `max_steps`
        self.set_max_steps()

        self.timer = ScopedTimer(reduction="max", sync_cuda=False)

        self.logger = get_logger()
        # breakpoint()
        self.metric_logger = MetricLogger(cfg)
        self.enable_per_worker_metric_log = bool(
            self.cfg.runner.get("per_worker_log", False)
        )

        # Async logging setup
        self.stop_logging = False
        self.log_queue = queue.Queue()
        self.log_thread = threading.Thread(target=self._log_worker, daemon=True)
        self.log_thread.start()

    def _log_worker(self):
        """Background thread for processing log messages."""
        while not self.stop_logging:
            try:
                # Wait for log message with timeout
                log_func, args = self.log_queue.get(timeout=0.1)
                log_func(*args)
                self.log_queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Logging error: {e}")
                continue

    def print_metrics_table_async(
        self,
        step: int,
        total_steps: int,
        start_time: float,
        metrics: dict,
        start_step: int = 0,
    ):
        """Async version that puts table printing in queue."""
        self.log_queue.put(
            (print_metrics_table, (step, total_steps, start_time, metrics, start_step))
        )

    def init_workers(self):
        # create worker in order to decrease the maximum memory usage
        # breakpoint()
        rollout_handle = self.rollout.init_worker()
        env_handle = self.env.init_worker()
        if self.reward is not None:
            self.reward.init_worker().wait()

        rollout_handle.wait()
        env_handle.wait()
        self.actor.init_worker().wait()

        # breakpoint()
        resume_dir = self.cfg.runner.get("resume_dir", None)
        resume_dir = self._resolve_resume_dir(resume_dir)
        if resume_dir is not None:
            self.logger.info(
                f"Resuming training from checkpoint directory {resume_dir}."
            )
            actor_checkpoint_path = os.path.join(resume_dir, "actor")
            assert os.path.exists(actor_checkpoint_path), (
                f"resume_dir {actor_checkpoint_path} does not exist."
            )
            self.actor.load_checkpoint(actor_checkpoint_path).wait()
            self.global_step = int(resume_dir.split("global_step_")[-1])
            return

        # No usable resume checkpoint -> this is a cold start. If the user
        # supplied a one-shot bootstrap checkpoint (e.g. weights from another
        # experiment used to initialize the actor), load it here. Unlike
        # ``resume_dir``, ``bootstrap_ckpt_dir`` does NOT advance global_step:
        # training counts from 0, and once this job writes its own checkpoints,
        # subsequent retries will pick those up via ``resume_dir`` and ignore
        # the bootstrap path.
        bootstrap_ckpt_dir = self.cfg.runner.get("bootstrap_ckpt_dir", None)
        if bootstrap_ckpt_dir is None:
            return

        actor_checkpoint_path = os.path.join(bootstrap_ckpt_dir, "actor")
        assert os.path.exists(actor_checkpoint_path), (
            f"bootstrap_ckpt_dir {actor_checkpoint_path} does not exist."
        )
        # Bootstrap is expected to point at a ``global_step_N`` directory from
        # a previous training run; reuse that N as the starting global_step so
        # that the LR scheduler / save / eval cadence continue the original
        # curriculum (same semantics as resume_dir, just sourced externally).
        bootstrap_step = int(
            bootstrap_ckpt_dir.rstrip(os.sep).split("global_step_")[-1]
        )
        self.logger.info(
            f"Cold-start bootstrap from checkpoint directory "
            f"{bootstrap_ckpt_dir} (global_step set to {bootstrap_step})."
        )
        self.actor.load_checkpoint(actor_checkpoint_path).wait()
        self.global_step = bootstrap_step

    def _resolve_resume_dir(self, resume_dir):
        """Resolve ``runner.resume_dir`` into a concrete ``global_step_N`` path.
        """
        if resume_dir is None:
            return None

        if resume_dir == "auto":
            checkpoints_dir = os.path.join(
                self.cfg.runner.logger.log_path,
                self.cfg.runner.logger.experiment_name,
                "checkpoints",
            )
            return self._latest_global_step_dir(checkpoints_dir)

        # Already points at a concrete global_step_N directory.
        if os.path.isdir(os.path.join(resume_dir, "actor")):
            return resume_dir

        if not os.path.isdir(resume_dir):
            self.logger.info(
                f"resume_dir {resume_dir} does not exist, starting from scratch."
            )
            return None

        # If P directly contains global_step_* dirs, treat it as a checkpoints/
        # parent. Otherwise look for timestamped run directories underneath.
        entries = os.listdir(resume_dir)
        if any(name.startswith("global_step_") for name in entries):
            return self._latest_global_step_dir(resume_dir)

        return self._latest_amlt_run_checkpoint(resume_dir, entries)

    @staticmethod
    def _is_amlt_run_dir(name: str) -> bool:
        """Match amlt-style run dirs like ``20260508-19:55:55-<experiment>``.

        The check is intentionally light: an 8-digit date, a dash, then a
        time-like ``HH:MM:SS`` prefix. Lexicographic sort on these names is
        equivalent to chronological order.
        """
        if len(name) < 18 or name[8] != "-":
            return False
        date_part, time_part = name[:8], name[9:17]
        return (
            date_part.isdigit()
            and len(time_part) == 8
            and time_part[2] == ":"
            and time_part[5] == ":"
            and time_part.replace(":", "").isdigit()
        )

    def _latest_global_step_dir(self, checkpoints_dir):
        """Return ``checkpoints_dir/global_step_<max N>`` or None if none found."""
        if not os.path.isdir(checkpoints_dir):
            self.logger.info(
                f"No checkpoints directory at {checkpoints_dir}, "
                "starting from scratch."
            )
            return None

        checkpoint_steps = [
            int(d.split("global_step_")[-1])
            for d in os.listdir(checkpoints_dir)
            if d.startswith("global_step_")
            and os.path.isdir(os.path.join(checkpoints_dir, d, "actor"))
        ]
        if not checkpoint_steps:
            self.logger.info(
                f"No global_step_* checkpoints found under {checkpoints_dir}, "
                "starting from scratch."
            )
            return None

        max_step = max(checkpoint_steps)
        latest = os.path.join(checkpoints_dir, f"global_step_{max_step}")
        self.logger.info(f"Auto resume from latest checkpoint: {latest}")
        return latest

    def _latest_amlt_run_checkpoint(self, parent_dir, entries):
        """Walk amlt-style *previous* run dirs newest-first, return latest ckpt.

        Important: amlt creates the *current* run's timestamped directory
        before our code starts, so the lexicographically largest entry is
        always the **current** run and has no checkpoints yet. We therefore
        explicitly exclude the current run (identified by
        ``runner.logger.log_path``) from the candidates and pick the newest of
        the remaining (= previous) runs that actually contains a
        ``global_step_N`` checkpoint. Older runs are tried as a further
        fallback in case the most recent previous run was killed before its
        first save.
        """
        run_dirs = sorted(
            (name for name in entries if self._is_amlt_run_dir(name)),
            reverse=True,
        )
        if not run_dirs:
            self.logger.info(
                f"No amlt-style run directories found under {parent_dir}, "
                "starting from scratch."
            )
            return None

        # Identify and drop the current run's directory. ``log_path`` may be
        # relative (e.g. "../results"), so resolve to abspath/realpath before
        # comparing. We also fall back to a basename match for safety.
        current_run_abs = os.path.realpath(
            os.path.abspath(self.cfg.runner.logger.log_path)
        )
        current_run_name = os.path.basename(current_run_abs.rstrip(os.sep))

        previous_runs = []
        for name in run_dirs:
            candidate_abs = os.path.realpath(os.path.join(parent_dir, name))
            if candidate_abs == current_run_abs or name == current_run_name:
                self.logger.info(
                    f"Skipping current run dir {name} (no checkpoints yet)."
                )
                continue
            previous_runs.append(name)

        if not previous_runs:
            self.logger.info(
                f"Only the current run exists under {parent_dir}, "
                "starting from scratch."
            )
            return None

        experiment_name = self.cfg.runner.logger.experiment_name
        for run_dir in previous_runs:
            checkpoints_dir = os.path.join(
                parent_dir, run_dir, experiment_name, "checkpoints"
            )
            self.logger.info(
                f"Probing previous amlt run {run_dir} for checkpoints under "
                f"{checkpoints_dir}."
            )
            latest = self._latest_global_step_dir(checkpoints_dir)
            if latest is not None:
                return latest

        self.logger.info(
            f"No usable global_step_* checkpoints in any previous amlt run "
            f"under {parent_dir}, starting from scratch."
        )
        return None

    def update_rollout_weights(self):
        rollout_handle: Handle = self.rollout.sync_model_from_actor()
        actor_handle: Handle = self.actor.sync_model_to_rollout()
        actor_handle.wait()
        rollout_handle.wait()

    def evaluate(self):
        # eval_tag becomes a subdirectory under env.eval.task_config.
        # eval_video_save_dir, so videos from successive val_check_interval
        # rounds don't overwrite each other. Format zero-pads global_step
        # so directory listings sort lexicographically.
        eval_tag = f"step-{self.global_step:04d}"
        env_handle: Handle = self.env.evaluate(
            input_channel=self.env_channel,
            rollout_channel=self.rollout_channel,
            eval_tag=eval_tag,
        )
        rollout_handle: Handle = self.rollout.evaluate(
            input_channel=self.rollout_channel,
            output_channel=self.env_channel,
        )
        env_results = env_handle.wait()
        rollout_handle.wait()
        eval_metrics_list = [results for results in env_results if results is not None]
        eval_metrics = compute_evaluate_metrics(eval_metrics_list)
        return eval_metrics

    def _log_ranked_metrics(
        self,
        metrics_list: list[dict] | None,
        step: int,
        prefix: str,
        worker_group_name: str,
        add_prefix: bool = True,
    ):
        if not self.enable_per_worker_metric_log or not metrics_list:
            return
        for rank, metrics in enumerate(metrics_list):
            if not metrics:
                continue
            metrics_to_log = (
                {f"{prefix}/{k}": v for k, v in metrics.items()}
                if add_prefix
                else metrics
            )
            self.metric_logger.log(
                data=metrics_to_log,
                step=step,
                worker_group_name=worker_group_name,
                rank=rank,
            )

    def _aggregate_numeric_metrics(self, metrics_list: list[dict] | None) -> dict:
        if not metrics_list:
            return {}
        merged_metrics = defaultdict(list)
        for metrics in metrics_list:
            if not metrics:
                continue
            for key, value in metrics.items():
                merged_metrics[key].append(value)
        return {
            key: (sum(values) / len(values))
            for key, values in merged_metrics.items()
            if values
        }

    def _process_ranked_numeric_results(
        self, results: list[dict], metric_field: str
    ) -> tuple[dict, list[dict]]:
        metric_list: list[dict] = []
        per_rank_metrics: dict[int, list[dict]] = defaultdict(list)
        for result in results:
            metrics = result.get(metric_field, None)
            if not metrics:
                continue
            metric_list.append(metrics)
            rank = result.get("rank", None)
            if rank is not None:
                per_rank_metrics[int(rank)].append(metrics)

        aggregated_metrics = self._aggregate_numeric_metrics(metric_list)
        ranked_metrics_list: list[dict] = []
        if per_rank_metrics:
            max_rank = max(per_rank_metrics.keys())
            ranked_metrics_list = [{} for _ in range(max_rank + 1)]
            for rank, metrics_list in per_rank_metrics.items():
                ranked_metrics_list[rank] = self._aggregate_numeric_metrics(
                    metrics_list
                )
        return aggregated_metrics, ranked_metrics_list

    def _process_ranked_eval_results(
        self, results: list[dict], metric_field: str
    ) -> tuple[dict, list[dict]]:
        metric_list: list[dict] = []
        per_rank_metrics: dict[int, list[dict]] = defaultdict(list)
        for result in results:
            metrics = result.get(metric_field, None)
            if not metrics:
                continue
            metric_list.append(metrics)
            rank = result.get("rank", None)
            if rank is not None:
                per_rank_metrics[int(rank)].append(metrics)

        aggregated_metrics = (
            compute_evaluate_metrics(metric_list) if metric_list else {}
        )
        ranked_metrics_list: list[dict] = []
        if per_rank_metrics:
            max_rank = max(per_rank_metrics.keys())
            ranked_metrics_list = [{} for _ in range(max_rank + 1)]
            for rank, metrics_list in per_rank_metrics.items():
                ranked_metrics_list[rank] = compute_evaluate_metrics(metrics_list)
        return aggregated_metrics, ranked_metrics_list

    def run(self):
        # breakpoint()
        start_step = self.global_step
        start_time = time.time()
        for _step in range(start_step, self.max_steps):
            # set global step
            self.actor.set_global_step(self.global_step)
            self.rollout.set_global_step(self.global_step)

            with self.timer("step"):
                with self.timer("sync_weights"):
                    if _step % self.weight_sync_interval == 0:
                        self.update_rollout_weights()
                # Multi-task RL: sample N tasks + per-step horizon at the
                # train-step boundary, switch every env-worker's stages, and
                # forward the horizon to the rollout worker so its
                # `for _ in range(n_train_chunk_steps)` loop stays in lockstep
                # with the env loop. Single-task mode: payload is None on all
                # ranks and the rollout sync is skipped.
                with self.timer("set_step_tasks"):
                    if _step % self.task_switch_interval == 0:
                        sample_results = self.env.sample_and_set_step_tasks().wait()
                    else:
                        sample_results = None
                    rank0_payload = (
                        sample_results[0]
                        if isinstance(sample_results, list) and sample_results
                        else sample_results
                    )
                    if isinstance(rank0_payload, dict):
                        self.rollout.set_step_horizon(
                            n_train_chunk_steps=rank0_payload["n_train_chunk_steps"],
                            max_steps_per_rollout_epoch=rank0_payload[
                                "max_steps_per_rollout_epoch"
                            ],
                            max_episode_steps=rank0_payload["max_episode_steps"],
                        ).wait()
                        # Actor reads max_episode_steps in policy_loss kwargs
                        # for loss_mask_ratio normalization; keep it in sync.
                        self.actor.set_step_horizon(
                            max_episode_steps=rank0_payload["max_episode_steps"],
                        ).wait()
                with self.timer("generate_rollouts"):
                    env_handle: Handle = self.env.interact(
                        input_channel=self.env_channel,
                        rollout_channel=self.rollout_channel,
                        reward_channel=self.reward_channel,
                        actor_channel=self.actor_channel,
                    )
                    rollout_handle: Handle = self.rollout.generate(
                        input_channel=self.rollout_channel,
                        output_channel=self.env_channel,
                    )
                    if self.reward is not None:
                        reward_handle: Handle = self.reward.compute_rewards(
                            input_channel=self.reward_channel,
                            output_channel=self.env_channel,
                        )
                    self.actor.recv_rollout_trajectories(
                        input_channel=self.actor_channel
                    ).wait()
                    rollout_handle.wait()
                    if self.reward is not None:
                        reward_handle.wait()

                # compute advantages and returns.
                with self.timer("cal_adv_and_returns"):
                    actor_rollout_metrics = (
                        self.actor.compute_advantages_and_returns().wait()
                    )

                # actor training.
                actor_training_handle: Handle = self.actor.run_training()

                actor_training_metrics = actor_training_handle.wait()

                self.global_step += 1

                run_val, save_model, is_train_end = check_progress(
                    self.global_step,
                    self.max_steps,
                    self.cfg.runner.val_check_interval,
                    self.cfg.runner.save_interval,
                    1.0,
                    run_time_exceeded=False,
                )

                eval_metrics = {}
                if run_val:
                    with self.timer("eval"):
                        self.update_rollout_weights()
                        eval_metrics = self.evaluate()
                        eval_metrics = {f"eval/{k}": v for k, v in eval_metrics.items()}
                        self.metric_logger.log(data=eval_metrics, step=_step)

                if save_model:
                    self._save_checkpoint()

            time_metrics = self.timer.consume_durations()
            time_metrics = {f"time/{k}": v for k, v in time_metrics.items()}
            env_time_metrics, env_time_metrics_per_rank = env_handle.consume_durations(
                return_per_rank=True
            )
            rollout_time_metrics, rollout_time_metrics_per_rank = (
                rollout_handle.consume_durations(return_per_rank=True)
            )
            actor_time_metrics, actor_time_metrics_per_rank = (
                actor_training_handle.consume_durations(return_per_rank=True)
            )
            time_metrics.update(
                {f"time/env/{k}": v for k, v in env_time_metrics.items()}
            )
            time_metrics.update(
                {f"time/rollout/{k}": v for k, v in rollout_time_metrics.items()}
            )
            time_metrics.update(
                {f"time/actor/{k}": v for k, v in actor_time_metrics.items()}
            )
            if self.reward is not None:
                reward_time_metrics, reward_time_metrics_per_rank = (
                    reward_handle.consume_durations(return_per_rank=True)
                )
                time_metrics.update(
                    {f"time/reward/{k}": v for k, v in reward_time_metrics.items()}
                )

            env_results = env_handle.wait()
            env_results_list = [
                results for results in env_results if results is not None
            ]
            env_metrics = compute_evaluate_metrics(env_results_list)
            env_metrics = {f"env/{k}": v for k, v in env_metrics.items()}
            ranked_env_results = [
                {"rank": rank, "env": rank_metrics}
                for rank, rank_metrics in enumerate(env_results)
                if rank_metrics is not None
            ]
            _, env_metrics_per_rank = self._process_ranked_eval_results(
                ranked_env_results, metric_field="env"
            )

            rollout_metrics = {
                f"rollout/{k}": v
                for k, v in self._aggregate_numeric_metrics(
                    actor_rollout_metrics
                ).items()
            }
            training_metrics = {
                f"train/{k}": v
                for k, v in self._aggregate_numeric_metrics(
                    actor_training_metrics
                ).items()
            }

            self.metric_logger.log(env_metrics, _step)
            self.metric_logger.log(rollout_metrics, _step)
            self.metric_logger.log(time_metrics, _step)
            self.metric_logger.log(training_metrics, _step)
            self._log_ranked_metrics(
                metrics_list=actor_rollout_metrics,
                step=_step,
                prefix="rollout",
                worker_group_name=self.actor.worker_group_name,
            )
            self._log_ranked_metrics(
                metrics_list=actor_training_metrics,
                step=_step,
                prefix="train",
                worker_group_name=self.actor.worker_group_name,
            )
            self._log_ranked_metrics(
                metrics_list=actor_time_metrics_per_rank,
                step=_step,
                prefix="time/actor",
                worker_group_name=self.actor.worker_group_name,
            )
            self._log_ranked_metrics(
                metrics_list=rollout_time_metrics_per_rank,
                step=_step,
                prefix="time/rollout",
                worker_group_name=self.rollout.worker_group_name,
            )
            self._log_ranked_metrics(
                metrics_list=env_time_metrics_per_rank,
                step=_step,
                prefix="time/env",
                worker_group_name=self.env.worker_group_name,
            )
            self._log_ranked_metrics(
                metrics_list=env_metrics_per_rank,
                step=_step,
                prefix="env",
                worker_group_name=self.env.worker_group_name,
            )
            if self.reward is not None:
                self._log_ranked_metrics(
                    metrics_list=reward_time_metrics_per_rank,
                    step=_step,
                    prefix="time/reward",
                    worker_group_name=self.reward.worker_group_name,
                )

            logging_metrics = time_metrics
            logging_metrics.update(eval_metrics)
            logging_metrics.update(env_metrics)
            logging_metrics.update(rollout_metrics)
            logging_metrics.update(training_metrics)

            self.print_metrics_table_async(
                _step, self.max_steps, start_time, logging_metrics, start_step
            )

        self.metric_logger.finish()

        # Stop logging thread
        self.stop_logging = True
        self.log_queue.join()  # Wait for all queued logs to be processed
        self.log_thread.join(timeout=1.0)

    def _save_checkpoint(self):
        self.logger.info(f"Saving checkpoint at step {self.global_step}.")
        base_output_dir = os.path.join(
            self.cfg.runner.logger.log_path,
            self.cfg.runner.logger.experiment_name,
            f"checkpoints/global_step_{self.global_step}",
        )
        actor_save_path = os.path.join(base_output_dir, "actor")
        os.makedirs(actor_save_path, exist_ok=True)
        self.actor.save_checkpoint(actor_save_path, self.global_step).wait()

    def set_max_steps(self):
        self.num_steps_per_epoch = 1
        self.max_steps = self.num_steps_per_epoch * self.cfg.runner.max_epochs

        if (max_steps := self.cfg.runner.get("max_steps", -1)) >= 0:
            self.max_steps = min(self.max_steps, max_steps)

    @property
    def epoch(self):
        return self.global_step // self.num_steps_per_epoch
