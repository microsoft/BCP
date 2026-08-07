import importlib
import os
import gc
import subprocess
import sys

import cv2
import torch
import yaml
from envs import *

sys.path.append("../../")

import logging
import multiprocessing as mp
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import gymnasium as gym
import numpy as np
from description.utils.generate_episode_instructions import (
    generate_episode_descriptions,
)
from envs._GLOBAL_CONFIGS import *
from envs.utils.create_actor import UnStableError


LOG_LEVEL = os.getenv("VECTOR_ENV_LOG_LEVEL", "WARNING").upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.WARNING),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logging.getLogger("concurrent.futures").setLevel(logging.WARNING)
logging.getLogger("curobo").setLevel(logging.ERROR)


def class_decorator(task_name):
    envs_module = importlib.import_module(f"envs.{task_name}")
    try:
        env_class = getattr(envs_module, task_name)
        env_instance = env_class()
    except:
        raise SystemExit("No Task")
    return env_instance


def update_obs(observation):
    full_image = observation["observation"]["head_camera"]["rgb"]
    left_wrist_image = (
        observation["observation"].get("left_camera", {}).get("rgb", None)
    )
    right_wrist_image = (
        observation["observation"].get("right_camera", {}).get("rgb", None)
    )
    state = observation["joint_action"]["vector"]

    return {
        "full_image": full_image,
        "left_wrist_image": left_wrist_image,
        "right_wrist_image": right_wrist_image,
        "state": state,
    }


class SubEnv:
    def __init__(
        self,
        env_id: int,
        task_name: str,
        args: dict,
        env_seed: int = None,
        instruction_type = "seen",
        global_lock=None,
    ):
        self.env_id = env_id
        self.task_name = task_name
        self.args = args
        self.env_seed = env_seed
        if self.env_seed is None:
            self.env_seed = self.env_id
        self.instruction = None
        self.task = class_decorator(self.task_name)
        self.instruction_type = instruction_type
        self.global_lock = global_lock
        self.lock = threading.Lock()
        # Per-episode head-camera ffmpeg recorder. Started in reset() when
        # save_eval_video=True, torn down before next reset() / on close().
        self._eval_video_ffmpeg = None

    def _write_eval_video_frame(self, raw_obs):
        """Push one head-camera frame into the running ffmpeg pipe.

        Called from step() because gen_sparse_reward_data — the path RLinf
        actually drives — does not feed frames itself. Silently no-ops when
        recording is off or the pipe is dead.
        """
        if self._eval_video_ffmpeg is None:
            return
        stdin = self._eval_video_ffmpeg.stdin
        if stdin is None:
            return
        try:
            head_rgb = raw_obs["observation"]["head_camera"]["rgb"]
            stdin.write(np.asarray(head_rgb, dtype=np.uint8).tobytes())
        except (BrokenPipeError, ValueError) as e:
            # ValueError: write to closed file. BrokenPipe: ffmpeg died.
            logging.warning(
                f"RoboTwin SubEnv {self.env_id} eval video write failed: {e}"
            )
            self._eval_video_ffmpeg = None

    def _close_eval_video_ffmpeg(self):
        """Tear down the head-camera mp4 recorder for the current episode."""
        if self._eval_video_ffmpeg is None:
            return
        try:
            self.task._del_eval_video_ffmpeg()
        except Exception as e:
            logging.warning(
                f"RoboTwin SubEnv {self.env_id} _del_eval_video_ffmpeg "
                f"failed: {e}"
            )
        self._eval_video_ffmpeg = None

    def _start_eval_video_ffmpeg(self, trial_seed, retry_idx):
        """Start a head-camera mp4 recorder for this episode.

        Files land at
        ``<eval_video_save_dir>/env-<env_id>_seed-<trial_seed>[_retry-<k>].mp4``.
        ``retry_idx`` counts how many ``UnStableError`` retries this reset()
        burned through before ``trial_seed`` finally succeeded — when it's 0
        the suffix is omitted. Requires ``save_eval_video=True`` and a
        non-empty ``eval_video_save_dir`` in ``self.args``. The current
        SubEnv task must have ``setup_demo``-d successfully (so
        ``self.task.eval_video_path`` is populated).
        """
        if not self.args.get("save_eval_video", False):
            return
        save_dir = self.args.get("eval_video_save_dir", None)
        if not save_dir:
            return
        # Optional per-evaluate-call subdirectory so that successive eval
        # rounds (training-time val_check_interval, or repeated eval-only
        # runs) don't overwrite each other's mp4s. Set via
        # VectorEnv.set_eval_tag() from the runner side.
        eval_tag = self.args.get("eval_tag", None)
        if eval_tag:
            save_dir = os.path.join(save_dir, str(eval_tag))
        # _base_task picks up eval_video_save_dir from kwargs in setup_demo
        # and stores it on self.eval_video_path. Bail out if it didn't take.
        if getattr(self.task, "eval_video_path", None) is None:
            return
        try:
            os.makedirs(save_dir, exist_ok=True)
            head_cfg = self.args["camera"]["head_camera_type"]
            # head_camera_h/w were resolved in VectorEnv.__init__ from
            # _camera_config[head_camera_type].
            frame_w = self.args["head_camera_w"]
            frame_h = self.args["head_camera_h"]
            retry_suffix = f"_retry-{retry_idx}" if retry_idx > 0 else ""
            video_path = os.path.join(
                save_dir,
                f"env-{self.env_id}_seed-{trial_seed}{retry_suffix}.mp4",
            )
            # Playback fps depends on the frame cadence:
            #  - dense_eval_video: one frame per sim substep (many frames per
            #    chunk) -> 30 fps gives smooth continuous-motion playback.
            #  - default: one frame per action chunk -> 1 fps, slow enough to
            #    inspect each chunk's terminal pose (original behavior).
            fps = 30 if self.args.get("dense_eval_video", False) else 1
            ffmpeg_proc = subprocess.Popen(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel", "error",
                    "-f", "rawvideo",
                    "-pixel_format", "rgb24",
                    "-video_size", f"{frame_w}x{frame_h}",
                    "-framerate", str(fps),
                    "-i", "-",
                    "-pix_fmt", "yuv420p",
                    "-vcodec", "libx264",
                    # GOP = fps → at least one keyframe per second of
                    # playback. Keeps scrubbing responsive without paying
                    # the all-keyframe size penalty when fps grows.
                    "-g", str(fps),
                    "-crf", "23",
                    video_path,
                ],
                stdin=subprocess.PIPE,
            )
            self.task._set_eval_video_ffmpeg(ffmpeg_proc)
            self._eval_video_ffmpeg = ffmpeg_proc
            logging.warning(
                f"RoboTwin SubEnv {self.env_id} recording head-cam video "
                f"-> {video_path} ({frame_w}x{frame_h}, head={head_cfg})"
            )
        except Exception as e:
            logging.warning(
                f"RoboTwin SubEnv {self.env_id} failed to start eval video "
                f"ffmpeg: {e}"
            )
            self._eval_video_ffmpeg = None

    def setup_task(self):
        self.close()
        self.task = class_decorator(self.task_name)

        with self.global_lock:
            with self.lock:
                trial_seed = self.env_seed
                is_valid = False
                while not is_valid:
                    try:
                        task = class_decorator(self.task_name)
                        task.setup_demo(
                            now_ep_num=trial_seed,
                            seed=trial_seed,
                            is_test=True,
                            **self.args,
                        )
                        episode_info = task.get_info()
                        is_valid = True
                    except Exception as e:
                        task.close_env()
                        trial_seed += 1
                        continue
                    task.close_env()

                self.episode_info_list = [episode_info]

    def create_instruction(self):
        task_descriptions = generate_episode_descriptions(
            self.task_name, self.episode_info_list, 1, self.env_seed
        )
        instruction = np.random.choice(task_descriptions[0][self.instruction_type])
        return instruction

    def step(self, actions):
        if self.get_instruction() is None:
            self.reset(env_seed=None)

        with self.lock:
            reward, termination, truncation, info = self.task.gen_sparse_reward_data(actions)
            obs = self.task.get_obs()
            # Frame-writing policy depends on dense_eval_video:
            #  - dense mode: gen_sparse_reward_data already wrote one frame per
            #    sim substep from inside its control loop, so writing here would
            #    duplicate the chunk's final frame — skip.
            #  - non-dense (default): gen_sparse_reward_data writes no frames, so
            #    we feed the single post-chunk frame here (original behavior:
            #    one frame per 50-action chunk).
            if not getattr(self.task, "dense_eval_video", False):
                self._write_eval_video_frame(obs)
            obs = update_obs(obs)
            obs["instruction"] = self.task.get_instruction()

        return {
            "obs": obs,
            "reward": reward,
            "terminated": termination,
            "truncated": truncation,
            "info": info,
        }

    def reset(self, env_seed=None):
        with self.global_lock:
            with self.lock:
                # Close the previous episode's video recorder (if any) before
                # the old task is torn down.
                self._close_eval_video_ffmpeg()
                if self.task is not None:
                    self.task.close_env()
                if env_seed is not None:
                    self.env_seed = env_seed

                self.instruction = self.create_instruction()
                self.args["instruction"] = self.instruction

                trial_seed = self.env_seed
                retry_idx = 0
                is_valid = False
                while not is_valid:
                    try:
                        sys.stderr.write(
                            f"[RoboTwin SubEnv {self.env_id}] PRE setup_demo "
                            f"trial_seed={trial_seed} env_seed={self.env_seed}\n"
                        )
                        sys.stderr.flush()
                    except Exception:
                        pass
                    try:
                        self.task.setup_demo(
                            now_ep_num=trial_seed, seed=trial_seed, **self.args
                        )
                        self.task.step_lim = self.args["step_lim"]
                        self.task.run_steps = 0
                        self.task.reward_step = 0
                        is_valid = True
                        # Refresh episode_info / instruction against the SEED
                        # WE ACTUALLY ENDED UP USING. self.episode_info_list
                        # was first populated by setup_task() probing with a
                        # different (initial) seed; without this overwrite,
                        # create_instruction would keep filling placeholders
                        # ({color_name}, {arm_tag}, {model_id}, ...) with
                        # values from the probe seed even though the live
                        # scene was rebuilt under trial_seed. That mismatch
                        # makes the language instruction lie about the scene
                        # for tasks whose get_info() depends on the seed
                        # (color, picked sub-model, arm side, etc).
                        # SKIP for tasks whose get_info() drives the sim
                        # forward (calls self.move / grasp_actor / place_actor
                        # internally and would advance actors past their
                        # freshly rebuilt initial state). For those tasks we
                        # keep the probe-seed instruction from setup_task().
                        if self.task_name not in {
                            "blocks_ranking_size",
                            "place_bread_basket",
                            "stack_blocks_three",
                        }:
                            self.episode_info_list = [self.task.get_info()]
                            self.instruction = self.create_instruction()
                            self.args["instruction"] = self.instruction
                            self.task.set_instruction(self.instruction)
                        # Start head-camera video recorder for this episode.
                        # retry_idx > 0 means UnStableError forced us off the
                        # original trial_seed, so the file gets a _retry-<k>
                        # suffix to distinguish it from the would-be original.
                        self._start_eval_video_ffmpeg(trial_seed, retry_idx)
                        if self._eval_video_ffmpeg is not None:
                            try:
                                self._write_eval_video_frame(self.task.get_obs())
                            except Exception as e:
                                logging.warning(
                                    f"RoboTwin SubEnv {self.env_id} failed to "
                                    f"write initial eval-video frame: {e}"
                                )
                    # except (UnStableError, np.linalg.LinAlgError) as e:
                    except UnStableError as e:
                        logging.warning(
                            f"RoboTwin SubEnv {self.env_id} reset error with seed {trial_seed}, error: {e}, trying new seed: {trial_seed + 1}"
                        )
                        self.task.close_env()
                        trial_seed += 1
                        retry_idx += 1
                        continue
                    except Exception as e:
                        logging.error(
                            f"RoboTwin SubEnv {self.env_id} reset error with seed {trial_seed}, error: {e}"
                        )
                        self.task.close_env()
                        raise

        return

    def get_obs(self):
        with self.lock:
            obs = self.task.get_obs()
            obs = update_obs(obs)
            obs["instruction"] = self.task.get_instruction()

        return obs

    def get_instruction(self):
        with self.lock:
            if self.task is None:
                return None
            return self.instruction

    def close(self, clear_cache=True):
        if self.task is not None:
            with self.lock:
                self._close_eval_video_ffmpeg()
                self.task.close_env(clear_cache=clear_cache)

    def switch_task(self, new_task_name: str, new_env_seed: int = None):
        """In-place switch this SubEnv to a different RoboTwin task.

        Unlike the old set_task path (which built a new VectorEnv → new
        SubEnv → new Base_Task → new sapien.Engine), this keeps the
        process-wide engine+renderer alive and only rebuilds the
        per-task scene/robot/camera/actors. That avoids the SIGSEGV that
        SAPIEN throws whenever a second Engine is constructed in the
        same process after the first one was destructed.

        - Tears down the *scene-side* state of the current task via
          hard_close_env (engine/renderer are deliberately preserved).
        - Replaces self.task with a fresh task instance of new_task_name.
        - Re-runs the same probe-setup_demo loop setup_task() does, so
          self.episode_info_list (used by create_instruction during
          reset) is populated for the new task.
        """
        # Phase 1: tear down old task + swap identity, under the locks.
        with self.global_lock:
            with self.lock:
                self._close_eval_video_ffmpeg()
                if self.task is not None:
                    self.task.hard_close_env(clear_cache=False)
                self.task_name = new_task_name
                if new_env_seed is not None:
                    self.env_seed = new_env_seed
                self.instruction = None
                self.task = class_decorator(new_task_name)

        # Phase 2: probe-setup_demo to populate episode_info_list for the
        # new task. setup_task() reacquires the locks internally, so we
        # must release first (threading.Lock is non-reentrant).
        self.setup_task()

    def check_seed(self, seed):
        setup_demo_success = False
        play_once_success = False

        t1 = time.time()
        with self.global_lock:
            with self.lock:
                try:
                    self.task.setup_demo(now_ep_num=seed, seed=seed, **self.args)
                    setup_demo_success = True
                    _ = self.task.get_obs()
                    _ = self.task.play_once()
                    if self.task.plan_success and self.task.check_success():
                        play_once_success = True
                except Exception as e:
                    logging.warning(
                        f"RoboTwin SubEnv {self.env_id} check_seed error with seed {seed}, error: {e}"
                    )
        t2 = time.time()
        result = {
            "setup_demo_success": setup_demo_success,
            "play_once_success": play_once_success,
            "cost_time": t2 - t1,
        }
        return result
    
    def single_step(self, actions):
        # Returns the same single-step shape as SubEnv.step so that
        # the downstream RLinf wrapper (robotwin_env._extract_obs_image)
        # can consume venv.chunk_step output the same way it consumes
        # venv.step output:
        #   - obs:        single flat dict (post update_obs), NOT a per-step list
        #   - reward:     np.array shape [1], aggregated over the chunk
        #   - terminated: np.array shape [1], aggregated over the chunk
        #   - truncated:  np.array shape [1], aggregated over the chunk
        #   - info:       dict with at least "success"
        # The chunk-shape obs/reward originally produced here broke
        # _extract_obs_image (it does obs["full_image"] over a list[dict]
        # of *raw* nested RoboTwin obs).
        if self.get_instruction() is None:
            self.reset(env_seed=None)

        with self.lock:
                chunk_rewards = []
                chunk_terminations = []
                chunk_truncations = []
                last_raw_obs = None

                # get_obs() (head/wrist camera render) is expensive, so by
                # default we only grab it once after the final action. When
                # eval video is on, take_action's per-frame write needs a
                # fresh self.now_obs each step, so we keep the per-step grab.
                n_actions = len(actions)
                for i, action in enumerate(actions):
                    self.task.take_action(action)

                    step_success = bool(getattr(self.task, "eval_success", False))
                    step_truncation = bool(
                        self.task.take_action_cnt >= self.task.step_lim and not step_success
                    )

                    if i == n_actions - 1:
                        last_raw_obs = self.task.get_obs()

                    chunk_rewards.append(float(step_success))
                    chunk_terminations.append(int(step_success))
                    chunk_truncations.append(int(step_truncation))

                # Flatten last-step obs to the schema SubEnv.step uses
                # (full_image / left_wrist_image / right_wrist_image /
                # state / instruction / endpose), which is what
                # robotwin_env._extract_obs_image consumes.
                obs = update_obs(last_raw_obs)
                obs["instruction"] = self.task.get_instruction()

                # take_action no-ops once eval_success is True, so
                # chunk_rewards / chunk_terminations are non-decreasing
                # over the chunk -- any() == last() == max() here.
                reward = np.asarray(
                    [float(any(chunk_rewards))], dtype=np.float32
                )
                termination = np.asarray(
                    [int(any(chunk_terminations))], dtype=np.int32
                )
                truncation = np.asarray(
                    [int(any(chunk_truncations))], dtype=np.int32
                )
                info = {"success": bool(getattr(self.task, "eval_success", False))}

        return {
            "obs": obs,
            "reward": reward,
            "terminated": termination,
            "truncated": truncation,
            "info": info,
        }


class VectorEnv(gym.Env):
    def __init__(
        self,
        task_config,
        n_envs,
        env_seeds=None,
        instruction_type="seen",
    ):
        self.env_seeds = env_seeds
        if self.env_seeds is not None:
            assert len(self.env_seeds) == n_envs
        assets_path = os.getenv("ASSETS_PATH")
        self.task_name = task_config.get("task_name")

        head_camera_type = "D435"
        rdt_step = 10
        args = task_config

        args["planner_backend"] = args.get("planner_backend", "curobo") # Choices: [curobo, mplib]

        embodiment_type = args.get("embodiment")
        embodiment_config_path = os.path.join(CONFIGS_PATH, "_embodiment_config.yml")

        with open(embodiment_config_path, "r", encoding="utf-8") as f:
            _embodiment_types = yaml.load(f.read(), Loader=yaml.FullLoader)

        with open(CONFIGS_PATH + "_camera_config.yml", "r", encoding="utf-8") as f:
            _camera_config = yaml.load(f.read(), Loader=yaml.FullLoader)

        args["head_camera_h"] = _camera_config[head_camera_type]["h"]
        args["head_camera_w"] = _camera_config[head_camera_type]["w"]

        def get_embodiment_file(embodiment_type):
            robot_file = _embodiment_types[embodiment_type]["file_path"]
            if robot_file is None:
                raise "No embodiment files"
            return robot_file

        def get_embodiment_config(robot_file):
            robot_config_file = os.path.join(robot_file, "config.yml")
            with open(robot_config_file, "r", encoding="utf-8") as f:
                embodiment_args = yaml.load(f.read(), Loader=yaml.FullLoader)
            return embodiment_args

        if len(embodiment_type) == 1:
            args["left_robot_file"] = os.path.join(
                assets_path, get_embodiment_file(embodiment_type[0])
            )
            args["right_robot_file"] = os.path.join(
                assets_path, get_embodiment_file(embodiment_type[0])
            )
            args["dual_arm_embodied"] = True
        elif len(embodiment_type) == 3:
            args["left_robot_file"] = os.path.join(
                assets_path, get_embodiment_file(embodiment_type[0])
            )
            args["right_robot_file"] = os.path.join(
                assets_path, get_embodiment_file(embodiment_type[1])
            )
            args["embodiment_dis"] = embodiment_type[2]
            args["dual_arm_embodied"] = False
        else:
            raise "embodiment items should be 1 or 3"

        args["left_embodiment_config"] = get_embodiment_config(args["left_robot_file"])
        args["right_embodiment_config"] = get_embodiment_config(
            args["right_robot_file"]
        )

        if len(embodiment_type) == 1:
            embodiment_name = str(embodiment_type[0])
        else:
            embodiment_name = str(embodiment_type[0]) + "_" + str(embodiment_type[1])

        args["embodiment_name"] = embodiment_name

        args["rdt_step"] = rdt_step
        args["save_path"] += f"/{args['task_name']}_reward"

        args["n_envs"] = n_envs
        args["action_dim"] = 14

        # Default to eval_mode=True for backward compatibility with the
        # original RoboTwin VectorEnv contract (rollout/eval-only usage),
        # but let upstream cfg override it. Matters when training with
        # random_background=True: eval_mode=True forces the *unseen*
        # texture pool in create_table_and_wall, which leaks the OOD
        # test textures into training. Clean-bg training (the default)
        # is unaffected either way.
        args.setdefault("eval_mode", True)
        args["eval_video_log"] = False
        args["render_freq"] = 0

        self.args = args
        self.n_envs = n_envs

        self.envs = []
        self.instruction_type = instruction_type

        self.global_lock = threading.Lock()

        self.env_thread_pool = ThreadPoolExecutor(max_workers=n_envs)

        self._init_envs()

    def _init_envs(self):
        for i in range(self.n_envs):
            sub_env = SubEnv(
                env_id=i,
                task_name=self.task_name,
                args=self.args,
                env_seed=self.env_seeds[i] if self.env_seeds else None,
                instruction_type=self.instruction_type,
                global_lock=self.global_lock,
            )
            sub_env.setup_task()
            self.envs.append(sub_env)

    def transform(self, results):
        res_dict = defaultdict(list)
        for res in results:
            for k, v in res.items():
                res_dict[k].append(v)

        res_dict = dict(res_dict)
        return (
            res_dict["obs"],
            res_dict["reward"],
            res_dict["terminated"],
            res_dict["truncated"],
            res_dict["info"],
        )

    def step(self, actions):
        if len(self.envs) == 0:
            self._init_envs()

        step_futures = {}
        for i in range(self.n_envs):
            future = self.env_thread_pool.submit(self.envs[i].step, actions[i])
            step_futures[i] = future

        results = []
        for i in range(self.n_envs):
            future = step_futures[i]
            try:
                result = future.result(timeout=120)
                results.append(result)
            except Exception as e:
                raise RuntimeError(f"SubEnv {i} step error: {e}")

        obs_venv, reward_venv, terminated_venv, truncated_venv, info_venv = (
            self.transform(results)
        )

        return obs_venv, reward_venv, terminated_venv, truncated_venv, info_venv

    def reset(self, env_idx=None, env_seeds=None):
        if len(self.envs) == 0:
            self._init_envs()

        if env_idx is None:
            env_idx = list(range(self.n_envs))
        elif isinstance(env_idx, (list, tuple)):
            env_idx = list(env_idx)
        elif isinstance(env_idx, torch.Tensor):
            env_idx = env_idx.tolist()
        else:
            env_idx = [env_idx]

        reset_futures = {}
        for idx in env_idx:
            if 0 <= idx < self.n_envs:
                seed = None
                if env_seeds is not None and len(env_seeds) == len(env_idx):
                    seed_idx = env_idx.index(idx)
                    seed = env_seeds[seed_idx]

                future = self.env_thread_pool.submit(
                    self.envs[idx].reset, env_seed=seed
                )
                reset_futures[idx] = future

        for idx in env_idx:
            if 0 <= idx < self.n_envs:
                future = reset_futures[idx]
                try:
                    future.result(timeout=600)
                except Exception as e:
                    raise RuntimeError(f"SubEnv {idx} reset error: {e}")

    def get_obs(self):
        obs_venv = []
        for env in self.envs:
            obs_venv.append(env.get_obs())

        return obs_venv

    def close(self, clear_cache=True):
        for env in self.envs:
            env.close(clear_cache=clear_cache)

        if clear_cache:
            for env in self.envs:
                env = None
            self.envs = []
            gc.collect()
            torch.cuda.empty_cache()

    def switch_task(self, new_task_name: str, new_env_seeds=None):
        """Fan switch_task across every SubEnv.

        Used by RoboTwinEnv.set_task on the multi-task RL path so the
        whole VectorEnv pivots to a new RoboTwin task without rebuilding
        SAPIEN engine/renderer (which crashes in-process — see
        SubEnv.switch_task docstring).

        new_env_seeds: optional per-env seeds (length must equal n_envs).
        Passed through to SubEnv.switch_task so the task pivot also
        refreshes the per-env reset seed in one shot. If None, each
        SubEnv keeps its existing env_seed and the next reset() picks
        whatever the caller provides.
        """
        if new_env_seeds is not None:
            assert len(new_env_seeds) == self.n_envs, (
                f"new_env_seeds length {len(new_env_seeds)} != n_envs {self.n_envs}"
            )
        # Run switches in the existing thread pool so per-env setup_task
        # probes (which are dominated by SAPIEN scene build) happen in
        # parallel, mirroring _init_envs throughput. Per-task curobo /
        # SAPIEN global serialization is already enforced by SubEnv's
        # global_lock.
        futures = {}
        for i in range(self.n_envs):
            seed_i = new_env_seeds[i] if new_env_seeds is not None else None
            futures[i] = self.env_thread_pool.submit(
                self.envs[i].switch_task, new_task_name, seed_i
            )
        for i, fut in futures.items():
            try:
                fut.result(timeout=600)
            except Exception as e:
                raise RuntimeError(
                    f"SubEnv {i} switch_task -> {new_task_name} failed: {e}"
                )
        # Reflect the new task on the VectorEnv too, for any consumer
        # reading venv.task_name.
        self.task_name = new_task_name
        self.args["task_name"] = new_task_name

    def set_eval_tag(self, eval_tag):
        """Set a per-evaluate-call subdirectory tag for eval video saving.

        When set, eval mp4s land under
        ``<eval_video_save_dir>/<eval_tag>/`` instead of directly under
        ``<eval_video_save_dir>``. Pass ``None`` or empty string to clear.
        Mutates ``self.args`` so SubEnv reads it on the next reset, since
        SubEnv shares the same args dict.
        """
        if eval_tag:
            self.args["eval_tag"] = str(eval_tag)
        else:
            self.args.pop("eval_tag", None)

    def flush_eval_videos(self):
        """Synchronously close every SubEnv's eval-video ffmpeg pipe.

        Lets the runner reach a known "all videos are on disk and the moov
        atom has been written" state at the end of the last eval epoch,
        without tearing down the underlying VectorEnv. Without this the
        last epoch's mp4s can be left without their moov atom when Ray
        eventually SIGKILLs the worker on shutdown, which makes them look
        truncated to most players.
        """
        for env in self.envs:
            try:
                with env.lock:
                    env._close_eval_video_ffmpeg()
            except Exception as e:
                logging.warning(
                    f"RoboTwin SubEnv {env.env_id} flush_eval_videos failed: {e}"
                )

    def check_seeds(self, seeds: list[int]):
        assert len(seeds) == self.n_envs
        check_futures = {}
        for i in range(self.n_envs):
            future = self.env_thread_pool.submit(self.envs[i].check_seed, seeds[i])
            check_futures[i] = future

        results = [None] * self.n_envs
        for future in as_completed(check_futures.values(), timeout=12000):
            for idx, f in check_futures.items():
                if f == future:
                    try:
                        result = future.result()
                        results[idx] = result
                    except Exception as e:
                        raise RuntimeError(f"SubEnv {idx} check seed error: {e}")
                    break

        return results
    
    def single_step(self, actions):
        """Step all sub-envs with a chunk of actions.

        Args:
            actions: Per-env action chunks. Expected shape is typically
                ``[n_envs, chunk_step, action_dim]``. Each ``actions[i]`` is passed
                to ``SubEnv.chunk_step()`` for env ``i``.

        Returns:
            A 5-tuple ``(obs_venv, reward_venv, terminated_venv, truncated_venv,
            info_venv)`` where each item is grouped by env. The shape mirrors
            ``VectorEnv.step`` so downstream callers can consume both the same
            way:

            - ``obs_venv``:
              ``list[dict]`` length ``n_envs``. Each dict is the **last-step**
              observation of the chunk, already flattened by ``update_obs`` to
              the schema ``{full_image, left_wrist_image, right_wrist_image,
              state, instruction, endpose}`` (i.e. NOT the raw nested
              RoboTwin task obs and NOT a per-step list).

            - ``reward_venv``:
              ``list[np.ndarray]`` length ``n_envs``. Each entry is shape ``[1]``
              and equals the per-chunk aggregated reward (``any`` over per-step
              successes — equivalent to ``last`` because ``take_action`` no-ops
              after ``eval_success`` flips).

            - ``terminated_venv`` / ``truncated_venv``:
              ``list[np.ndarray]`` length ``n_envs``, each shape ``[1]``,
              aggregated over the chunk the same way as ``reward_venv``.

            - ``info_venv``:
              ``list[dict]`` length ``n_envs``. Each dict carries at least
              ``{"success": bool}`` from ``SubEnv.chunk_step``.
        """
        if len(self.envs) == 0:
            self._init_envs()

        step_futures = {}
        for i in range(self.n_envs):
            future = self.env_thread_pool.submit(self.envs[i].single_step, actions[i])
            step_futures[i] = future

        results = []
        for i in range(self.n_envs):
            future = step_futures[i]
            try:
                result = future.result(timeout=600000)
                results.append(result)
            except Exception as e:
                raise RuntimeError(f"SubEnv {i} single_step error: {e}")

        obs_venv, reward_venv, terminated_venv, truncated_venv, info_venv = (
            self.transform(results)
        )

        return obs_venv, reward_venv, terminated_venv, truncated_venv, info_venv


if __name__ == "__main__":
    mp.set_start_method("spawn")  # solve CUDA compatibility problem
    task_name = "place_shoe"
    n_envs = 4
    steps = 30
    horizon = 10
    action_dim = 14
    times = 10
    env = VectorEnv(task_name, n_envs, horizon)
    actions = np.zeros((n_envs, horizon, action_dim))
    for t in range(times):
        prev_obs_venv, reward_venv, truncation, termination, info_venv = (
            env.reset()
        )
        for step in range(steps):
            actions += np.random.randn(n_envs, horizon, action_dim) * 0.05
            actions = np.clip(actions, 0, 1)
            obs_venv, reward_venv, truncation, termination, info_venv = env.step(
                actions
            )

            # 测试partial reset功能
            if step % 10 == 0:
                # 重置所有环境
                env.reset()
            elif step % 5 == 0:
                # 只重置环境0和2
                env.reset(env_idx=[0, 2])
            
            obs = (
                env.get_obs()
            )
        env.close()