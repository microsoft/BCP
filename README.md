# BCP: Bernoulli-Continuation Policy for Adaptive Horizon Execution

**Continue or Replan? Bernoulli-Continuation Policy Learning for Adaptive Horizon Execution**

<p align="center">
  <a href="https://arxiv.org/abs/2608.03483"><img src="https://img.shields.io/badge/Paper-arXiv-red"></a>
  <a href=""><img src="https://img.shields.io/badge/Project-Page-blue"></a>
  <a href=""><img src="https://img.shields.io/badge/🤗%20HuggingFace-Model-yellow"></a>
  <a href="https://github.com/microsoft/BCP/"><img src="https://img.shields.io/badge/Code-GitHub-black"></a>
</p>

## 📖 Overview

Chunk-based **Vision-Language-Action (VLA)** models execute a **fixed** number of actions (*execution horizon*) before replanning, turning replanning into a task-agnostic periodic schedule that is **independent of task progress**. When no replanning boundary falls before a critical manipulation stage, the robot is forced to execute it from a stale action chunk, which leads to failure.

**Bernoulli-Continuation Policy (BCP)** is a lightweight, plug-and-play framework for adaptive horizon execution that **keeps the base VLA frozen**. Given a fixed-length action chunk, it decides *how long to execute* before replanning, placing replanning boundaries **where they matter**.

<p align="center">
  <img src="assets/main.png" alt="BCP Overview" width="100%">
</p>

### ✨ Key Features

- 🔗 **Bernoulli-Continuation Head**: Decomposes execution-horizon selection into a chain of *continue-or-replan* binary decisions, imposing an **ordinal, prefix-sharing** inductive bias over candidate horizons (a longer horizon subsumes a shorter one) instead of treating them as independent classes.
- 🎯 **Reinforcement Learning from Outcomes**: The optimal horizon per chunk is not observable, so the head is trained from **trajectory-level rewards** via **GRPO**, with a fixed-horizon reference trajectory anchoring the advantage.
- ⚖️ **Replanning-Efficiency Reward**: Jointly rewards **task success** and **efficient VLA usage**, preventing the policy from collapsing to unnecessarily short horizons.
- 🧩 **Plug-and-Play & Frozen Base**: Adds only a ~16M-parameter head on top of a frozen VLA; **negligible** per-query overhead (+2.03 ms) and *lower* overall runtime than fixed-horizon baselines.
- 🌍 **Broad Transfer**: Validated across RoboTwin 2.0, LIBERO / LIBERO-PRO, and a real AGIBOT G1 robot, with base policies including LingBot-VLA, ABot-M0, ACT, and π₀.₅.

## 🏆 Results

### 🤖 RoboTwin 2.0 — LingBot-VLA (Success Rate %)

BCP is trained **only** under the **Clean** setting yet generalizes to **Randomized**. The 13 low-success tasks are those where the base LingBot-VLA scores **below 90%** under Clean.

| Setting | Split | LingBot-VLA | + BCP | Δ |
|:--|:--|:--:|:--:|:--:|
| 🟢 Clean | 13 low-success tasks | 75.15 | **86.23** | **+11.08** |
| 🟢 Clean | All 50 tasks | 89.88 | **93.94** | **+4.06** |
| 🔵 Randomized | 13 low-success tasks | 73.54 | **83.46** | **+9.92** |
| 🔵 Randomized | All 50 tasks | 88.78 | **92.84** | **+4.06** |

### 🧪 LIBERO — π₀.₅

| Benchmark | Method | Avg. SR (%) |
|:--|:--|:--:|
| LIBERO | π₀.₅ | 97.0 |
| LIBERO | π₀.₅ + AAC | 97.9 |
| LIBERO | π₀.₅ + AutoHorizon | 96.9 |
| LIBERO | **π₀.₅ + BCP** | **98.7** |

### ⚡ Runtime Efficiency — 50 RoboTwin 2.0 Tasks (Clean)

| Method | VLA Infer (ms) | VLA Calls | Exec. Steps | Runtime (s) |
|:--|:--:|:--:|:--:|:--:|
| LingBot-VLA | 938.10 | 5.382 | 269.075 | 10.43 |
| **LingBot-VLA + BCP** | 940.13 | 5.614 | 248.102 | **10.24** |


## 🚀 Quick Start


### 🔧 Prerequisites

- 🐧 Linux + NVIDIA GPUs (**8×A100 (40G)** recommended for RoboTwin experiments)
- ⚙️ A working CUDA environment, `conda`/`uv`, Python 3.10–3.11

### 📦 Installation (LingBot-VLA + RoboTwin 2.0)

The main experiments use the **LingBot-VLA** model with the **RoboTwin 2.0** environment.

**Option 1 — 🐳 Docker (recommended)**

```bash
docker pull rlinf/rlinf:agentic-rlinf0.2-robotwin
cd RLinf
docker run -it --gpus all --shm-size 20g --network host --name rlinf \
  -v .:/workspace/RLinf rlinf/rlinf:agentic-rlinf0.2-robotwin
source switch_env lingbotvla
```

**Option 2 — 🧱 UV**

```bash
bash requirements/install.sh embodied --model lingbotvla --env robotwin
source .venv/bin/activate
```

### 🗃️ Data Preparation

BCP is trained **online** with RL, so no offline demonstration dataset is required.

**1️⃣ Base model weights** — fill in the local paths under `actor.model` in the config:

```yaml
actor.model:
  model_path:     /path/to/lingbot-vla-4b-posttrain-robotwin   # the frozen base VLA
  tokenizer_path: /path/to/Qwen2.5-VL-3B-Instruct
  lingbotvla:
    config_path:  /path/to/lingbot-vla-4b-posttrain-robotwin
```

```bash
hf download Qwen/Qwen2.5-VL-3B-Instruct --local-dir /path/to/your/local/dir
hf download robbyant/lingbot-vla-4b-posttrain-robotwin --revision 3e0c7c476bde3daaac00f79f3741a292a299f60a --local-dir /path/to/your/local/dir
```

**2️⃣ RoboTwin assets**

Prepare the RoboTwin assets:

```bash
cd RoboTwin
bash script/_download_assets.sh
```

Then fill in the `assets_path` in the config:

```yaml
env.train.assets_path: /path/to/RoboTwin       # installed by install.sh --env robotwin
env.eval.assets_path:  /path/to/RoboTwin
```

### 🏋️ Training

Example with the RoboTwin `click_bell` task (config defaults: 8×GPU, `num_envs=256`, `group_size=8`, GRPO):

```bash
bash examples/embodiment/run_embodiment.sh robotwin_click_bell_grpo_lingbotvla_lengthhead
```

For other tasks, replace the config with `robotwin_<task>_grpo_lingbotvla_lengthhead`.

### 📊 Evaluation

The `*_eval.yaml` configs set `runner.only_eval: True`:

```bash
bash examples/embodiment/eval_embodiment.sh robotwin_click_bell_grpo_lingbotvla_eval
```

**Clean vs. Randomized** — switch inside `env.eval` of the eval config:

- 🟢 **Clean**: `seeds_path: .../eval_clean_seeds_individual_120.json` + clean branch of `domain_randomization`.
- 🔵 **Randomized**: `seeds_path: .../eval_random_seeds_individual_120.json` + random branch of `domain_randomization`.

### 📥 Released Checkpoints

We release the trained BCP continuation heads on [🤗 HuggingFace](). Download the weights and point the `ckpt_path` in the corresponding `*.yaml` config to the local checkpoint:

```bash
hf download <your-org/BCP-checkpoints> --local-dir /path/to/ckpts
```

```yaml
runner:
  ckpt_path: /path/to/ckpts   # replace with the downloaded checkpoint
```



## 📚 Citing

If you find our work useful, please consider citing our paper:

```bibtex
@article{xu2026continue,
  title={Continue or Replan? Bernoulli-Continuation Policy Learning for Adaptive Horizon Execution},
  author={Xu, Weichen and Liu, Zhenhua and Luo, Lin and Liang, Yaobo and Yao, Chengtang and Mei, Qingyu and Cao, Jian and Cao, Xixin and Zhang, Xing and Yang, Jiaolong and Guo, Baining},
  journal={arXiv preprint arXiv:2608.03483},
  year={2026}
}
```

---

Built on top of the distributed RL framework [**RLinf**](https://github.com/RLinf/RLinf).
