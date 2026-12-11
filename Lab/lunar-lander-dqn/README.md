# 🚀 Lunar Lander — Deep Reinforcement Learning

Deep Learning assignment (AI25) | PyTorch · Gymnasium · Double DQN

## 🎯 Objective

Train an agent to land a spacecraft in the designated landing area in `LunarLander-v3`, a discrete-action Box2D environment. The agent learns from rewards rather than labelled examples.

**Status:** Training and held-out evaluation completed locally in VS Code. The trained Double DQN agent outperformed the random baseline and exceeded the mean-reward success threshold of 200, as shown in the recorded evaluation plot. Trained weights were saved locally in `checkpoints/best_model.pth`.

## 🧠 Method

The agent receives eight observations: horizontal and vertical position, horizontal and vertical velocity, angle, angular velocity, and ground contact for each leg. It chooses one of four actions: no thrust, left engine, main engine or right engine.

The Q-network is an MLP with layers `8 → 128 → 128 → 4`, ReLU activations in the hidden layers and linear output. It estimates the expected discounted return of each action. Exploration uses epsilon-greedy selection, and experiences are stored in a replay buffer to reduce correlations between consecutive updates.

Double DQN is a variant of DQN. The online network chooses the next action, while the target network estimates its value:

`y = r + gamma * (1 - terminated) * Q_target(s_next, argmax_a Q_online(s_next, a))`

A true terminal transition has no future return. Time-limit truncation ends the episode but does not suppress bootstrapping. The loss is Huber (Smooth L1); Adam updates the online network and soft updates slowly move the target network toward the online network. Separating action selection from evaluation can reduce overestimation bias.

### Default hyperparameters

| Parameter | Value |
| --- | ---: |
| Training budget | 2,000 episodes |
| Learning rate | 0.0005 |
| Discount gamma | 0.99 |
| Soft-update tau | 0.005 |
| Batch size | 64 |
| Replay capacity | 100,000 |
| Warm-up | 1,000 transitions |
| Update frequency | Every 4 environment steps |
| Epsilon | 1.0 to 0.05 over 100,000 steps |
| Seed | 42 |
| Save / validation interval | 50 episodes |

These are starting hyperparameters, not verified optimal settings. Results may vary across seeds and dependency versions.

## 🛠️ Setup (Windows / VS Code / PowerShell)

The local environment uses Python 3.13.7 and uv. Open the `lunar-lander-dqn` directory (the directory containing `pyproject.toml`) in VS Code. If starting from the course repository root, run:

```powershell
cd Lab/lunar-lander-dqn
```

With uv installed, ensure `pyproject.toml` permits Python 3.13 (for example, `requires-python = ">=3.11,<3.14"`) and `.python-version` specifies `3.13`. Then run:

```powershell
uv sync
uv run python --version
```

This creates or synchronizes the project environment and lockfile. If Python 3.13 is not available, install it with `uv python install 3.13`. If Box2D installation fails because a wheel is unavailable, inspect the error; a native C++ build toolchain and SWIG may be required. Do not mix Python environments.

## ▶️ Reproduce the experiment

The commands below are for reproducing the experiment. Training and non-rendered evaluation overwrite files in their default output directories; back up existing results and weights or choose separate output directories before rerunning.

### 1. Tests and smoke run

```powershell
uv run python -m unittest discover -s tests -v
uv run python -m src.train --episodes 2 --eval-every 1 --val-episodes 1 --save-every 1 --output-dir smoke_results --checkpoint-dir smoke_checkpoints
```

The smoke run is only an environment check, not a trained submission. Delete the two smoke directories afterwards or keep them outside the final repository.

### 2. Train and validate

```powershell
uv run python -m src.train --episodes 2000 --early-stop
```

The script records actual rewards, loss and validation scores. Every 50 episodes it saves network weights and evaluates a greedy policy using 20 fixed validation seeds (200000–200019). `best_model.pth` is selected by validation reward, not by the test set. `last_model.pth` is also saved during normal shutdown or Ctrl+C. Saved files contain model weights, not optimizer state or replay memory; they are for inference, not exact resumption. Training uses distinct seeds starting at 43. CPU is the default; `--device cuda` is optional if a compatible PyTorch/CUDA installation is available.

### 3. Independent evaluation and baseline

```powershell
uv run python -m src.evaluate --random --episodes 100
uv run python -m src.evaluate --model checkpoints/best_model.pth --episodes 100
uv run python -m src.plot_results
```

Both policies are evaluated on the same independent seeds (300000–300099). The final criterion is a greedy-policy mean reward of at least 200 across 100 evaluation episodes. This is a reward criterion, not a measured physical landing rate. If the criterion is not met, use validation results to improve training; avoid repeatedly tuning on the held-out test set. If you rerun a final evaluation after tuning, choose fresh, previously unused test seeds for both policies and disclose that change.

### 4. Watch the trained agent locally

```powershell
uv run python -m src.evaluate --model checkpoints/best_model.pth --episodes 3 --render
```

The render option displays three episodes without updating the model or overwriting the saved evaluation CSV/JSON files.

## 📊 Results

### Training performance

![Double DQN training performance](results/training_rewards.png)

The agent initially received negative rewards. As training progressed, its rolling mean reward improved, although individual episode rewards and periodic validation scores fluctuated. Toward the end of the run (approximately 1,100 training episodes, read from the plot), both the rolling training mean and validation mean exceeded the success threshold of 200.

### Held-out evaluation

![Held-out mean reward comparison](results/evaluation_comparison.png)

| Metric | Random baseline | Double DQN |
| --- | ---: | ---: |
| Mean reward (approximate, from plot) | −200 | +220 |
| Mean reward threshold (200) reached | No | Yes |

The trained agent improved the mean reward by approximately **420 points** compared with random actions. The evaluation plot shows that the trained policy exceeded the chosen success threshold on held-out episodes.

The values above are rounded estimates read from the generated plots, not exact JSON measurements. The original numerical results, episode count, standard deviation, minimum and maximum rewards, and fraction of episodes scoring at least 200 are recorded in [`results/evaluation.json`](results/evaluation.json) and [`results/random_baseline.json`](results/random_baseline.json). Per-episode rewards and training settings are available in the CSV logs and [`results/config.json`](results/config.json). The default evaluation protocol uses 100 episodes per policy; consult the JSON files for the actual run counts and exact means.

### Discussion and limitations

- The improvement over the random baseline indicates that the agent learned a useful control policy rather than relying solely on random actions.
- Performance fluctuated during training, which is why the best model is selected using validation scores instead of assuming the last model is best.
- A mean reward above 200 does not guarantee that every landing is successful, and the fraction of episodes above 200 is not a physical landing-success rate.
- This comparison does not establish that Double DQN is better than standard DQN or PPO. No multi-seed robustness study or systematic hyperparameter tuning is reported here.

## 📁 Project structure

```text
src/
  __init__.py       # Python package
  model.py          # Neural network
  agent.py          # Double DQN and epsilon-greedy actions
  replay_buffer.py  # Experience replay
  train.py          # Training, validation, checkpointing
  evaluate.py       # Independent evaluation and baseline
  plot_results.py   # Actual training and evaluation plots
tests/test_core.py  # Unit and synthetic integration tests
checkpoints/        # Generated PyTorch weights (ignored by Git)
  best_model.pth
  last_model.pth
  episode_*.pth
results/
  config.json
  training.csv
  training_rewards.png
  evaluation.csv
  evaluation.json
  random_baseline.csv
  random_baseline.json
  evaluation_comparison.png
.gitignore          # Excludes generated weights and temporary files
.python-version     # Project Python version
pyproject.toml      # Dependencies
uv.lock             # Locked dependency versions
README.md           # Project documentation
```

## 📦 Model and submission

- The trained weights are saved in `checkpoints/best_model.pth` and can be loaded using the architecture in `src/model.py`.
- The `.pth` files are intentionally excluded from Git. Submit `best_model.pth` separately through itslearning, together with the GitHub repository link, as preferred by the assignment.
- Commit the source code, README, lockfile, metrics and plots to make the experiment reproducible and the results easy to inspect.
- If the course tournament requires a specific model format or interface, confirm it with the teacher; the assignment pages do not specify one.

## 📚 References and AI disclosure

- [Gymnasium LunarLander documentation](https://gymnasium.farama.org/environments/box2d/lunar_lander/)
- [PyTorch reinforcement learning tutorial](https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning.html)
- [Deep Reinforcement Learning with Double Q-learning](https://arxiv.org/abs/1509.06461), van Hasselt, Guez and Silver.
- [Human-level control through deep reinforcement learning](https://doi.org/10.1038/nature14236), Mnih et al.

OpenAI ChatGPT was used to generate the initial code, tests, documentation and suggested experimental protocol. The implementation is independently generated rather than copied from an existing repository. The model was trained and evaluated locally by the student. ChatGPT also provided explanations of the implementation and helped update this README after training. The referenced sources provide conceptual and API guidance.
