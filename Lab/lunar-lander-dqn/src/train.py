"""Train a Double DQN agent; save periodic snapshots and best validation model."""
import argparse
import csv
import json
from collections import deque
from pathlib import Path
import numpy as np
import torch
from .agent import DQNAgent, resolve_device
from .replay_buffer import ReplayBuffer
from .evaluate import make_env, evaluate_policy


def save_weights(model, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, tmp)
    tmp.replace(path)


def epsilon_at(step, decay_steps):
    return 1.0 - 0.95 * min(step / decay_steps, 1.0)


def train(args, env_factory=make_env):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = resolve_device(args.device)
    agent = DQNAgent(device=device, lr=args.lr, seed=args.seed)
    memory = ReplayBuffer(seed=args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()}
    config['resolved_device'] = str(device)
    (args.output_dir / 'config.json').write_text(json.dumps(config, indent=2)+'\n')
    env = env_factory()
    val_env = env_factory()
    recent = deque(maxlen=100)
    best = -float('inf')
    steps = 0
    try:
        with (args.output_dir / 'training.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['episode','steps','reward','mean_reward_100','epsilon','mean_loss','validation_mean'])
            for episode in range(1, args.episodes+1):
                state, _ = env.reset(seed=args.seed+episode)
                total, losses = 0.0, []
                while True:
                    epsilon = epsilon_at(steps, args.decay_steps)
                    action = agent.act(state, epsilon)
                    next_state, reward, terminated, truncated, _ = env.step(action)
                    # Truncation ends the episode but does not mask bootstrapping.
                    memory.add(state, action, reward, next_state, terminated)
                    state = next_state
                    total += reward
                    steps += 1
                    if len(memory) >= max(args.warmup, args.batch_size) and steps % args.train_every == 0:
                        losses.append(agent.learn(memory.sample(args.batch_size)))
                    if terminated or truncated:
                        break
                recent.append(total)
                average = float(np.mean(recent))
                val_mean = None
                if episode % args.save_every == 0 or episode == args.episodes:
                    save_weights(agent.online, args.checkpoint_dir / f'episode_{episode:05d}.pth')
                if episode % args.eval_every == 0 or episode == args.episodes:
                    scores = evaluate_policy(val_env, agent.act, args.val_episodes, 200_000)
                    val_mean = float(np.mean(scores))
                    if val_mean > best:
                        best = val_mean
                        save_weights(agent.online, args.checkpoint_dir / 'best_model.pth')
                    print(f'Validation episode {episode}: {val_mean:.1f} (best {best:.1f})', flush=True)
                writer.writerow([episode, steps, total, average, epsilon,
                                 float(np.mean(losses)) if losses else '', val_mean if val_mean is not None else ''])
                f.flush()
                if episode % 10 == 0 or episode == 1:
                    print(f'Episode {episode:4d} | reward {total:7.1f} | avg100 {average:7.1f} | eps {epsilon:.3f}', flush=True)
                if args.early_stop and val_mean is not None and val_mean >= 200 and len(recent) == 100 and average >= 200:
                    print('Training and validation threshold reached; run independent final evaluation.')
                    break
    finally:
        save_weights(agent.online, args.checkpoint_dir / 'last_model.pth')
        env.close()
        val_env.close()
    return best


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--episodes', type=int, default=2000)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cpu')
    p.add_argument('--lr', type=float, default=5e-4)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--warmup', type=int, default=1000)
    p.add_argument('--decay-steps', type=int, default=100_000)
    p.add_argument('--train-every', type=int, default=4)
    p.add_argument('--save-every', type=int, default=50)
    p.add_argument('--eval-every', type=int, default=50)
    p.add_argument('--val-episodes', type=int, default=20)
    p.add_argument('--early-stop', action='store_true')
    p.add_argument('--output-dir', type=Path, default=Path('results'))
    p.add_argument('--checkpoint-dir', type=Path, default=Path('checkpoints'))
    args = p.parse_args()
    for name in ['episodes','batch_size','warmup','decay_steps','train_every','save_every','eval_every','val_episodes']:
        if getattr(args, name) < 1:
            p.error(f'--{name.replace("_", "-")} must be positive')
    if max(args.batch_size, args.warmup) > 100_000 or args.lr <= 0 or args.seed < 0:
        p.error('invalid replay size, learning rate or seed')
    return args


if __name__ == '__main__':
    train(parse_args())
