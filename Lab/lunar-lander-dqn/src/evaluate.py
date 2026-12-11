"""Evaluate frozen policy on independent seeds; optionally watch one episode."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from .model import QNetwork
from .agent import resolve_device

ENV_ID = 'LunarLander-v3'


def make_env(render_mode=None):
    import gymnasium as gym
    return gym.make(ENV_ID, render_mode=render_mode)


def evaluate_policy(env, action_fn, episodes, seed):
    if episodes < 1:
        raise ValueError('episodes must be positive')
    scores = []
    for i in range(episodes):
        state, _ = env.reset(seed=seed + i)
        total = 0.0
        while True:
            state, reward, terminated, truncated, _ = env.step(action_fn(state))
            total += reward
            if terminated or truncated:
                break
        scores.append(float(total))
    return scores


def summarize(scores):
    return {'episodes': len(scores), 'mean_reward': float(np.mean(scores)),
            'std_reward': float(np.std(scores)), 'min_reward': float(np.min(scores)),
            'max_reward': float(np.max(scores)),
            'fraction_reward_ge_200': float(np.mean(np.asarray(scores) >= 200)),
            'meets_mean_200': bool(np.mean(scores) >= 200)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', default='checkpoints/best_model.pth')
    p.add_argument('--episodes', type=int, default=100)
    p.add_argument('--seed', type=int, default=300_000)
    p.add_argument('--device', default='cpu')
    p.add_argument('--random', action='store_true', help='Evaluate a random baseline instead')
    p.add_argument('--render', action='store_true')
    p.add_argument('--output-dir', type=Path, default=Path('results'))
    args = p.parse_args()
    if args.episodes < 1:
        p.error('--episodes must be positive')
    torch.set_num_threads(1)
    device = resolve_device(args.device)
    rng = np.random.default_rng(args.seed)
    if args.random:
        def action(state):
            return int(rng.integers(4))
    else:
        model = QNetwork().to(device)
        model.load_state_dict(torch.load(args.model, map_location=device, weights_only=True))
        model.eval()
        @torch.no_grad()
        def action(state):
            return int(model(torch.as_tensor(state, dtype=torch.float32, device=device)).argmax().item())
    env = make_env('human' if args.render else None)
    try:
        scores = evaluate_policy(env, action, args.episodes, args.seed)
    finally:
        env.close()
    summary = summarize(scores)
    print(json.dumps(summary, indent=2))
    if not args.render:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        stem = 'random_baseline' if args.random else 'evaluation'
        with (args.output_dir / f'{stem}.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['episode', 'seed', 'reward'])
            writer.writerows((i+1, args.seed+i, r) for i, r in enumerate(scores))
        (args.output_dir / f'{stem}.json').write_text(json.dumps({**summary, 'seed': args.seed, 'model': None if args.random else args.model}, indent=2)+'\n')


if __name__ == '__main__':
    main()
