"""Plot actual training logs and compare held-out policy with random baseline."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path, default=Path('results'))
    args = p.parse_args()
    folder = args.output_dir
    with (folder / 'training.csv').open() as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError('No training rows recorded')
    x = [int(r['episode']) for r in rows]
    fig, ax = plt.subplots(figsize=(11, 5), layout='constrained')
    ax.plot(x, [float(r['reward']) for r in rows], alpha=.25, label='Episode reward')
    ax.plot(x, [float(r['mean_reward_100']) for r in rows], label='Rolling mean (up to 100)')
    val = [r for r in rows if r['validation_mean']]
    if val:
        ax.plot([int(r['episode']) for r in val], [float(r['validation_mean']) for r in val], 'o-', label='Validation mean')
    ax.axhline(200, linestyle='--', label='Success threshold')
    ax.set(title='Double DQN training performance', xlabel='Episode', ylabel='Total reward')
    ax.grid(alpha=.2); ax.legend()
    fig.savefig(folder / 'training_rewards.png', dpi=160); plt.close(fig)
    if all((folder / f'{name}.json').exists() for name in ['random_baseline', 'evaluation']):
        random, trained = [json.loads((folder / f'{name}.json').read_text()) for name in ['random_baseline','evaluation']]
        if (random['seed'], random['episodes']) != (trained['seed'], trained['episodes']):
            raise ValueError('Baseline and trained evaluation must use matching seeds and episode counts')
        fig, ax = plt.subplots(figsize=(7,5), layout='constrained')
        ax.bar(['Random agent', 'Double DQN'], [random['mean_reward'], trained['mean_reward']])
        ax.axhline(200, linestyle='--', label='Success threshold'); ax.legend()
        ax.set(title='Held-out evaluation: mean reward', ylabel='Total reward')
        fig.savefig(folder / 'evaluation_comparison.png', dpi=160); plt.close(fig)
    print(f'Plots saved in {folder}')


if __name__ == '__main__':
    main()
