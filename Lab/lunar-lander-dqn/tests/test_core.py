import argparse
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from src.model import QNetwork
from src.agent import DQNAgent
from src.replay_buffer import ReplayBuffer
from src.evaluate import evaluate_policy, summarize
from src.train import train, epsilon_at


class ToyEnvironment:
    """Synthetic fixture for integration tests only; not LunarLander."""
    def reset(self, seed=None):
        self.step_count = 0
        return np.zeros(8, dtype=np.float32), {}
    def step(self, action):
        self.step_count += 1
        return np.full(8, self.step_count, dtype=np.float32), 1.0, False, self.step_count == 3, {}
    def close(self):
        pass


class CoreTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)

    def test_network_shape(self):
        self.assertEqual(QNetwork()(torch.zeros(5, 8)).shape, (5, 4))

    def test_replay_wrap(self):
        memory = ReplayBuffer(capacity=3)
        for i in range(5):
            memory.add(np.full(8, i), i % 4, i, np.full(8, i+1), False)
        self.assertEqual(len(memory), 3)
        self.assertEqual(set(memory.sample(3)[2]), {2,3,4})

    def test_learning_updates_weights(self):
        agent = DQNAgent()
        memory = ReplayBuffer()
        for i in range(64):
            memory.add(np.ones(8), i%4, 1, np.zeros(8), True)
        old = [p.detach().clone() for p in agent.online.parameters()]
        loss = agent.learn(memory.sample(64))
        self.assertTrue(np.isfinite(loss))
        self.assertTrue(any(not torch.equal(p, q) for p,q in zip(old, agent.online.parameters())))
        self.assertTrue(all(p.grad is None for p in agent.target.parameters()))
        self.assertIn(agent.act(np.zeros(8)), range(4))

    def test_terminal_vs_nonterminal_target(self):
        agent = DQNAgent(lr=0.0, gamma=.99)
        with torch.no_grad():
            for network in (agent.online, agent.target):
                for p in network.parameters():
                    p.zero_()
            agent.online.layers[-1].bias.copy_(torch.tensor([0., 2., 0., 0.]))
            agent.target.layers[-1].bias.copy_(torch.tensor([0., 3., 9., 0.]))
        # Online selects 1 even though target prefers 2 (Double DQN).
        states = np.zeros((2,8), np.float32)
        batch = (states, np.zeros(2,np.int64), np.ones(2,np.float32), states, np.array([1.,0.],np.float32))
        self.assertAlmostEqual(agent.learn(batch), (0.5 + (1+.99*3-.5))/2, places=5)

    def test_eval_and_epsilon(self):
        self.assertEqual(evaluate_policy(ToyEnvironment(), lambda s: 0, 3, 10), [3.,3.,3.])
        self.assertTrue(summarize([199.,201.])['meets_mean_200'])
        self.assertAlmostEqual(epsilon_at(100, 100), .05)

    def test_training_pipeline_and_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            args = argparse.Namespace(seed=42, device='cpu', lr=.0005, output_dir=path/'results', checkpoint_dir=path/'checkpoints', episodes=4, warmup=2, batch_size=2, train_every=1, decay_steps=10, save_every=2, eval_every=2, val_episodes=2, early_stop=False)
            self.assertEqual(train(args, ToyEnvironment), 3.)
            for name in ['best_model.pth', 'last_model.pth', 'episode_00002.pth', 'episode_00004.pth']:
                self.assertTrue((args.checkpoint_dir/name).exists())
            net = QNetwork()
            net.load_state_dict(torch.load(args.checkpoint_dir/'best_model.pth', weights_only=True))
            self.assertEqual(net(torch.zeros(8)).shape, (4,))
            self.assertEqual(len((args.output_dir/'training.csv').read_text().splitlines()), 5)


if __name__ == '__main__':
    unittest.main()
