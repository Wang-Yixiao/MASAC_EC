from types import SimpleNamespace
import unittest

import torch

from model import MAA2CAgent, MADQNAgent, MAPPOAgent, SACAgent


def model_args():
    return SimpleNamespace(
        device="cpu",
        discount_factor=0.99,
        max_grad_norm=0.5,
        tau=0.01,
        lr_actor=1e-3,
        lr_critic=1e-3,
        lr_alpha=1e-4,
        ALPHA_INITIAL=0.98,
        epsilon_start=0.2,
        epsilon_end=0.05,
        epsilon_decay=100,
        entropy_coef=0.01,
        value_coef=0.5,
        ppo_clip=0.2,
        ppo_epochs=2,
    )


class ModelSmokeTests(unittest.TestCase):
    agents = (SACAgent, MADQNAgent, MAA2CAgent, MAPPOAgent)

    def setUp(self):
        torch.manual_seed(7)
        self.agent_count = 3
        self.observation_dim = 8
        self.action_dim = 4
        self.batch_size = 6
        joint_dim = self.agent_count * self.observation_dim
        self.transition = (
            torch.randn(self.batch_size, joint_dim),
            torch.randint(self.action_dim, (self.batch_size,)),
            torch.randn(self.batch_size),
            torch.randn(self.batch_size, joint_dim),
            torch.tensor([0, 0, 0, 0, 0, 1]),
        )

    def test_all_agents_select_valid_actions_and_train(self):
        for agent_type in self.agents:
            with self.subTest(agent=agent_type.__name__):
                agent = agent_type(
                    self.agent_count,
                    self.action_dim,
                    16,
                    self.observation_dim,
                    model_args(),
                    1,
                )
                observation = torch.randn(self.observation_dim)
                action = agent.get_next_action(observation, evaluation_episode=False)
                self.assertGreaterEqual(int(action), 0)
                self.assertLess(int(action), self.action_dim)
                losses = agent.train_networks(self.transition, idx=0)
                values = losses if isinstance(losses, tuple) else (losses,)
                self.assertTrue(all(torch.isfinite(torch.tensor(value)) for value in values))

    def test_sac_target_networks_start_synchronized(self):
        agent = SACAgent(
            self.agent_count,
            self.action_dim,
            16,
            self.observation_dim,
            model_args(),
            1,
        )
        for online, target in zip(agent.critic_local.parameters(), agent.critic_target.parameters()):
            self.assertTrue(torch.equal(online, target))


if __name__ == "__main__":
    unittest.main()
