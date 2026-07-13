"""Multi-agent PPO with decentralized actors and centralized value functions."""

from __future__ import annotations

import torch
from torch.distributions import Categorical
from torch.nn import functional as F
from torch.nn.utils import clip_grad_norm_

from .common import MLP, local_observation, prepare_transition


class MAPPOAgent:
    """One CTDE PPO agent using one-step returns for the supplied rollout batch."""

    def __init__(self, agent_nb, action_dim, hidden_layer, state_dim, args, agent_index):
        self.state_dim = state_dim
        self.device = torch.device(args.device)
        self.discount_factor = args.discount_factor
        self.max_grad_norm = args.max_grad_norm
        self.clip_ratio = getattr(args, "ppo_clip", 0.2)
        self.ppo_epochs = getattr(args, "ppo_epochs", 4)
        self.entropy_coef = getattr(args, "entropy_coef", 0.01)
        self.value_coef = getattr(args, "value_coef", 0.5)

        self.actor = MLP(state_dim, hidden_layer, action_dim).to(self.device)
        self.actor_old = MLP(state_dim, hidden_layer, action_dim).to(self.device)
        self.actor_old.load_state_dict(self.actor.state_dict())
        self.critic = MLP(state_dim * agent_nb, hidden_layer, 1).to(self.device)
        self.actor_optimiser = torch.optim.Adam(self.actor.parameters(), lr=args.lr_actor)
        self.critic_optimiser = torch.optim.Adam(self.critic.parameters(), lr=args.lr_critic)
        self.agent_index = agent_index

    @staticmethod
    def distribution(actor, observations):
        return Categorical(logits=actor(observations))

    @torch.no_grad()
    def get_next_action(self, state, evaluation_episode=False):
        state = state.to(self.device).float()
        actor = self.actor if evaluation_episode else self.actor_old
        distribution = self.distribution(actor, state)
        return distribution.probs.argmax(dim=-1) if evaluation_episode else distribution.sample()

    def train_networks(self, transition, idx):
        states, actions, rewards, next_states, dones = prepare_transition(transition, self.device)
        observations = local_observation(states, self.state_dim, idx)

        with torch.no_grad():
            old_distribution = self.distribution(self.actor_old, observations)
            old_log_probabilities = old_distribution.log_prob(actions)
            old_values = self.critic(states).squeeze(1)
            next_values = self.critic(next_states).squeeze(1)
            returns = rewards + (1.0 - dones) * self.discount_factor * next_values
            advantages = returns - old_values
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

        actor_loss = critic_loss = entropy = None
        for _ in range(self.ppo_epochs):
            distribution = self.distribution(self.actor, observations)
            log_probabilities = distribution.log_prob(actions)
            ratios = (log_probabilities - old_log_probabilities).exp()
            unclipped = ratios * advantages
            clipped = ratios.clamp(1.0 - self.clip_ratio, 1.0 + self.clip_ratio) * advantages
            entropy = distribution.entropy().mean()
            actor_loss = -torch.minimum(unclipped, clipped).mean() - self.entropy_coef * entropy

            self.actor_optimiser.zero_grad()
            actor_loss.backward()
            clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            self.actor_optimiser.step()

            values = self.critic(states).squeeze(1)
            critic_loss = self.value_coef * F.mse_loss(values, returns)
            self.critic_optimiser.zero_grad()
            critic_loss.backward()
            clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.critic_optimiser.step()

        self.actor_old.load_state_dict(self.actor.state_dict())
        return actor_loss.item(), critic_loss.item(), entropy.item()
