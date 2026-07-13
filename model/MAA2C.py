"""Multi-agent Advantage Actor-Critic with centralized value functions."""

from __future__ import annotations

import torch
from torch.distributions import Categorical
from torch.nn import functional as F
from torch.nn.utils import clip_grad_norm_

from .common import MLP, local_observation, prepare_transition


class MAA2CAgent:
    """One CTDE A2C agent with a local actor and centralized critic."""

    def __init__(self, agent_nb, action_dim, hidden_layer, state_dim, args, agent_index):
        self.state_dim = state_dim
        self.device = torch.device(args.device)
        self.discount_factor = args.discount_factor
        self.max_grad_norm = args.max_grad_norm
        self.entropy_coef = getattr(args, "entropy_coef", 0.01)
        self.value_coef = getattr(args, "value_coef", 0.5)

        self.actor = MLP(state_dim, hidden_layer, action_dim).to(self.device)
        self.critic = MLP(state_dim * agent_nb, hidden_layer, 1).to(self.device)
        self.actor_optimiser = torch.optim.Adam(self.actor.parameters(), lr=args.lr_actor)
        self.critic_optimiser = torch.optim.Adam(self.critic.parameters(), lr=args.lr_critic)
        self.agent_index = agent_index

    def distribution(self, observations):
        return Categorical(logits=self.actor(observations))

    @torch.no_grad()
    def get_next_action(self, state, evaluation_episode=False):
        distribution = self.distribution(state.to(self.device).float())
        return distribution.probs.argmax(dim=-1) if evaluation_episode else distribution.sample()

    def train_networks(self, transition, idx):
        states, actions, rewards, next_states, dones = prepare_transition(transition, self.device)
        observations = local_observation(states, self.state_dim, idx)

        values = self.critic(states).squeeze(1)
        with torch.no_grad():
            next_values = self.critic(next_states).squeeze(1)
            returns = rewards + (1.0 - dones) * self.discount_factor * next_values
            advantages = returns - values

        distribution = self.distribution(observations)
        entropy = distribution.entropy().mean()
        actor_loss = -(distribution.log_prob(actions) * advantages).mean() - self.entropy_coef * entropy
        critic_loss = self.value_coef * F.mse_loss(values, returns)

        self.actor_optimiser.zero_grad()
        actor_loss.backward()
        clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
        self.actor_optimiser.step()

        self.critic_optimiser.zero_grad()
        critic_loss.backward()
        clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
        self.critic_optimiser.step()
        return actor_loss.item(), critic_loss.item(), entropy.item()
