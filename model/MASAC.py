"""Discrete multi-agent Soft Actor-Critic with centralized critics."""

from __future__ import annotations

import math

import torch
from torch.distributions import Categorical
from torch.nn import functional as F
from torch.nn.utils import clip_grad_norm_

from .common import MLP, local_observation, prepare_transition, soft_update


class SACAgent:
    """One MASAC agent: decentralized actor and twin centralized critics."""

    def __init__(self, agent_nb, action_dim, hidden_layer, state_dim, args, agent_index):
        self.action_dim = action_dim
        self.state_dim = state_dim
        self.device = torch.device(args.device)
        self.discount_factor = args.discount_factor
        self.max_grad_norm = args.max_grad_norm
        self.tau = args.tau

        joint_state_dim = state_dim * agent_nb
        self.critic_local = MLP(joint_state_dim, hidden_layer, action_dim).to(self.device)
        self.critic_local2 = MLP(joint_state_dim, hidden_layer, action_dim).to(self.device)
        self.critic_target = MLP(joint_state_dim, hidden_layer, action_dim).to(self.device)
        self.critic_target2 = MLP(joint_state_dim, hidden_layer, action_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic_local.state_dict())
        self.critic_target2.load_state_dict(self.critic_local2.state_dict())

        self.actor_local = MLP(state_dim, hidden_layer, action_dim).to(self.device)
        self.critic_optimiser = torch.optim.Adam(self.critic_local.parameters(), lr=args.lr_critic)
        self.critic_optimiser2 = torch.optim.Adam(self.critic_local2.parameters(), lr=args.lr_critic)
        self.actor_optimiser = torch.optim.Adam(self.actor_local.parameters(), lr=args.lr_actor)

        initial_alpha = max(float(args.ALPHA_INITIAL), 1e-8)
        self.log_alpha = torch.tensor(
            math.log(initial_alpha), device=self.device, requires_grad=True
        )
        self.alpha_optimiser = torch.optim.Adam([self.log_alpha], lr=args.lr_alpha)
        self.target_entropy = torch.tensor(math.log(action_dim), device=self.device)
        self.alpha = self.log_alpha.exp().detach()
        self.agent_index = agent_index

    def action_probabilities(self, observations: torch.Tensor):
        probabilities = torch.softmax(self.actor_local(observations), dim=-1)
        return probabilities, torch.log(probabilities.clamp_min(1e-8))

    @torch.no_grad()
    def get_next_action(self, state, evaluation_episode=False):
        probabilities, _ = self.action_probabilities(state.to(self.device).float())
        if evaluation_episode:
            return probabilities.argmax(dim=-1)
        return Categorical(probabilities).sample()

    def get_action_info(self, states, idx):
        return self.action_probabilities(local_observation(states, self.state_dim, idx))

    def online_q_values(self, states):
        return torch.minimum(self.critic_local(states), self.critic_local2(states))

    def target_q_values(self, states):
        return torch.minimum(self.critic_target(states), self.critic_target2(states))

    def critic_loss(self, states, actions, rewards, next_states, dones, idx):
        with torch.no_grad():
            next_probabilities, next_log_probabilities = self.get_action_info(next_states, idx)
            next_values = (
                next_probabilities
                * (self.target_q_values(next_states) - self.alpha * next_log_probabilities)
            ).sum(dim=1)
            targets = rewards + (1.0 - dones) * self.discount_factor * next_values

        q1 = self.critic_local(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        q2 = self.critic_local2(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        return 0.5 * F.mse_loss(q1, targets), 0.5 * F.mse_loss(q2, targets)

    def actor_loss(self, states, probabilities, log_probabilities):
        q_values = self.online_q_values(states).detach()
        return (probabilities * (self.alpha * log_probabilities - q_values)).sum(dim=1).mean()

    def temperature_loss(self, probabilities, log_probabilities):
        entropy_error = (log_probabilities + self.target_entropy).detach()
        return -(probabilities.detach() * self.log_alpha * entropy_error).sum(dim=1).mean()

    def train_networks(self, transition, idx):
        states, actions, rewards, next_states, dones = prepare_transition(transition, self.device)

        critic_loss, critic2_loss = self.critic_loss(
            states, actions, rewards, next_states, dones, idx
        )
        self.critic_optimiser.zero_grad()
        critic_loss.backward()
        clip_grad_norm_(self.critic_local.parameters(), self.max_grad_norm)
        self.critic_optimiser.step()

        self.critic_optimiser2.zero_grad()
        critic2_loss.backward()
        clip_grad_norm_(self.critic_local2.parameters(), self.max_grad_norm)
        self.critic_optimiser2.step()

        probabilities, log_probabilities = self.get_action_info(states, idx)
        actor_loss = self.actor_loss(states, probabilities, log_probabilities)
        self.actor_optimiser.zero_grad()
        actor_loss.backward()
        clip_grad_norm_(self.actor_local.parameters(), self.max_grad_norm)
        self.actor_optimiser.step()

        probabilities, log_probabilities = self.get_action_info(states, idx)
        alpha_loss = self.temperature_loss(probabilities, log_probabilities)
        self.alpha_optimiser.zero_grad()
        alpha_loss.backward()
        self.alpha_optimiser.step()
        self.alpha = self.log_alpha.exp().detach()

        soft_update(self.critic_target, self.critic_local, self.tau)
        soft_update(self.critic_target2, self.critic_local2, self.tau)
        return actor_loss.item(), critic_loss.item(), critic2_loss.item(), alpha_loss.item()
