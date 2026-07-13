"""Independent multi-agent Double DQN with target networks."""

from __future__ import annotations

import random

import torch
from torch.nn import functional as F
from torch.nn.utils import clip_grad_norm_

from .common import MLP, local_observation, prepare_transition, soft_update


class MADQNAgent:
    """One decentralized DQN agent sharing a common environment with peer agents."""

    def __init__(self, agent_nb, action_dim, hidden_layer, state_dim, args, agent_index):
        del agent_nb
        self.action_dim = action_dim
        self.state_dim = state_dim
        self.device = torch.device(args.device)
        self.discount_factor = args.discount_factor
        self.max_grad_norm = args.max_grad_norm
        self.tau = args.tau
        self.epsilon_start = getattr(args, "epsilon_start", 1.0)
        self.epsilon_end = getattr(args, "epsilon_end", 0.05)
        self.epsilon_decay = max(1, getattr(args, "epsilon_decay", 20000))
        self.action_steps = 0

        self.q_local = MLP(state_dim, hidden_layer, action_dim).to(self.device)
        self.q_target = MLP(state_dim, hidden_layer, action_dim).to(self.device)
        self.q_target.load_state_dict(self.q_local.state_dict())
        self.optimiser = torch.optim.Adam(self.q_local.parameters(), lr=args.lr_critic)
        self.agent_index = agent_index

    @property
    def epsilon(self):
        fraction = min(1.0, self.action_steps / self.epsilon_decay)
        return self.epsilon_start + fraction * (self.epsilon_end - self.epsilon_start)

    @torch.no_grad()
    def get_next_action(self, state, evaluation_episode=False):
        state = state.to(self.device).float()
        self.action_steps += int(not evaluation_episode)
        if not evaluation_episode and random.random() < self.epsilon:
            return torch.randint(self.action_dim, state.shape[:-1], device=self.device)
        return self.q_local(state).argmax(dim=-1)

    def train_networks(self, transition, idx):
        states, actions, rewards, next_states, dones = prepare_transition(transition, self.device)
        observations = local_observation(states, self.state_dim, idx)
        next_observations = local_observation(next_states, self.state_dim, idx)

        q_values = self.q_local(observations).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_actions = self.q_local(next_observations).argmax(dim=1, keepdim=True)
            next_q = self.q_target(next_observations).gather(1, next_actions).squeeze(1)
            targets = rewards + (1.0 - dones) * self.discount_factor * next_q

        loss = F.smooth_l1_loss(q_values, targets)
        self.optimiser.zero_grad()
        loss.backward()
        clip_grad_norm_(self.q_local.parameters(), self.max_grad_norm)
        self.optimiser.step()
        soft_update(self.q_target, self.q_local, self.tau)
        return loss.item()
