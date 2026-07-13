"""Shared neural-network and transition helpers for multi-agent models."""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.net(inputs)


def local_observation(states: torch.Tensor, state_dim: int, agent_idx: int) -> torch.Tensor:
    """Extract one agent's observation from a flattened joint state."""
    start = state_dim * agent_idx
    return states[:, start : start + state_dim]


def prepare_transition(transition: Sequence[torch.Tensor], device: torch.device | str):
    """Move a five-field transition batch to a model device and normalize shapes."""
    if len(transition) != 5:
        raise ValueError("transition must contain (state, action, reward, next_state, done)")
    states, actions, rewards, next_states, dones = (item.to(device) for item in transition)
    return (
        states.float(),
        actions.long().view(-1),
        rewards.float().view(-1),
        next_states.float(),
        dones.float().view(-1),
    )


def soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    with torch.no_grad():
        for target_param, source_param in zip(target.parameters(), source.parameters()):
            target_param.mul_(1.0 - tau).add_(source_param, alpha=tau)
