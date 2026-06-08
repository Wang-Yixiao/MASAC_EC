import numpy as np
import torch
import torch.nn as nn
# import copy
from torch.distributions import Categorical
from torch.nn.utils import clip_grad_norm_

torch.set_printoptions(precision=4, sci_mode=True, linewidth=2048)
np.set_printoptions(precision=4, linewidth=2048)


class Network(torch.nn.Module):

    def __init__(self, hidden_layer, input_dimension, output_dimension, output_activation=torch.nn.Identity()):
        super(Network, self).__init__()
        self.nn = nn.Sequential(
            nn.Linear(input_dimension, hidden_layer),
            nn.ReLU(),
            nn.Linear(hidden_layer, hidden_layer),
            nn.ReLU(),
            nn.Linear(hidden_layer, output_dimension)
        )
        self.output_activation = output_activation

    def forward(self, inputs):
        output = self.output_activation(self.nn(inputs))
        return output


class SACAgent(object):

    def __init__(self, agent_nb, action_dim, hidden_layer, state_dim, args, agent_index):
        self.action_dim = action_dim
        self.max_grad_norm = args.max_grad_norm
        self.tau = args.tau
        self.device = args.device
        self.state_dim = state_dim
        self.batch_size = args.batch_size
        self.discount_factor = args.discount_factor
        self.critic_local = Network(input_dimension=state_dim * agent_nb, hidden_layer=hidden_layer,
                                    output_dimension=action_dim).to(self.device)
        self.critic_local2 = Network(input_dimension=state_dim * agent_nb, hidden_layer=hidden_layer,
                                     output_dimension=action_dim).to(self.device)
        self.critic_optimiser = torch.optim.Adam(self.critic_local.parameters(),
                                                 lr=args.lr_critic)
        self.critic_optimiser2 = torch.optim.Adam(self.critic_local2.parameters(),
                                                  lr=args.lr_critic)

        self.critic_target = Network(input_dimension=state_dim * agent_nb, hidden_layer=hidden_layer,
                                     output_dimension=action_dim).to(self.device)
        self.critic_target2 = Network(input_dimension=state_dim * agent_nb, hidden_layer=hidden_layer,
                                      output_dimension=action_dim).to(self.device)
        self.soft_update_target_networks(tau=self.tau)
        self.actor_local = Network(
            input_dimension=state_dim, hidden_layer=hidden_layer,
            output_dimension=action_dim, output_activation=torch.nn.Softmax(dim=-1),
        ).to(self.device)
        self.actor_optimiser = torch.optim.Adam(self.actor_local.parameters(),
                                                lr=args.lr_actor)
        self.target_entropy = torch.tensor(1.0 * -np.log(1 / action_dim)).to(self.device)
        self.log_alpha = torch.tensor(np.log(args.ALPHA_INITIAL), requires_grad=True)
        self.alpha = self.log_alpha
        # TODO Remember that at the first time alpha = log_alpha
        self.alpha_optimiser = torch.optim.Adam([self.log_alpha], lr=args.lr_alpha)
        self.agent_index = agent_index

    def get_next_action(self, state, evaluation_episode):
        if evaluation_episode:
            action_probabilities = self.actor_local.forward(state)
            discrete_action = torch.argmax(action_probabilities)
        else:
            action_probs = self.actor_local.forward(state)
            dist = Categorical(action_probs)
            discrete_action = dist.sample().to(self.device)
        return discrete_action

    def train_networks(self, transition, idx):
        self.critic_optimiser.zero_grad()
        self.critic_optimiser2.zero_grad()
        self.actor_optimiser.zero_grad()
        self.alpha_optimiser.zero_grad()

        # unravel transitions to get states, actions, rewards and next states
        states_tensor = transition[0]
        actions_tensor = transition[1]
        rewards_tensor = transition[2]
        next_states_tensor = transition[3]
        done_tensor = transition[4]

        critic_loss, critic2_loss = \
            self.critic_loss(states_tensor, actions_tensor, rewards_tensor, next_states_tensor, done_tensor, idx)

        critic_loss.backward()
        clip_grad_norm_(self.critic_local.parameters(), max_norm=self.max_grad_norm)
        self.critic_optimiser.step()

        critic2_loss.backward()
        clip_grad_norm_(self.critic_target.parameters(), max_norm=self.max_grad_norm)
        self.critic_optimiser2.step()

        action_probabilities, log_action_probabilities = self.get_action_info(states_tensor, idx)
        actor_loss = self.actor_loss(states_tensor, action_probabilities, log_action_probabilities)
        actor_loss.backward()
        # clip_grad_norm_(self.actor_local.parameters(), max_norm=self.max_grad_norm)
        # TODO Remember that don't clip the actor network
        self.actor_optimiser.step()

        p, log_p = self.get_action_info(states_tensor, idx)
        alpha_loss = self.temperature_loss(p, log_p)
        alpha_loss.backward()
        self.alpha_optimiser.step()
        self.alpha = self.log_alpha.exp().detach()

        self.soft_update_target_networks(self.tau)
        return actor_loss.item(), critic_loss.item(), critic2_loss.item(), alpha_loss.item()

    def critic_loss(self, states_tensor, actions_tensor, rewards_tensor, next_states_tensor, done_tensor, idx):
        with torch.no_grad():
            action_probabilities, log_action_probabilities = self.get_action_info(next_states_tensor, idx)
            soft_state_values = (action_probabilities * (self.predict_q_values(next_states_tensor) -
                                                         self.alpha * log_action_probabilities)).sum(dim=1)

            next_q_values = rewards_tensor + ~done_tensor * self.discount_factor * soft_state_values

        soft_q_values = self.critic_local(states_tensor).gather(1, actions_tensor.unsqueeze(-1)).squeeze(-1)
        soft_q_values2 = self.critic_local2(states_tensor).gather(1, actions_tensor.unsqueeze(-1)).squeeze(-1)
        critic_square_error = 0.5 * torch.nn.MSELoss(reduction="none")(soft_q_values, next_q_values)
        critic2_square_error = 0.5 * torch.nn.MSELoss(reduction="none")(soft_q_values2, next_q_values)
        # weight_update = [min(l1.item(), l2.item()) for l1, l2 in zip(critic_square_error, critic2_square_error)]
        # print("weight", weight_update, len(weight_update))  # 256个数
        critic_loss = critic_square_error.mean()
        critic2_loss = critic2_square_error.mean()
        return critic_loss, critic2_loss

    def actor_loss(self, states_tensor, action_probabilities, log_action_probabilities):
        inside_term = self.alpha * log_action_probabilities - self.predict_q_values(states_tensor)
        policy_loss = (action_probabilities * inside_term).sum(dim=1).mean()
        return policy_loss

    def temperature_loss(self, action_probabilities, log_action_probabilities):
        # print("action_probabilities:\n", action_probabilities.shape)  # torch.Size([256, 5])
        # print("log_action_probabilities:\n", log_action_probabilities.shape)
        inside_term = - self.log_alpha * (log_action_probabilities + self.target_entropy).detach()
        alpha_loss = (action_probabilities * inside_term).mean()
        return alpha_loss

    def get_action_info(self, states_tensor, idx):
        action_probabilities = self.actor_local.forward(
            states_tensor[:, self.state_dim * idx:self.state_dim * (idx + 1)])
        z = action_probabilities == 0.0
        z = z.float() * 1e-8
        log_action_probabilities = torch.log(action_probabilities + z)
        return action_probabilities, log_action_probabilities

    def soft_update_target_networks(self, tau):
        self.soft_update(self.critic_target, self.critic_local, tau)
        self.soft_update(self.critic_target2, self.critic_local2, tau)

    @staticmethod
    def soft_update(target_model, origin_model, tau):
        for target_param, local_param in zip(target_model.parameters(), origin_model.parameters()):
            target_param.data.copy_(tau * local_param.data + (1 - tau) * target_param.data)

    def predict_q_values(self, state):
        q_values = self.critic_local(state)
        q_values2 = self.critic_local2(state)
        # print(q_values.shape, torch.min(q_values, q_values2).shape)
        return torch.min(q_values, q_values2)

