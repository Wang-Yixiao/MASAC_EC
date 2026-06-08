# @Time :2022/8/12 17:25
# @Version : V 0.1
# @Author : Wang Yixiao
# @File :Replay_Buffer.py
# @desc :
import numpy as np
import torch
import random

class ReplayBuffer(object):
    def __init__(self, size):
        self.storage = []
        self.maxsize = int(size)
        self.next_idx = 0
        self.buffer_step = 0

    def __len__(self):
        return len(self.storage)

    def clear(self):
        self.storage = []
        self.next_idx = 0
        self.buffer_step = 0

    def add(self, o, a, r, o_, d):
        data = (o, a, r, o_, d)

        if self.next_idx >= len(self.storage):
            self.storage.append(data)
        else:
            self.storage[self.next_idx] = data
        self.next_idx = (self.next_idx + 1) % self.maxsize
        self.buffer_step += 1

    # 提取每个agent在replay buffer中的值
    def encode_sample(self, idxes, agent_dix):
        observations, actions, rewards, observations_, dones = [], [], [], [], []
        # random.shuffle(self.storage)
        for i in idxes:
            data = self.storage[i]
            obs, act, rew, obs_, done = data
            # print(obs)
            # print("shape:", obs.shape)  # 4*(5+1)*6
            observations.append(obs)
            actions.append(act[agent_dix])
            dones.append(done[agent_dix])
            # print(act[:, dim * agent_dix:dim * (1+agent_dix)].shape)
            rewards.append(rew[agent_dix])
            observations_.append(obs_)
        # print(len(actions), actions[0].shape, torch.cat(actions, dim=0).shape)
        # print("torch.cat(rewards)", torch.cat(rewards).shape)
        # print(len(observations), observations[0].shape, torch.cat(observations, dim=0).shape)
        return torch.cat(observations, dim=0), torch.cat(actions), \
            torch.cat(rewards), torch.cat(observations_, 0), torch.cat(dones)

    # 随机抽样
    def make_index(self, batch_size):
        return np.random.choice(range(len(self.storage)-1), batch_size, replace=False).tolist()

    def sample(self, batch_size, agent_dix):
        if batch_size > 0:
            idxes = self.make_index(batch_size)
        else:
            idxes = range(0, len(self.storage))
        return self.encode_sample(idxes, agent_dix)
