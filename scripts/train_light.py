from datetime import datetime
import numpy as np
import torch
from argparse import ArgumentParser
from environment import Environment
from memory import ReplayBuffer
from model import SACAgent
from utils import ExperimentRun

torch.cuda.manual_seed(seed=12)
torch.set_printoptions(precision=4, sci_mode=True, linewidth=2048)
np.set_printoptions(precision=4, linewidth=2048)
parser = ArgumentParser(description="Learning-Based Queuing Delay-Aware"
                                    "Task Offloading in Collaborative Networks")
parser.add_argument("--device", type=str, default="cuda")
parser.add_argument("--output-dir", type=str, default="outputs", help="root directory for experiment artifacts")
parser.add_argument("--run-name", type=str, default=None, help="optional readable suffix for this run")

"""基础参数"""
parser.add_argument('--T', type=int, default=100, help='number of time_steps')
parser.add_argument('--M', type=int, default=6, help='number of UVs')
parser.add_argument('--N', type=int, default=5, help='number of servers')
parser.add_argument('--G', type=int, default=200, help='number of episodes')
parser.add_argument('--taw', type=float, default=.1, help='the length of each time slot, s')
"""环境参数"""
parser.add_argument('--LB_Am', type=float, default=6.0, help='LB of the amount of arrival task, Mbits/s')
parser.add_argument('--UB_Am', type=float, default=9.0, help='UB of the amount of arrival task, Mbits/s')
parser.add_argument('--noise_power', type=int, default=-114, help='N0 dBm')
parser.add_argument('--transmission_power', type=int, default=20, help='transmission power,dBm, 100mW')
parser.add_argument('--lambda_m', type=float, default=1000, help='processing density, cycles/bit')
parser.add_argument('--B', type=float, default=1, help='bandwidth, MHz')
parser.add_argument('--g', type=float, default=4e-12, help='channel gain')
parser.add_argument('--f_max', type=float, nargs='+', default=[9, 10, 11, 12, 14], help='maximum CPU frequencies, GHz')
parser.add_argument('--p_av', type=float, nargs='+', default=[0.4, 0.6, 0.5, 0.7, 0.4], help='CPU pre-allocation ratios')

"""URLLC参数"""
parser.add_argument('--d_L', type=float, default=0.3, help='the threshold of average queuing delays '
                                                           'of the UV-side data queue')
parser.add_argument('--epsilon_L', type=float, default=0.01, help='the threshold of extreme event '
                                                                  'occurrence probability on UV-side data queue')

parser.add_argument('--sigma_L', type=float, default=5,
                    help='the threshold of GPD scale para of UV-side queue, Mbits')
parser.add_argument('--ksai_L', type=float, default=0.3, help='the threshold of GPD shape para of UV-side queue')

parser.add_argument('--d_R', type=float, default=0.3, help='the threshold of average queuing delays '
                                                           'of the BS-side data queue')
parser.add_argument('--epsilon_R', type=float, default=0.01, help='the threshold of extreme event '
                                                                  'occurrence probability on BS-side data queue')

parser.add_argument('--sigma_R', type=float, default=5,
                    help='the threshold of GPD scale para of BS-side queue, Mbits')
parser.add_argument('--ksai_R', type=float, default=0.3, help='the threshold of GPD shape para of BS-side queue')
"""神经网络参数"""
parser.add_argument('--batch_size', type=int, default=256, help='the batch number of data needed when training DQN')
parser.add_argument('--lr_actor', type=float, default=1e-3, help='Learning rate for actor network')
parser.add_argument('--lr_critic', type=float, default=1e-3, help='Learning rate for critic network')
parser.add_argument('--lr_alpha', type=float, default=1e-4, help='Learning rate for temperature paras')
parser.add_argument('--max_grad_norm', type=float, default=.3, help='clipping range for network paras')
parser.add_argument('--memory_capacity', type=int, default=20000, help='the size of replay buffer')
parser.add_argument('--learningstart_step', type=int, default=10000, help='when to start learning')
parser.add_argument('--discount_factor', type=float, default=0.99, help='discount factor')
parser.add_argument('--tau', type=float, default=.01, help='SOFT_UPDATE_INTERPOLATION_FACTOR')
# TODO Remember that tau 0.001
parser.add_argument('--hidden_layer', type=int, default=64, help='The hidden layer of Neural Network')

"""lyapunov函数参数"""
parser.add_argument('--alpha', type=float, default=5, help='para of lyapunov function')

parser.add_argument('--alpha_LQ', type=float, default=.4, help='para of local data arrival queue')
parser.add_argument('--alpha_LP', type=float, default=.2, help='para of local occurrence probability queue')
parser.add_argument('--alpha_LS', type=float, default=.2, help='para of local excess value queue')
parser.add_argument('--alpha_LW', type=float, default=.2, help='para of local excess value square queue')

parser.add_argument('--alpha_RH', type=float, default=.4, help='para of remote data arrival queue')
parser.add_argument('--alpha_RP', type=float, default=.3, help='para of remote occurrence probability queue')
parser.add_argument('--alpha_RS', type=float, default=.2, help='para of remote excess value queue')
parser.add_argument('--alpha_RW', type=float, default=.1, help='para of remote excess value square queue')

parser.add_argument("--R", type=int, default=5, help='the evaluation frequency during every episode')
parser.add_argument("--ALPHA_INITIAL", type=float, default=0.98, help='the temperature para initial')

parser.add_argument('--kappa', type=float, default=1e-27, help='the coefficient of the energy')
parser.add_argument('--gamma', type=float, default=0.01, help='the threshold of the energy queue')
args = parser.parse_args()
print("============================================================================================")
experiment = ExperimentRun.create(
    output_dir=args.output_dir,
    experiment_name="masac-light",
    config=args,
    run_name=args.run_name,
)
print("run directory:", experiment.run_dir)

agent_results = []
SAC_total = []
state_dim = 4 * (args.N + 1)
env = Environment(args=args)
for i in range(args.M):
    SAC_total.append(SACAgent(agent_nb=args.M, action_dim=args.N, state_dim=state_dim,
                              args=args, agent_index=i + 1, hidden_layer=args.hidden_layer))

# Return = []
# total_loss = []
# Q_L = []
# P_L = []
# S_L = []
# W_L = []
# H_R = []
# P_R = []
# S_R = []
# W_R = []
# A_Loss = []
# C1_Loss = []
# C2_Loss = []
# Al_Loss = []
memory = ReplayBuffer(size=args.memory_capacity)
start_time = datetime.now().replace(microsecond=0)
print("Started training at (GMT) : ", start_time)
print("============================================================================================")
for run in range(args.G):
    state = env.reset().to(args.device)
    ep_r = np.zeros(shape=(args.M, 1))
    run_results = []
    # a_loss_ep = np.zeros(shape=args.M)
    # al_loss_ep = np.zeros(shape=args.M)
    # c1_loss_ep = np.zeros(shape=args.M)
    # c2_loss_ep = np.zeros(shape=args.M)
    # Q_L_ep = np.zeros(shape=(args.M, 1))
    # P_L_ep = np.zeros(shape=(args.M, 1))
    # S_L_ep = np.zeros(shape=(args.M, 1))
    # W_L_ep = np.zeros(shape=(args.M, 1))
    # H_R_ep = np.zeros(shape=(args.M, 1))
    # P_R_ep = np.zeros(shape=(args.M, 1))
    # S_R_ep = np.zeros(shape=(args.M, 1))
    # W_R_ep = np.zeros(shape=(args.M, 1))
    for episode_number in range(args.T - 1):
        evaluation_episode = episode_number % args.R == 0
        episode_reward = 0
        action = torch.LongTensor(
            [agent.get_next_action(observation, evaluation_episode) for idx, (agent, observation) in
             enumerate(zip(SAC_total, state))]).unsqueeze(-1).to(args.device)
        next_state, reward, done, info = env.step(action)
        # Q_L_ep += info[0]
        # P_L_ep += info[1]
        # S_L_ep += info[2]
        # W_L_ep += info[3]
        # H_R_ep += info[4]
        # P_R_ep += info[5]
        # S_R_ep += info[6]
        # W_R_ep += info[7]
        ep_r += reward.detach().cpu().numpy()
        # print(episode_number, reward.detach().cpu().numpy().tolist())
        memory.add(torch.flatten(state).unsqueeze(0), action,
                   reward, torch.flatten(next_state).unsqueeze(0), done)
        # if not evaluation_episode:
        if memory.buffer_step >= args.learningstart_step:
            for idx, SAC_i in enumerate(SAC_total):
                transition = memory.sample(args.batch_size, idx)
                _ = SAC_i.train_networks(transition, idx)
                    # print("loss", loss, loss[0], a_loss_ep[idx])
                    # a_loss_ep[idx] += loss[0]
                    # c1_loss_ep[idx] += loss[1]
                    # c2_loss_ep[idx] += loss[2]
                    # al_loss_ep[idx] += loss[3]
        if evaluation_episode:
            episode_reward += reward.detach().cpu().numpy()
            run_results.append(episode_reward)
        state = next_state

    if (run + 1) % 5 == 0:
        print('\r', f'Run: {run + 1}/{args.G} | Episode: {episode_number + 2}/{args.T}', end=' ')
        print("\nInfo epi:{0:.4f}".format(ep_r.sum(-1).mean() / args.T))
        # print("\nInfo epi:{0:.4f}".format(ep_r.sum(-1).mean() / args.T), Q_L_ep.sum(-1) / args.T,
        #       P_L_ep.sum(-1) / args.T, H_R_ep.sum(-1) / args.T, P_R_ep.sum(-1) / args.T)
    # ep_r.sum(-1) / args.T )
    agent_results.append(run_results)
    # if memory.buffer_step >= args.learningstart_step:
    #     A_Loss.append(a_loss_ep.sum(-1) / args.T)
    #     Al_Loss.append(al_loss_ep.sum(-1) / args.T)
    #     C1_Loss.append(c1_loss_ep.sum(-1) / args.T)
    #     C2_Loss.append(c2_loss_ep.sum(-1) / args.T)
    # Return.append(ep_r.sum(-1) / args.T)
    # Q_L.append(Q_L_ep.sum(-1) / args.T)
    # P_L.append(P_L_ep.sum(-1) / args.T)
    # S_L.append(S_L_ep.sum(-1) / args.T)
    # W_L.append(W_L_ep.sum(-1) / args.T)
    # H_R.append(H_R_ep.sum(-1) / args.T)
    # P_R.append(P_R_ep.sum(-1) / args.T)
    # S_R.append(S_R_ep.sum(-1) / args.T)
    # W_R.append(W_R_ep.sum(-1) / args.T)
    # print(Return, np.array(Return))
end_time = datetime.now().replace(microsecond=0)
print("Started training at (GMT) : ", start_time)
print("Finished training at (GMT) : ", end_time)
print("Total training time  : ", end_time - start_time)
experiment.finish(
    {
        "episodes": args.G,
        "time_slots_per_episode": args.T,
        "mean_return": float(np.mean(ep_r)) if args.G else None,
    }
)
