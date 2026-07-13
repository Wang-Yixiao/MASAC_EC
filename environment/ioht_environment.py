# @Time :2022/7/21 11:19
# @Version : V 0.1
# @Author : Wang Yixiao
# @File :ioht_environment.py
# @desc : URLLC-constrain
import torch
import numpy as np
import torch.nn.functional

# import math

torch.set_printoptions(precision=4)


class Environment(object):
    def __init__(self, args):
        self.args = args
        self.device = self.args.device
        self.Q = None  # The backlog of UV-side task queue
        self.Q_P = None
        self.Q_S = None
        self.Q_W = None
        self.A = None  # The amount of arrival task
        self.H = None  # The backlog of server-side task queue
        self.H_P = None
        self.H_S = None
        self.H_W = None
        self.n_steps = None
        self.state = None
        self.R = None
        self.D = None

    @staticmethod
    def reformat(x):
        # print(x[0].unsqueeze(-1), '\n', x[1])
        x1 = torch.cat((x[0].unsqueeze(-1), x[1].unsqueeze(-1), x[2].unsqueeze(-1), x[3].unsqueeze(-1)), dim=1)
        # print(x[2].shape, x[3].shape)
        x2 = torch.cat((x[4], x[5], x[6], x[7]), dim=1)  # ,
        # print(x1.shape, x2.shape)
        x = torch.cat((x1, x2), dim=1)
        return x
        # return ((x1x2 - x1x2.mean(dim=0))/(x1x2.std(dim=0) + 1e-8)).nan_to_num()
        # return ((x1x2 - x1x2.min(dim=0).values)/(x1x2.max(dim=0).values - x1x2.min(dim=0).values + 1e-8)).nan_to_num()
        # return x1x2.sub_(x1x2.mean(dim=0)).div_(x1x2.std(dim=0) + 1e-8)

    def get_transmission_rate(self):
        # dist_v1 = torch.linspace(start=150, end=200, steps=10)
        # dist_v2 = torch.linspace(start=200, end=1400, steps=10)
        # dist_v3 = torch.linspace(start=180, end=120, steps=10)
        # Ad = 3
        # fc = 915 * 10 ** 6
        # loss_exponent = 3  # path loss exponent
        # light = 3 * 10 ** 8
        #
        # h0 = Ad * (light / 4 / math.pi / fc / dist_v1) ** loss_exponent
        # h1 = Ad * (light / 4 / math.pi / fc / dist_v2) ** loss_exponent
        # h2 = Ad * (light / 4 / math.pi / fc / dist_v3) ** loss_exponent
        # channel_gain = torch.stack((h0, h1, h2)).reshape(6, 5).to(self.device)
        channel_gain = self.args.g * torch.ones(self.args.M, self.args.N)
        noise_power = (10 ** (self.args.noise_power / 10)) * (10 ** -3)
        # noise power in watt
        transmission_power = 10 ** (self.args.transmission_power / 10) * (10 ** -3)
        R = torch.log2(1 + channel_gain * transmission_power / noise_power) * self.args.B
        # print("R:", R)
        self.R = R.to(self.device)  # .scatter_(0, torch.zerosint(self.args.M, size=(1, self.args.N)), 0) # ai,j(t)

    def compute_z(self, step):
        accumulate_q = (self.Q[step] + self.args.taw * self.A[step]).unsqueeze(0).expand(self.args.N, -1).T
        # print("z1", accumulate_q)
        # print("z2",  self.args.taw * self.R)
        # print("self.n_steps:", step)
        z = torch.min(accumulate_q, self.args.taw * self.R)

        return z

    def get_cpu_action(self, x_action):
        step = self.n_steps
        p_av = torch.tensor(self.args.p_av).to(self.device)
        action = torch.nn.functional.one_hot(x_action.squeeze().long(), num_classes=self.args.N)
        f_max = torch.tensor(self.args.f_max).to(self.device)
        Ut = (torch.nonzero(self.H[step].sum(dim=1), as_tuple=True)[0])
        # Ut = torch.linspace(start=0, end=self.args.M - 1, steps=self.args.M).type(torch.LongTensor)
        f_action = torch.zeros_like(self.H[step])
        pre_f = torch.zeros_like(self.H[step].T)
        num_av = (self.H[step] > 0).sum(dim=0)
        # print(num_av)
        delta_f = (1 - p_av) * f_max
        pre_f = pre_f.index_put_(torch.nonzero(self.H[step].T > 0, as_tuple=True),
                                 torch.repeat_interleave(input=p_av * f_max / num_av, repeats=num_av, dim=0)).T
        f_re = torch.zeros_like(self.H[step])
        # print('Ut length:', len(Ut))
        while len(Ut) > 0 and (sum(delta_f > 0) >= self.args.N).item():
            # print("delta:", delta_f)
            k = torch.min(delta_f, self.H[step] * self.args.lambda_m
                          / self.args.taw / 1000)  # 按行比大小
            # print("k:", k)
            sum1 = self.H[step] + action * self.compute_z(self.n_steps)
            K_k = sum1 * torch.min(sum1, k * 1000 * 0.1 / self.args.lambda_m) - \
                  self.args.kappa * ((10 ** 9) ** 3) * self.args.gamma * (k ** 3)
            Um_star = np.intersect1d(torch.where(K_k.cpu() == torch.max(K_k.cpu()[Ut]))[0], Ut.cpu())[0]
            gt_index = k[Um_star, :].gt(pre_f[Um_star, :])
            f_re[Um_star, :][gt_index] = k[Um_star, :][gt_index] - pre_f[Um_star, :][gt_index]
            # print("delta_f", delta_f)
            delta_f[gt_index] = delta_f[gt_index] - f_re[Um_star, :][gt_index]

            f_re[Um_star, :][~gt_index] = 0
            delta_f[~gt_index] = delta_f[~gt_index] - k[Um_star, :][~gt_index] + pre_f[Um_star, :][~gt_index]
            pre_f[Um_star, :][~gt_index] = k[Um_star, :][~gt_index]
            f_action[Um_star, :] = f_re[Um_star, :] + pre_f[Um_star, :]
            # print("f_action [%d, :]:" % Um_star, f_action[Um_star, :])
            Ut = Ut.tolist()
            Ut.remove(Um_star)
            Ut = torch.tensor(Ut)
        return f_action.to(self.device)

    def step(self, x_action):
        self.get_transmission_rate()
        f_action = self.get_cpu_action(x_action)
        x = torch.nn.functional.one_hot(x_action.squeeze(), num_classes=self.args.N).to(self.device)

        U = torch.sum(x * self.compute_z(self.n_steps), dim=-1)
        Y = torch.min(self.H[self.n_steps] + x * self.compute_z(self.n_steps),
                      (f_action * 10 ** 3 * self.args.taw) / self.args.lambda_m)
        # print("f_action:\n", f_action)
        # f_action = (self.H[self.n_steps] / torch.sum(self.H[self.n_steps], dim=0)).nan_to_num() * \
        #     torch.tensor(self.args.f_max).to(self.device)
        # f_action = ((self.H[self.n_steps] > 0) / (self.H[self.n_steps] > 0).sum(dim=0)).nan_to_num() * \
        #            torch.tensor(self.args.f_max).to(self.device)

        # print("Y1:", self.H[self.n_steps] + x * self.compute_z(self.n_steps))
        # print("Y2:", (f_action * 10 ** 9 * self.args.taw) / (self.args.lambda_m * 10 ** 6))
        # print("step:{} H:{} \n".format(self.n_steps, self.H[self.n_steps]))
        # print("step:{} x*z:{} \n".format(self.n_steps,  x * self.compute_z(self.n_steps)))
        # print("Y:{}".format(self.n_steps, Y))
        # print("U:{}".format(self.n_steps, U))
        self.n_steps += 1
        step = self.n_steps

        # Update backlog of task queue
        self.Q[step] = self.Q[step - 1] - U + self.args.taw * self.A[step - 1]
        self.Q[step] = torch.max(self.Q[step], torch.tensor(0).to(self.device))

        # Generate A
        self.A[step] = torch.from_numpy(np.random.uniform(self.args.LB_Am, self.args.UB_Am,
                                                          size=(self.args.M,))).to(self.device)
        acc_A = torch.mean(self.A[:step], dim=0)

        extreme_event_L = torch.where(self.Q[step] - acc_A * self.args.d_L > 0, 1, 0).to(self.device)

        S_L = torch.where(self.Q[step] - acc_A * self.args.d_L > 0,
                          self.Q[step] - acc_A * self.args.d_L, torch.zeros_like(acc_A).to(self.device))
        W_L = S_L.square_()
        # print("Y:{}\n".format(step - 1, Y))
        # print("step:{} acc_A:{}".format(step, acc_A))
        # print("step:{} acc_A1:{}".format(step, torch.sum(self.A[:step], dim=0)/self.n_steps))
        # print("step:{} selfQ:{}".format(step, self.Q[step]))
        # print(self.Q[step].dtype)
        # print(acc_A.dtype)
        # print("S_L", S_L)
        self.Q_P[step] = torch.max(self.Q_P[step - 1] + extreme_event_L - self.args.epsilon_L,
                                   torch.tensor(0).to(self.device))
        self.Q_S[step] = torch.max(
            self.Q_S[step - 1] + extreme_event_L * (S_L - self.args.sigma_L / (1 - self.args.ksai_L)),
            torch.tensor(0).to(self.device))
        self.Q_W[step] = torch.max(
            self.Q_W[step - 1] + extreme_event_L * (
                    W_L - 2 * self.args.sigma_L ** 2 / ((1 - self.args.ksai_L) * (1 - 2 * self.args.ksai_L))),
            torch.tensor(0).to(self.device))

        # Update U

        self.H[step] = self.H[step - 1] - Y + x * self.compute_z(step - 1)
        self.H[step] = torch.max(self.H[step], torch.tensor(0).to(self.device))

        # Update Y

        self.D += self.compute_z(step - 1) * x
        acc_z = self.D / self.n_steps

        extreme_event_R = torch.where(self.H[step] - acc_z * self.args.d_R > 0, 1, 0).to(self.device)

        S_R = torch.where(self.H[step] - acc_z * self.args.d_R > 0,
                          self.H[step] - acc_z * self.args.d_R, torch.zeros_like(acc_z).to(self.device))
        W_R = S_R.square_()

        self.H_P[step] = torch.max(self.H_P[step - 1] + extreme_event_R - self.args.epsilon_R,
                                   torch.tensor(0).to(self.device))
        self.H_S[step] = torch.max(
            self.H_S[step - 1] + extreme_event_R * (S_R - self.args.sigma_R / (1 - self.args.ksai_R)),
            torch.tensor(0).to(self.device))
        self.H_W[step] = torch.max(
            self.H_W[step - 1] + extreme_event_R * (
                    W_R - 2 * self.args.sigma_L ** 2 / ((1 - self.args.ksai_R) * (1 - 2 * self.args.ksai_R))),
            torch.tensor(0).to(self.device))
        # print("S_R\n", S_R)
        # print("step:{} selfD:{}:\n".format(step, self.D.mean(dim=-1))) 不行
        # print("step:{} selfD:{}:\n".format(step, acc_z))
        # print("step:{} acc_z:{}".format(step, acc_z))
        # print("step:{} selfH:{}".format(step, self.H[step]))
        # print("acc_q:", (self.Q[self.n_steps] + self.args.taw * self.A[self.n_steps]).unsqueeze(0).expand(self.args.N,
        #                                                                                                   -1).T)
        # print("1：",
        #       (self.args.alpha + self.args.alpha_LQ * (self.A[step - 1] * self.args.taw + self.Q[step - 1])) * self.U[
        #           step - 1])

        # print("3:", self.args.alpha_LP * extremeprint(self.Q[step] - acc_A * self.args.d_L)_event_L *
        # (self.Q_P[step - 1] - self.args.epsilon_L))
        # print("\nextreme_event_L:", extreme_event_L.cpu().numpy())
        # print("extreme_value_L:", (self.Q[step] - acc_A * self.args.d_L).cpu().numpy())
        # print("extreme_value_R:\n", (self.H[step] - acc_z * self.args.d_R).cpu().numpy())
        # print("extreme_event_R:\n", extreme_event_R.cpu().numpy())
        """
        print("2:",
              self.args.alpha_RH * torch.sum(self.H[step - 1] * x * self.compute_z(step - 1), dim=-1).cpu().numpy())

        print("4:", self.args.alpha_LS * self.Q_S[step - 1] * extreme_event_L * (
                S_L - self.args.sigma_L / (1 - self.args.ksai_L)))
        print("5:", self.args.alpha_LW * self.Q_W[step - 1] * extreme_event_L *
              (W_L - 2 * self.args.sigma_L ** 2 / ((1 - self.args.ksai_L) * (1 - 2 * self.args.ksai_L))))

        """
        info = (self.Q[step - 1].unsqueeze(dim=1).cpu().numpy(), self.Q_P[step - 1].unsqueeze(dim=1).cpu().numpy(),
                self.Q_S[step - 1].unsqueeze(dim=1).cpu().numpy(), self.Q_W[step - 1].unsqueeze(dim=1).cpu().numpy(),
                self.H[step - 1].sum(dim=1, keepdim=True).cpu().numpy(),
                self.H_P[step - 1].sum(dim=1, keepdim=True).cpu().numpy(),
                self.H_S[step - 1].sum(dim=1, keepdim=True).cpu().numpy(),
                self.H_W[step - 1].sum(dim=1, keepdim=True).cpu().numpy())
        r = ((self.args.alpha + self.args.alpha_LQ * (self.A[step - 1] * self.args.taw + self.Q[step - 1])) * U -
             self.args.alpha_RH * torch.sum(self.H[step - 1] * x * self.compute_z(step - 1), dim=-1) -
             self.args.alpha_LP * extreme_event_L * (self.Q_P[step - 1] - self.args.epsilon_L) -
             self.args.alpha_LS * self.Q_S[step - 1] * extreme_event_L * (
                     S_L - self.args.sigma_L / (1 - self.args.ksai_L)) -
             self.args.alpha_LW * self.Q_W[step - 1] * extreme_event_L *
             (W_L - 2 * self.args.sigma_L ** 2 / ((1 - self.args.ksai_L) * (1 - 2 * self.args.ksai_L))) -
             self.args.alpha_RP * torch.sum(extreme_event_R *
                                            (self.H_P[step - 1] - self.args.epsilon_R), dim=-1) -
             self.args.alpha_RS * torch.sum(self.H_S[step - 1] *
                                              extreme_event_R * (S_R - self.args.sigma_R / (1 - self.args.ksai_R)),
                                              dim=-1) -
             self.args.alpha_RW * torch.sum(self.H_W[step - 1] * extreme_event_R *
                                            (W_R - 2 * self.args.sigma_R ** 2 / (
                                                    (1 - self.args.ksai_R) * (1 - 2 * self.args.ksai_R))),
                                            dim=-1)).to(self.device)
        # print("r", r)  # .unsqueeze(dim=1).shape)
        # print("r:", torch.where(r < - 1e5, (torch.zeros(self.args.M) - 1e5).to(self.device), r), r.shape)
        # r = torch.where(r < - 1e5, (torch.zeros(self.args.M) - 1e5).to(self.device), r)
        # if step == self.args.T - 1:
        #     print('done', 1+done.squeeze().cpu().numpy())
        # (torch.clamp(r, (torch.zeros(self.args.M) - 100).to(self.device),
        #              (torch.zeros(self.args.M) + 200).to(self.device)) / 10).unsqueeze(dim=1)
        r = torch.clip(r, (torch.zeros(self.args.M) - 1e5).to(self.device),
                       (torch.zeros(self.args.M) + 1e5).to(self.device))
        self.state = (self.Q[step], self.Q_P[step], self.Q_S[step], self.Q_W[step],
                      self.H[step], self.H_P[step], self.H_S[step], self.H_W[step])
        done = torch.zeros(self.args.M).type(torch.IntTensor).unsqueeze(-1).to(self.device)
        return self.reformat(self.state), (r / 1e3).unsqueeze(dim=1), \
               done if step != self.args.T - 1 else done + 1, info

    def reset(self):
        self.Q = torch.zeros((self.args.T, self.args.M)).to(self.device)
        self.Q_P = torch.zeros((self.args.T, self.args.M)).to(self.device)
        self.Q_S = torch.zeros((self.args.T, self.args.M)).to(self.device)
        self.Q_W = torch.zeros((self.args.T, self.args.M)).to(self.device)
        self.A = torch.zeros((self.args.T, self.args.M)).to(self.device)

        self.H = torch.zeros((self.args.T, self.args.M, self.args.N)).to(self.device)
        self.H_P = torch.zeros((self.args.T, self.args.M, self.args.N)).to(self.device)
        self.H_S = torch.zeros((self.args.T, self.args.M, self.args.N)).to(self.device)
        self.H_W = torch.zeros((self.args.T, self.args.M, self.args.N)).to(self.device)
        self.n_steps = 0
        self.D = 0
        self.A[self.n_steps] = torch.from_numpy(np.random.uniform(self.args.LB_Am, self.args.UB_Am,
                                                                  size=(self.args.M,))).to(self.device)
        self.state = (self.Q[0], self.Q_P[0], self.Q_S[0], self.Q_W[0],  #
                      self.H[0], self.H_P[0], self.H_S[0], self.H_W[0])
        return self.reformat(self.state)
