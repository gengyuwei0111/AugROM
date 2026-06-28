
import torch.nn as nn
import os
import time
import torch
import numpy as np
from torch.utils.data import TensorDataset, DataLoader
from FNN_model import FullyNN
from utils import save_checkpoints

# os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"


class FNNROM():
    def __init__(self, Nx= 128, Ny=128,domain=(0,1,0,1),dt=1e-4,T=0.05,ubar_train=[0.15723],ubar_test = [0.15723], freq=10,r=20,R=50,retrain=False):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.Nx = Nx
        self.Ny  = Ny
        self.dt = dt
        self.freq = freq
        self.domain = domain
        self.T= T
        self.Nt = int((np.rint(self.T / (self.dt*self.freq))))

        self.ubar_train = ubar_train
        self.ubar_test = ubar_test

        self.r = r
        self.R = R

        # grid setup
        self.lx = domain[1] - domain[0]
        self.ly = domain[3] - domain[2]
        self.dx = self.lx / self.Nx
        self.dy = self.ly / self.Ny


        self.t_range = np.linspace(0, T, self.Nt + 1)

        self.a_train1 = []
        self.a_train2 = []# store everything here

        for u_bar in ubar_train:

            a_save = np.load(f'datas/ROM/CH_ROM_ubar_{u_bar}_r_{self.R}_a_all.npz')['a_all']

            a_save_combine = self.combine(a_save[:self.r,:],self.t_range,u_bar)
            a_save2 = torch.from_numpy(a_save[self.r:,:].T).float().to(self.device).to(torch.float64)
            self.a_train1.append(a_save_combine)
            self.a_train2.append(a_save2)

            print(f"\nFinish ROM training data collected with u_bar {u_bar}")

        self.a_train1 = torch.vstack(self.a_train1)
        self.a_train2 = torch.vstack(self.a_train2)


        self.a_test1 = []
        self.a_test2 =[]
        for u_bar in ubar_test:

            a_save = np.load(f'datas/ROM/CH_ROM_ubar_{u_bar}_r_{self.R}_a_all.npz')['a_all']

            a_save_combine = self.combine(a_save[:self.r, :], self.t_range, u_bar)
            a_save2 = torch.from_numpy(a_save[self.r:, :].T).float().to(self.device).to(torch.float64)

            self.a_test1.append(a_save_combine)
            self.a_test2.append(a_save2)
            print(f"\nFinish ROM testing data collected with u_bar {u_bar}")


        self.a_test1 = torch.vstack(self.a_test1)
        self.a_test2 = torch.vstack(self.a_test2)


        self.FNN = FullyNN(d_in=self.r+2, d_out=self.R-self.r, hidden=(256,256), pdrop=0.0)

        print(self.FNN)


        self.FNN = self.FNN.to(self.device).to(torch.float64)

        Dataset = TensorDataset(self.a_train1,self.a_train2)
        self.dataloader = DataLoader(Dataset, batch_size=1000,shuffle=True,num_workers=0, pin_memory=False)
        self.retrain = retrain
        suffix = "_retrain" if self.retrain else ""
        self.model_name = f'FNN_CH_r{self.r}_R{self.R}{suffix}'

    def combine(self,a,t,ubar):
        ubar = torch.as_tensor(ubar, dtype=torch.float64, device=self.device)
        t = torch.from_numpy(t).float().to(self.device).to(torch.float64)
        a = torch.from_numpy(a).float().to(self.device).to(torch.float64)


        ubar_scalar = torch.as_tensor(ubar).reshape(1, 1)

        ubar_row = ubar_scalar.expand(self.Nt + 1,1)

        a_train = torch.cat((a.T, t.reshape(-1,1), ubar_row), dim=1)

        return a_train


    def trainer(self):


        opt = torch.optim.AdamW(self.FNN.parameters(), lr=1e-3, weight_decay=1e-6)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.8,
                                                           patience=50, min_lr=1e-6, verbose=False)
        criterion = nn.MSELoss()
        best_loss = 1e10
        tt = time.time()
        self.FNN.train()

        print('Training Start...')

        for epoch in range(10000):
            self.FNN.train()

            epoch_loss = 0.0

            opt.zero_grad(set_to_none=True)  # <-- zero once per epoch

            for X_batch, Y_batch in self.dataloader:
                X_batch = X_batch.to(self.device, non_blocking=True)
                Y_batch = Y_batch.to(self.device, non_blocking=True)

                y_pred = self.FNN(X_batch)
                loss = criterion(y_pred, Y_batch)

                loss = loss / len(self.dataloader)
                loss.backward()
                epoch_loss += loss.detach().item()
            opt.step()  # <-- once per epoch
            opt.zero_grad(set_to_none=True)  # prepare for next epoch

            # If using ReduceLROnPlateau: step with an epoch-level metric
            sched.step(epoch_loss)  # or validation loss if you have it

            if (epoch + 1) % 50 == 0:

                lr = opt.param_groups[0]['lr']

                a_pre = self.FNN(self.a_test1)
                Valid_Loss = torch.mean((a_pre - self.a_test2) ** 2)
                valid_loss = Valid_Loss.item()

                print(f"Epoch {epoch + 1:4d}  train loss={loss.item():.4e}  lr={lr:.2e}  test loss={valid_loss:.4e}")
                is_best = valid_loss < best_loss
                state = {
                    'epoch': epoch,
                    'state_dict': self.FNN.state_dict(),
                    'best_loss': best_loss
                }
                save_checkpoints(state, is_best, save_dir=f'{self.model_name}')
                if is_best:
                    best_loss = valid_loss



# if __name__ == "__main__":
#
#     dt = 1e-5
#     Nx = 128
#     freq = 10
#     T = 0.02  # want [0.01, 1.0]
#     r = 20
#     R=200
#     epsilon=0.01
#     # Nt = int(T/dt)+1
#     #
#     bar_train = np.linspace(0.1,0.4,101)
#     bar_train= np.around(bar_train,4)
#
#     # bar_train = [0.1,0.22]
#     # bar_train = [0.15723]
#
#     # bar_test = [0.15723]
#     train_set = set(bar_train.tolist())
#
#     rng = np.random.default_rng(1)  # 换 seed 就换随机结果
#
#     vals = []
#     while len(vals) < 20:
#         x = float(rng.uniform(0.1, 0.4))  # continuous random in [0.1, 0.4)
#         x4 = round(x, 5)  # 你之前用了 4 位小数，这里也统一
#         if x4 not in train_set:  # 确保不在 train set
#             vals.append(x4)
#
#     # bar_test = np.array(vals)
#     # bar_test = np.sort(np.array(vals))
#     # # bar_test =np.array([
#     # #             0.1285,0.1725,  0.2365,
#     # #             0.2905, 0.3715
#     # #         ])
#     bar_test = [0.1]
#     times = [0,0.005,0.02,0.05]
#
#     solver = CNNROM(dt=dt, ubar_train=bar_train, ubar_test = bar_test,T=T,r=r,R=R,freq= freq,model ='FNN')
#     solver.trainer()
#
#     ###method type ls:least square and columns: calculate by each column
#     # print(f'rom error with r{r} rom_err{rom_err}, rom_err_recover{rom_err_recover}')
#     # # solver.plot_snapshots(s_all, s_all_recover,times)
#     # # solver.plot_snapshots(s_all, s_all_recover,times)
#     # solver.plot_snapshots(phi@a_all,s_all,times)


# np.savez(f'data/transport_FOM_dt{dt}_dx{dx}_T{T}.npz',s_all = s_all)