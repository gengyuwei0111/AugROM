
import torch.nn as nn
import time
import os
import torch
import numpy as np
from torch.utils.data import TensorDataset, DataLoader
from utils import save_checkpoints
from model import FullyNN

os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"


class FNNROM():
    def __init__(self, nu_train=[0.15723],nu_test = [0.15723],dt=0.002,nu_min= 2.5e-4,  nu_max =4e-3, t0=5,t1=6,r=20,R=50,retrain = False):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dt = dt

        self.T= t1-t0
        self.Nt = int((np.rint(self.T / self.dt)))

        self.log_nu_min = np.log10(nu_min)
        self.log_nu_max = np.log10(nu_max)
        self.log_nu_range = self.log_nu_max - self.log_nu_min
        self.Um = 1.5
        self.H = 0.41
        self.radius =0.05

        self.t0 = t0
        self.t1 = t1
        self.t_range_scalar = float(t1 - t0)

        self.r = r
        self.R = R


        self.t_range = np.linspace(t0, t1, self.Nt + 1)

        self.a_train1 = []
        self.a_train2 = []# store everything here

        for nu in nu_train:

            U_mean = 2.0 * self.Um / 3.0
            self.Re = float(U_mean * 2.0 * self.radius / nu)
            a_save = np.load(f'datas/ROM/ROM_globalMeanLift_nu{nu:.3e}_t5_6_dt0.002_r{self.R}.npz')['a']
            a_save = a_save.T
            a_save_combine = self.combine(a_save[:self.r,:],self.t_range,nu)
            a_save2 = torch.from_numpy(a_save[self.r:,:].T).float().to(self.device).to(torch.float64)
            self.a_train1.append(a_save_combine)
            self.a_train2.append(a_save2)

            print(f"\nFinish ROM training data collecte with nu {nu}")

        self.a_train1 = torch.vstack(self.a_train1)
        self.a_train2 = torch.vstack(self.a_train2)


        self.a_test1 = []
        self.a_test2 =[]
        for nu in nu_test:
            U_mean = 2.0 * self.Um / 3.0
            self.Re = float(U_mean * 2.0 * self.radius / nu)
            a_save = np.load(f'datas/ROM/rom_globalMeanLift_nu{nu:.3e}_t5_6_dt0.002_r{self.R}.npz')['a']
            a_save = a_save.T
            a_save_combine = self.combine(a_save[:self.r, :], self.t_range, nu)
            a_save2 = torch.from_numpy(a_save[self.r:, :].T).float().to(self.device).to(torch.float64)

            self.a_test1.append(a_save_combine)
            self.a_test2.append(a_save2)
            print(f"\nFinish ROM testing data collecte with nu {nu}")


        self.a_test1 = torch.vstack(self.a_test1)
        self.a_test2 = torch.vstack(self.a_test2)


        self.FNN = FullyNN(d_in=self.r+2, d_out=self.R-self.r, hidden=(128,128), pdrop=0.0)

        print(self.FNN)

        self.FNN = self.FNN.to(self.device).to(torch.float64)

        Dataset = TensorDataset(self.a_train1,self.a_train2)
        self.dataloader = DataLoader(Dataset, batch_size=self.a_train1.shape[0],shuffle=True,num_workers=0, pin_memory=False)

        self.retrain = retrain
        suffix = "_retrain" if self.retrain else ""


        self.model_name = f'FNN_NS_r{self.r}_R{self.R}{suffix}'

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
                                                           patience=100, min_lr=1e-6)
        criterion = nn.MSELoss()
        best_loss = 1e10
        self.FNN.train()

        print('Training Start...')

        for epoch in range(20000):
            self.FNN.train()

            epoch_loss = 0.0
            num_samples = 0

            opt.zero_grad(set_to_none=True)  # <-- zero once per epoch

            for X_batch, Y_batch in self.dataloader:
                X_batch = X_batch.to(self.device, non_blocking=True)
                Y_batch = Y_batch.to(self.device, non_blocking=True)

                y_pred = self.FNN(X_batch)
                loss = criterion(y_pred, Y_batch)

                loss.backward()  # accumulate grads
                epoch_loss += loss.detach().item()  # this is already divided by num_batches
                num_samples += X_batch.size(0)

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


