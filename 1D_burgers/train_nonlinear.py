import torch.nn as nn
import time
import math
import os
import torch
import numpy as np
from torch.utils.data import TensorDataset, DataLoader
from utils import save_checkpoints
from FNN_model import FullyNN, FullyNN_nonlinear
import argparse

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


class FNNROM_Nonlinear():
    def __init__(self,dt=0.05,Nx=256, domain=(0, 100), T=25, mu1_train=[5.15], mu2_train=[0.0285],
                 test_params=np.array([(4.33, 0.018)]), r=20, R=50):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dt = dt
        self.domain = domain
        self.T = T
        self.Nx = Nx
        self.mu1_train = mu1_train
        self.mu2_train = mu2_train

        self.r = r
        self.R = R

        # grid setup
        self.lx = domain[1] - domain[0]
        self.dx = (self.lx) / self.Nx
        self.Nt = math.ceil(T / dt)

        self.t_range = np.linspace(0, T, self.Nt + 1)

        self.PhiR = np.load(f'datas/ROM/Burgers_ROM_R200_basis.npz')["basis"][:, :self.R]
        self.Phir = self.PhiR[:, :self.r]

        ######load the trained closure model
        self.NN = FullyNN(d_in=self.r + 3, d_out=self.R - self.r, hidden=(256,256), pdrop=0.0)
        self.model_name = f'FNN_burgers_r{self.r}_R{self.R}'

        self.NN.eval()
        best_model = torch.load(f'checkpoints/{self.model_name}/checkpoint.pth.tar',map_location=self.device)
        self.NN.load_state_dict(best_model['state_dict'])
        self.NN = self.NN.to(self.device).to(torch.float64)


        self.a_train1 = []
        self.a_train2 = []

        for mu1 in mu1_train:
            for mu2 in mu2_train:
                a_output = []
                a_save = np.load(f'datas/ROM/Burgers_ROM_all_r{self.R}_mu1{mu1}_mu2{mu2}_Nx{self.Nx}_dt{self.dt}.npz' )['a_all']

                a_r = a_save[:self.r, :]
                a_rR = self.NN(self.combine(a_r, self.t_range, mu1, mu2)).detach().cpu().numpy().squeeze()

                a_save1 = np.hstack((a_r.T, a_rR))
                a_save1_input = self.combine(a_save1.T,self.t_range, mu1,mu2)

                for i in range(len(self.t_range)):
                    Fr = self.nonlinear(a_save1[i, :], mu1)
                    a_save2 = torch.from_numpy(Fr).float().to(self.device).to(torch.float64)
                    a_output.append(a_save2)

                self.a_train1.append(a_save1_input)
                self.a_train2.append(torch.vstack(a_output))

        self.a_train1 = torch.vstack(self.a_train1)
        self.a_train2 = torch.vstack(self.a_train2)


        self.a_test1 = []
        self.a_test2 = []
        for (mu1, mu2) in test_params:
            self.a_output = []
            a_save = np.load(f'datas/ROM/Burgers_ROM_all_r{self.R}_mu1{mu1}_mu2{mu2}_Nx{self.Nx}_dt{self.dt}.npz')['a_all']
            a_r = a_save[:self.r, :]
            a_rR = self.NN(self.combine(a_r, self.t_range, mu1, mu2)).detach().cpu().numpy().squeeze()
            a_save1 = np.hstack((a_r.T, a_rR))
            a_save1_input = self.combine(a_save1.T, self.t_range,mu1,mu2)

            for i in range(len(self.t_range)):
                Fr = self.nonlinear(a_save1[i, :], mu1)
                a_save2 = torch.from_numpy(Fr).float().to(self.device).to(torch.float64)
                self.a_output.append(a_save2)

            self.a_test1.append(a_save1_input)
            self.a_test2.append(torch.vstack(self.a_output))

        self.a_test1 = torch.vstack(self.a_test1)
        self.a_test2 = torch.vstack(self.a_test2)

        self.FNN_nonlinear = FullyNN_nonlinear(d_in=self.R + 3, d_out=self.r, hidden=(1024,512,256), pdrop=0.0)

        print(self.FNN_nonlinear)

        self.FNN_nonlinear = self.FNN_nonlinear.to(self.device).to(torch.float64)
        Dataset = TensorDataset(self.a_train1, self.a_train2)
        self.dataloader = DataLoader(Dataset, batch_size=1000, shuffle=True, num_workers=0, pin_memory=False)

        self.model_name = f'FNN_nonlinear_burgers_r{self.r}_R{self.R}_retrain'

    def combine(self, a, t, mu1, mu2):
        mu1 = torch.as_tensor(mu1, dtype=torch.float64, device=self.device)
        mu2 = torch.as_tensor(mu2, dtype=torch.float64, device=self.device)
        t = torch.from_numpy(t).float().to(self.device).to(torch.float64)
        a = torch.from_numpy(a).float().to(self.device).to(torch.float64)

        mu1_scalar = torch.as_tensor(mu1).reshape(1, 1)

        mu2_scalar = torch.as_tensor(mu2).reshape(1, 1)

        mu1_row = mu1_scalar.expand(self.Nt + 1, 1)
        # (1, Nt)
        mu2_row = mu2_scalar.expand(self.Nt + 1, 1)  # (1, Nt)

        a_train = torch.cat((a.T, t.reshape(-1, 1), mu1_row, mu2_row), dim=1)

        return a_train

    @staticmethod
    def flux(u):
        return 0.5 * u * u

    @staticmethod
    def godunov_flux(wL, wR):

        # exact Godunov flux for f(u)=0.5 u^2
        if wL > wR:  # shock
            s = 0.5 * (wL + wR)
            return 0.5 * (wL * wL if s > 0 else wR * wR)
        else:  # rarefaction
            if wL >= 0:
                return 0.5 * wL * wL
            elif wR <= 0:
                return 0.5 * wR * wR
            else:
                return 0.0  # fan spans 0

    def compute_fluxes(self, w, mu1):
        F = np.zeros(self.Nx + 1)

        F[0] = self.godunov_flux(mu1, w[0])

        for i in range(1, self.Nx):
            F[i] = self.godunov_flux(w[i - 1], w[i])

        F[self.Nx] = self.flux(w[-1])
        return F

    def nonlinear(self, a_R, mu1):
        w_new = self.PhiR @ a_R
        F = self.compute_fluxes(w_new, mu1)
        F_r = self.Phir.T @ (F[1:] - F[:-1])
        return F_r

    def trainer(self):

        opt = torch.optim.AdamW(self.FNN_nonlinear.parameters(), lr=1e-3, weight_decay=1e-6)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.8,
                                                           patience=50, min_lr=1e-6, verbose=False)
        criterion = nn.MSELoss()
        best_loss = 1e10
        tt = time.time()
        self.FNN_nonlinear.train()

        print('Training Start...')

        for epoch in range(20000):
            epoch_loss = 0
            opt.zero_grad(set_to_none=True)
            for X_train, Y_train in self.dataloader:
                X_train = X_train.to(self.device, non_blocking=True)
                Y_train = Y_train.to(self.device, non_blocking=True)

                y_pred = self.FNN_nonlinear(X_train)  # (Nt, K)
                loss = criterion(y_pred, Y_train)

                loss.backward()
                epoch_loss += loss.detach().item()
            opt.step()
            opt.zero_grad(set_to_none=True)
            sched.step(epoch_loss)

            if (epoch + 1) % 50 == 0:

                lr = opt.param_groups[0]['lr']

                a_pre = self.FNN_nonlinear(self.a_test1)
                Valid_Loss = torch.mean((a_pre - self.a_test2) ** 2)
                valid_loss = Valid_Loss.item()

                print(
                    f"Epoch {epoch + 1:4d}  loss={loss.item():.4e}  lr={lr:.2e} test loss={valid_loss:.4e}")
                is_best = valid_loss < best_loss
                state = {
                    'epoch': epoch,
                    'state_dict': self.FNN_nonlinear.state_dict(),
                    'best_loss': best_loss
                }
                save_checkpoints(state, is_best, save_dir=f'{self.model_name}')
                if is_best:
                    best_loss = valid_loss


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--r", type=int, default=10)
    parser.add_argument("--R", type=int, default=100)

    args = parser.parse_args()

    r = args.r
    R = args.R
    Nx = 256
    dt = 0.05
    T = 25

    mu1_train = np.round(np.linspace(4.25, 5.5, 9), 3)
    mu2_train = np.round(np.linspace(0.015, 0.03, 7), 4)

    test_params = np.array([
        (4.312, 0.0165),
        (4.587, 0.0198),
        (4.846, 0.0227),
        (5.073, 0.0254),
        (5.281, 0.0276),
        (5.447, 0.0292),
    ])


    solver = FNNROM_Nonlinear( dt=dt, Nx=Nx, mu1_train=mu1_train, mu2_train=mu2_train, test_params=test_params, r=r, R=R)
    solver.trainer()

