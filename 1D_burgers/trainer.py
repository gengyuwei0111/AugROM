
import torch.nn as nn
import time
import math
import os
import torch
import numpy as np
from torch.utils.data import TensorDataset, DataLoader
from utils import save_checkpoints
from FNN_model import FullyNN
import argparse

os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"


class FNNROM():
    def __init__(self, dx=100/256,dt=0.05, domain = (0,100),T=25,mu1_train=[5.15],mu2_train = [0.0285], test_params=np.array([(4.33, 0.018)]), r=10,R=100):
        self.device = 'cuda'
        self.dx = dx
        self.dt = dt
        self.domain = domain
        self.T= T

        self.mu1_train = mu1_train
        self.mu2_train = mu2_train

        self.r = r
        self.R = R

        # grid setup
        self.lx = domain[1]-domain[0]
        self.Nx = math.ceil(self.lx/dx)
        self.Nt = math.ceil(T/dt)

        self.t_range = np.linspace(0, T, self.Nt + 1)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.a_train1 = []
        self.a_train2 = []

        for mu1 in mu1_train:
            for mu2 in mu2_train:
                a_save = np.load(f'datas/ROM/Burgers_ROM_all_r{self.R}_mu1{mu1}_mu2{mu2}_Nx{self.Nx}_dt{self.dt}.npz')['a_all']
                a_save_combine = self.combine(a_save[:self.r,:],self.t_range,mu1,mu2)
                a_save2 = torch.from_numpy(a_save[self.r:,:].T).float().to(self.device).to(torch.float64)

                self.a_train1.append(a_save_combine)
                self.a_train2.append(a_save2)

        self.a_train1 = torch.vstack(self.a_train1)
        self.a_train2 = torch.vstack(self.a_train2)


        self.a_test1 = []
        self.a_test2 =[]
        for (mu1,mu2) in test_params:
                a_save = np.load(f'datas/ROM/Burgers_ROM_all_r{self.R}_mu1{mu1}_mu2{mu2}_Nx{self.Nx}_dt{self.dt}.npz')['a_all']
                a_save_combine = self.combine(a_save[:self.r, :], self.t_range, mu1, mu2)
                a_save2 = torch.from_numpy(a_save[self.r:, :].T).float().to(self.device).to(torch.float64)

                self.a_test1.append(a_save_combine)
                self.a_test2.append(a_save2)

        self.a_test1 = torch.vstack(self.a_test1)
        self.a_test2 = torch.vstack(self.a_test2)


        self.FNN = FullyNN(d_in=self.r+3, d_out=self.R-self.r, hidden=(256,256), pdrop=0.0)

        print(self.FNN)

        self.FNN = self.FNN.to(self.device).to(torch.float64)
        Dataset = TensorDataset(self.a_train1,self.a_train2)
        self.dataloader = DataLoader(Dataset, batch_size=1000,shuffle=True,num_workers=0, pin_memory=False)

        #####Pretrained checkpoints are provided.
        ##### Newly trained models are saved with the _retrain suffix to avoid overwriting the pretrained checkpoints included in the repository.
        self.model_name = f'FNN_burgers_r{self.r}_R{self.R}_retrain'

    def combine(self,a,t,mu1,mu2):
        mu1 = torch.as_tensor(mu1, dtype=torch.float64, device=self.device)
        mu2 =torch.as_tensor(mu2, dtype=torch.float64, device=self.device)
        t = torch.from_numpy(t).float().to(self.device).to(torch.float64)
        a = torch.from_numpy(a).float().to(self.device).to(torch.float64)

        mu1_scalar = torch.as_tensor(mu1).reshape(1, 1)

        mu2_scalar = torch.as_tensor(mu2).reshape(1, 1)

        mu1_row = mu1_scalar.expand(self.Nt + 1,1)
        mu2_row = mu2_scalar.expand(self.Nt + 1,1)

        a_train = torch.cat((a.T, t.reshape(-1,1), mu1_row, mu2_row), dim=1)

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

        for epoch in range(20000):
            epoch_loss = 0
            opt.zero_grad(set_to_none=True)
            for X_train, Y_train in self.dataloader:

                X_train = X_train.to(self.device, non_blocking=True)
                Y_train = Y_train.to(self.device, non_blocking=True)

                y_pred = self.FNN(X_train)  # (Nt, K)
                loss = criterion(y_pred, Y_train)

                loss.backward()
                epoch_loss += loss.detach().item()

            opt.step()
            opt.zero_grad(set_to_none=True)
            sched.step(epoch_loss)

            if (epoch + 1) % 50 == 0:

                lr = opt.param_groups[0]['lr']

                a_pre = self.FNN(self.a_test1)
                Valid_Loss = torch.mean((a_pre - self.a_test2) ** 2)
                valid_loss = Valid_Loss.item()

                print(f"Epoch {epoch + 1:4d}  loss={loss.item():.4e}  lr={lr:.2e}  test loss={valid_loss:.4e}")
                is_best = valid_loss < best_loss
                state = {
                    'epoch': epoch,
                    'state_dict': self.FNN.state_dict(),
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

    dx =100/256
    dt = 0.05
    T=25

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

    solver = FNNROM(dx=dx,dt=dt, mu1_train =mu1_train, mu2_train =mu2_train, test_params = test_params,r=r,R=R)
    solver.trainer()
