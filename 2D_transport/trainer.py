
import torch.nn as nn
import time
import os
import torch
import numpy as np
from torch.utils.data import TensorDataset, DataLoader
from utils import save_checkpoints
from FNN_model import FullyNN

os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

class FNNROM():
    def __init__(self, Nx, Ny,domain,dt,T,w_train,w_test,r,R,freq,retrain):

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.Nx = Nx
        self.Ny  = Ny
        self.dt = dt
        self.domain = domain
        self.T= T
        self.freq = freq
        self.Nt = int((np.rint(self.T / self.dt)))
        self.Nt0 = int((np.rint(self.T / (self.dt*self.freq))))
        self.w_train = w_train
        self.w_test = w_test

        self.r = r
        self.R = R

        self.t_range = np.linspace(0, T, self.Nt0 + 1)


        self.a_train1 = []
        self.a_train2 = []# store everything here

        for w in w_train:
            a_save = np.load(f'datas/ROM/Transport_ROM_r{R}_w{w}_all.npz')['a_all']

            a_save_combine = self.combine(a_save[:self.r,:],self.t_range,w)
            a_save2 = torch.from_numpy(a_save[self.r:,:].T).float().to(self.device).to(torch.float64)
            self.a_train1.append(a_save_combine)
            self.a_train2.append(a_save2)

            print(f"\nFinish ROM training data collecte with w {w}")

        self.a_train1 = torch.vstack(self.a_train1)
        self.a_train2 = torch.vstack(self.a_train2)


        self.a_test1 = []
        self.a_test2 =[]
        for w in w_test:
            a_save = np.load(f'datas/ROM/Transport_ROM_r{R}_w{w}_all.npz')['a_all']

            a_save_combine = self.combine(a_save[:self.r, :], self.t_range, w)
            a_save2 = torch.from_numpy(a_save[self.r:, :].T).float().to(self.device).to(torch.float64)

            self.a_test1.append(a_save_combine)
            self.a_test2.append(a_save2)
            print(f"\nFinish ROM testing data collecte with w {w}")


        self.a_test1 = torch.vstack(self.a_test1)
        self.a_test2 = torch.vstack(self.a_test2)


        self.FNN = FullyNN(d_in=self.r+2, d_out=self.R-self.r, hidden=(128,128), pdrop=0.0)

        print(self.FNN)

        self.FNN = self.FNN.to(self.device).to(torch.float64)

        Dataset = TensorDataset(self.a_train1,self.a_train2)
        self.dataloader = DataLoader(Dataset, batch_size=1000,shuffle=True,num_workers=0, pin_memory=False)


        self.retrain = retrain
        suffix = "_retrain" if self.retrain else ""
        self.model_name = f'FNN_transport_r{self.r}_R{self.R}{suffix}'

    def combine(self,a,t,w):
        w = torch.as_tensor(w, dtype=torch.float64, device=self.device)
        t = torch.from_numpy(t).float().to(self.device).to(torch.float64)
        a = torch.from_numpy(a).float().to(self.device).to(torch.float64)


        w_scalar = torch.as_tensor(w).reshape(1, 1)

        w_row = w_scalar.expand(self.Nt0 + 1,1)

        a_train = torch.cat((a.T, t.reshape(-1,1), w_row), dim=1)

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

        for epoch in range(5000):
            self.FNN.train()

            epoch_loss = 0.0

            opt.zero_grad(set_to_none=True)  # <-- zero once per epoch

            for X_batch, Y_batch in self.dataloader:
                X_batch = X_batch.to(self.device, non_blocking=True)
                Y_batch = Y_batch.to(self.device, non_blocking=True)

                y_pred = self.FNN(X_batch)
                loss = criterion(y_pred, Y_batch)

                loss.backward()  # accumulate grads
                epoch_loss += loss.detach().item()  # this is already divided by num_batches

            opt.step()  # <-- once per epoch
            opt.zero_grad(set_to_none=True)  # prepare for next epoch
            sched.step(epoch_loss)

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


