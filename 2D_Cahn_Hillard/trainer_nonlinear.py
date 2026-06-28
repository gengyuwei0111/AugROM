
import torch.nn as nn
import os
import time
import torch
import numpy as np
from scipy.sparse import diags, eye, kron
from torch.utils.data import TensorDataset, DataLoader
from utils import save_checkpoints
from FNN_model import FullyNN,FullyNN_nonlinear


# os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"


class FNNROM_nonlinear():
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


        self.retrain = retrain
        suffix = "_retrain" if self.retrain else ""

        self.FNN = FullyNN(d_in=self.r+2, d_out=self.R-self.r, hidden=(256,256), pdrop=0.0)
        self.model_name = f'FNN_CH_r{self.r}_R{self.R}{suffix}'


        self.FNN.eval()
        best_model = torch.load(f'checkpoints/{self.model_name}/checkpoint.pth.tar')
        self.FNN.load_state_dict(best_model['state_dict'])
        self.FNN = self.FNN.to(self.device).to(torch.float64)



        basis = np.load(f'datas/ROM/CH_R500_basis.npz')['basis'][:, :self.R]
        self.phi =basis[:, :self.r]
        self.phiR = basis[:, :self.R]
        self.L = self.Operator()
        self.pre_phi = torch.from_numpy(self.phi.T@self.L).to(self.device)
        self.LrR = torch.from_numpy(self.phi.T@self.L@self.phiR).to(self.device)
        self.phiR = torch.from_numpy(self.phiR).to(self.device)

        self.a_train1 = []
        self.a_train2 = []# store everything here

        for u_bar in ubar_train:

            a_save = np.load(f'datas/ROM/CH_ROM_ubar_{u_bar}_r_{self.R}_a_all.npz')['a_all']

            a_save_input = self.combine(a_save[:self.r,:],self.t_range,u_bar)

            a_all = torch.cat((torch.from_numpy(a_save[:self.r,:]).to(self.device), self.FNN(a_save_input).detach().T), dim=0)

            a_input = self.combine((a_all).cpu().numpy(), self.t_range, u_bar)
            a_save_output = (self.pre_phi @ ((self.phiR @ a_all) ** 3 - (self.phiR @ a_all)))


            self.a_train1.append(a_input)
            self.a_train2.append(self.dt*a_save_output.T)

            print(f"\nFinish ROM training data collecte with u_bar {u_bar}")

        self.a_train1 = torch.vstack(self.a_train1)
        self.a_train2 = torch.vstack(self.a_train2)


        self.a_test1 = []
        self.a_test2 =[]
        for u_bar in ubar_test:
            a_save = np.load(f'datas/ROM/CH_ROM_ubar_{u_bar}_r_{self.R}_a_all.npz')['a_all']

            a_save_input = self.combine(a_save[:self.r, :], self.t_range, u_bar)

            a_all = torch.cat((torch.from_numpy(a_save[:self.r,:]).to(self.device), self.FNN(a_save_input).detach().T), dim=0)

            a_input = self.combine((a_all).cpu().numpy(),self.t_range,u_bar)

            a_save_output = (self.pre_phi @ ((self.phiR @ a_all) ** 3- (self.phiR @ a_all))).T

            self.a_test1.append(a_input)
            self.a_test2.append(self.dt*a_save_output)


            print(f"\nFinish ROM testing data collecte with u_bar {u_bar}")


        self.a_test1 = torch.vstack(self.a_test1)
        self.a_test2 = torch.vstack(self.a_test2)


        self.FNN_nonlinear = FullyNN_nonlinear(d_in=self.R+2, d_out=self.r, hidden=(1024,512,256), pdrop=0.0)

        print(self.FNN_nonlinear)

        self.FNN_nonlinear = self.FNN_nonlinear.to(self.device).to(torch.float64)

        Dataset = TensorDataset(self.a_train1,self.a_train2)
        self.dataloader = DataLoader(Dataset, batch_size=1000,shuffle=True,num_workers=0, pin_memory=False)

        self.model_name = f'FNN_nonlinear_CH_r{self.r}_R{self.R}{suffix}'

    def combine(self,a,t,ubar):
        ubar = torch.as_tensor(ubar, dtype=torch.float64, device=self.device)
        t = torch.from_numpy(t).float().to(self.device).to(torch.float64)
        a = torch.from_numpy(a).float().to(self.device).to(torch.float64)


        ubar_scalar = torch.as_tensor(ubar).reshape(1, 1)

        ubar_row = ubar_scalar.expand(self.Nt + 1,1)

        a_train = torch.cat((a.T, t.reshape(-1,1), ubar_row), dim=1)

        return a_train


    def Operator(self):
        diagonals = [[1] * (self.Nx - 1), [-2] * self.Nx, [1] * (self.Nx - 1)]
        offsets = [-1, 0, 1]  # Positions of the diagonals
        # Create the tridiagonal matrix
        A = diags(diagonals, offsets, shape=(self.Nx, self.Nx), format='lil')
        # Add the corner elements
        A[0, self.Nx - 1] = 1  # Top right corner
        A[self.Nx - 1, 0] = 1

        Lx = A / (self.dx * self.dx)
        Ly = A / (self.dy * self.dy)

        Ix = eye(self.Nx, format='csc')
        Iy = eye(self.Ny, format='csc')

        Diff_x = kron(Iy, Lx, format='csc')
        Diff_y = kron(Ly, Ix, format='csc')

        return Diff_x + Diff_y


    def trainer(self):


        opt = torch.optim.AdamW(self.FNN_nonlinear.parameters(), lr=1e-3, weight_decay=1e-6)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.8,
                                                           patience=50, min_lr=1e-6, verbose=False)
        criterion = nn.MSELoss()
        best_loss = 1e10
        tt = time.time()
        self.FNN_nonlinear.train()

        print('Training Start...')

        for epoch in range(10000):

            epoch_loss = 0.0
            num_samples = 0

            opt.zero_grad(set_to_none=True)  # <-- zero once per epoch

            for X_batch, Y_batch in self.dataloader:
                X_batch = X_batch.to(self.device, non_blocking=True)
                Y_batch = Y_batch.to(self.device, non_blocking=True)

                y_pred = self.FNN_nonlinear(X_batch)
                loss = criterion(y_pred, Y_batch)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.FNN_nonlinear.parameters(), max_norm=1.0)# accumulate grads
                epoch_loss += loss.detach().item()  # this is already divided by num_batches
                num_samples += X_batch.size(0)

            opt.step()  # <-- once per epoch
            opt.zero_grad(set_to_none=True)  # prepare for next epoch

            # If using ReduceLROnPlateau: step with an epoch-level metric
            sched.step(epoch_loss)  # or validation loss if you have it

            if (epoch + 1) % 50 == 0:

                lr = opt.param_groups[0]['lr']

                a_pre = self.FNN_nonlinear(self.a_test1)
                Valid_Loss = torch.mean((a_pre - self.a_test2) ** 2)
                valid_loss = Valid_Loss.item()

                print(f"Epoch {epoch + 1:4d}  train loss={loss.item():.4e}  lr={lr:.2e}  test loss={valid_loss:.4e}")
                is_best = valid_loss < best_loss
                state = {
                    'epoch': epoch,
                    'state_dict': self.FNN_nonlinear.state_dict(),
                    'best_loss': best_loss
                }
                save_checkpoints(state, is_best, save_dir=f'{self.model_name}')
                if is_best:
                    best_loss = valid_loss



