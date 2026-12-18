import matplotlib.pyplot as plt
import time
import os
import torch
import numpy as np
from FNN_model import FullyNN
from scipy.sparse import diags
from ROM import TransportROM
from scipy.linalg import lu_factor, lu_solve
from utils import extract_fnn_numpy,fnn_forward_numpy
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


class FNNROM_tester():
    def __init__(self,  Nx, Ny,domain,dt,T,w_test, r,R,freq,retrain):

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.Nx = Nx
        self.Ny = Ny
        self.dt = dt
        self.domain = domain
        self.T = T

        self.freq = freq
        self.Nt = int((np.rint(self.T / self.dt)))
        self.Nt0 = int((np.rint(self.T / (self.dt * self.freq))))


        self.w_test = w_test

        self.r = r
        self.R = R


        self.t_range = np.linspace(0, T, self.Nt0 + 1)

        self.lx = domain[1] - domain[0]
        self.ly = domain[3] - domain[2]

        self.dx = self.lx / (Nx + 1)
        self.dy = self.ly / (Ny + 1)

        # Interior grid points
        self.x = np.linspace(domain[0] + self.dx, domain[1] - self.dx, Nx)
        self.y = np.linspace(domain[2] + self.dy, domain[3] - self.dy, Ny)

        self.X, self.Y = np.meshgrid(self.x, self.y, indexing='ij')



        self.Phi =np.load(f'datas/ROM/Transport_ROM_R{200}_basis.npz')['basis'][:,:self.R]

        self.Phir = self.Phi[:, :self.r]
        self.PhirR = self.Phi[:, self.r:]
        self.input = np.empty(self.r + 2)

        self.FNN = FullyNN(d_in=self.r + 2, d_out=self.R - self.r, hidden=(128,128), pdrop=0.0)

        print(self.FNN)

        self.FNN = self.FNN.to(self.device).to(torch.float64)

        self.retrain = retrain
        suffix = "_retrain" if self.retrain else ""
        self.model_name = f'FNN_transport_r{self.r}_R{self.R}{suffix}'

    def combine_numpy(self, a, t, w):

        self.input[:self.r] = a
        self.input[self.r] = t
        self.input[self.r + 1] = w

        return self.input

    def combine(self,a,t,w):
        w = torch.as_tensor(w, dtype=torch.float64, device=self.device)
        t = torch.from_numpy(t).float().to(self.device).to(torch.float64)
        a = torch.from_numpy(a).float().to(self.device).to(torch.float64)


        w_scalar = torch.as_tensor(w).reshape(1, 1)

        w_row = w_scalar.expand(self.Nt0 + 1,1)

        a_train = torch.cat((a.T, t.reshape(-1,1), w_row), dim=1)

        return a_train


    def tester(self):

        self.FNN.eval()
        best_model = torch.load(f'checkpoints/{self.model_name}/checkpoint.pth.tar', map_location=self.device)
        self.FNN.load_state_dict(best_model['state_dict'])
        self.FNN = self.FNN.to(self.device).to(torch.float64)

        W_closure, b_closure, acts_closure = extract_fnn_numpy(self.FNN)


        ROM_solver = TransportROM(basis=self.Phi, Nx_interior=self.Nx, Ny_interior=self.Ny, domain=self.domain,
                                        dt=self.dt, omega=self.w_test, sigma2=0.01, T=self.T, r=self.R, freq=self.freq)


        Dx = ROM_solver.Dx  # sparse matrix, shape (N_int, N_int)
        Dy = ROM_solver.Dy
        vx = ROM_solver.vx
        vy = ROM_solver.vy

        I = np.eye(self.r)

        Vx = diags(vx)
        Vy = diags(vy)

        L = -(Vx @Dx + Vy @ Dy)
        L_r = self.Phir.T @ L @ self.Phir
        L_R = self.Phir.T @ L @ self.Phi# (r,r) dense ndarray
        L_rR = self.Phir.T @ L @ self.PhirR

        Ar = I - 0.5 * self.dt * L_r
        Br = 0.5 * self.dt * L_R
        Cr = 0.5 * self.dt * L_rR
        LU = lu_factor(Ar)

        a_save_all = np.zeros((self.R, self.Nt + 1))

        u0_v =ROM_solver.initial_condition()

        a_0 = self.Phi.T @ u0_v
        a_save_all[:, 0] = a_0
        a_0r = a_0[:self.r]
        a_rR_pre=a_0[self.r:]
        a_rR = a_0[self.r:]
        a_R=a_0

        ######warm_up
        a_input = self.combine_numpy(a_0r,0,self.w_test)
        _ = fnn_forward_numpy(a_input, W_closure, b_closure, acts_closure)

        time_all = 0
        time_NN_all = 0
        for n in range(self.Nt):
            interpol = 2*a_rR - a_rR_pre

            t1 = time.perf_counter()
            rhs = a_0r+  Br @ a_R + Cr @ interpol
            a_r = lu_solve(LU, rhs)
            t2 = time.perf_counter()

            a_input = self.combine_numpy(a_r, self.dt * (n + 1), self.w_test)
            a_rR_pre = a_rR

            t3 = time.perf_counter()
            a_rR = fnn_forward_numpy(a_input, W_closure, b_closure, acts_closure)
            t4 = time.perf_counter()

            time_all +=t2-t1
            time_NN_all += t4 - t3
            a_R = np.hstack((a_r, a_rR))
            a_save_all[:, n + 1] = a_R

            a_0r = a_r
        print(f"Total time {time_all+time_NN_all} with nn time {time_NN_all}")

        a_NN_save = a_save_all[:,::self.freq]

        u_rom_correction = self.Phi@a_NN_save

        fom = np.load(f'datas/FOM/Transport_FOM_w{self.w_test}_all.npz')['u_all']

        rel_error = np.linalg.norm(u_rom_correction - fom, axis=0) / np.linalg.norm(fom, axis=0)
        rel_error_all = np.linalg.norm(u_rom_correction - fom) / np.linalg.norm(fom)

        #
        np.savez(f'datas/ROM/Transport_NNROM_r{self.r}_R{self.R}_w{self.w_test}_all.npz', a_all=a_NN_save, rel_error=rel_error, rel_error_all = rel_error_all)


        a_save = np.load(f'datas/ROM/Transport_ROM_r{self.R}_w{self.w_test}_all.npz')['a_all']
        a_save_combine = self.combine(a_save[:self.r, :], self.t_range, self.w_test)
        a_save2 = torch.from_numpy(a_save[self.r:, :].T).float().to(self.device).to(torch.float64)

        a_test1 = a_save_combine
        a_test2 = a_save2

        y_pred = self.FNN(a_test1)
        y_pre_np = y_pred.detach().cpu().numpy().squeeze()
        test_np = a_test2.detach().cpu().numpy().squeeze()
        diff = y_pre_np - test_np

        RL2_error = np.linalg.norm(diff.T, axis=0) / np.linalg.norm(fom, axis=0)

        np.savez(f'datas/NN_error/neural_network_error_w{self.w_test}_r{self.r}_R{self.R}',
                 RL2_error=RL2_error)


