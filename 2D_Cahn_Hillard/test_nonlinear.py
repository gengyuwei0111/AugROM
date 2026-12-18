import time
import os
import torch
import numpy as np
from FNN_model import FullyNN, FullyNN_nonlinear
from scipy.sparse import diags, eye, kron
from scipy.linalg import lu_factor, lu_solve
from utils import extract_fnn_numpy,fnn_forward_numpy
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


class FNNROM_test_nonlinear():
    def __init__(self, Nx=128, Ny=128, domain=(0, 1, 0, 1), dt=1e-4, T=0.05, ubar_test=0.15723, epsilon=0.01, r=20,
                 R=50, freq=10, retrain=False):

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.Nx = Nx
        self.Ny = Ny
        self.dt = dt
        self.domain = domain
        self.T = T
        self.epsilon = epsilon
        self.k = 2
        self.freq = freq
        self.Nt = int((np.rint(self.T / (self.dt))))

        self.ubar_test = ubar_test

        self.r = r
        self.R = R

        # grid setup
        self.lx = domain[1] - domain[0]
        self.ly = domain[3] - domain[2]
        self.dx = self.lx / self.Nx
        self.dy = self.ly / self.Ny

        self.t_range = np.linspace(0, T, self.Nt + 1)

        self.Phi = np.load(f'datas/ROM/CH_R500_basis.npz')['basis'][:, :self.R]

        self.Phir = self.Phi[:, :self.r]
        self.PhirR = self.Phi[:, self.r:]
        ### Laplace operator
        self.L = self.Operator()

        self.lap_r = self.Phir.T @ self.L @ self.Phir
        self.bilap_r = self.Phir.T @ (self.L @ self.L) @ self.Phir

        self.lap_rR = self.Phir.T @ self.L @ self.PhirR
        self.bilap_rR = self.Phir.T @ (self.L @ self.L) @ self.PhirR

        self.lap_R = self.Phir.T @ self.L @ self.Phi
        self.bilap_R = self.Phir.T @ (self.L @ self.L) @ self.Phi

        Ir = np.eye(self.r)
        ###BDF offline operator
        BDF1_ope = Ir + self.dt * self.epsilon ** 2 * self.bilap_r - self.dt * self.k * self.lap_r
        BDF2_ope = 3 * Ir + 2 * self.dt * self.epsilon ** 2 * self.bilap_r - 2 * self.dt * self.k * self.lap_r
        self.lu1, self.piv1 = lu_factor(BDF1_ope)
        self.lu2, self.piv2 = lu_factor(BDF2_ope)
        self.input = np.empty(self.r + 2)

        self.retrain = retrain
        suffix = "_retrain" if self.retrain else ""

        self.FNN = FullyNN(d_in=self.r + 2, d_out=self.R - self.r, hidden=(256, 256), pdrop=0.0)
        self.FNN = self.FNN.to(self.device).to(torch.float64)
        self.model_name = f'FNN_CH_r{self.r}_R{self.R}{suffix}'

        self.FNN_nonlinear = FullyNN_nonlinear(d_in=self.R + 2, d_out=self.r, hidden=(1024, 512, 256), pdrop=0.0)
        self.FNN_nonlinear = self.FNN_nonlinear.to(self.device).to(torch.float64)
        self.model_name_nonlinear = f'FNN_nonlinear_CH_r{self.r}_R{self.R}{suffix}'

    def combine(self, a, t, ubar1):
        ubar = torch.as_tensor(ubar1, dtype=torch.float64, device=self.device).unsqueeze(dim=0)
        t = torch.as_tensor(t, dtype=torch.float64, device=self.device).unsqueeze(dim=0)
        a = torch.from_numpy(a).float().to(self.device).to(torch.float64)

        a_train = torch.cat((a, t, ubar)).unsqueeze(dim=0)

        return a_train
    def combine_numpy(self, a, t, ubar1):

        self.input[:self.r] = a
        self.input[self.r] = t
        self.input[self.r + 1] = ubar1

        return self.input
    def u0(self, u_bar):
        np.random.seed(88)
        noise = 2 * np.random.rand(self.Nx, self.Ny) - 1
        u0 = u_bar + 0.05 * noise
        return u0

    def f(self, u):
        return (u ** 2 - 1) * u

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

    def BDF1(self, a_n, a_nR, W_closure, b_closure, acts_closure):
        a_nrR = a_nR[self.r:]

        aa = np.hstack((a_nR, 0, self.ubar_test))
        aa_nonlinear = fnn_forward_numpy(aa, W_closure, b_closure, acts_closure)
        self.nl_prev = aa_nonlinear  # reused as the previous-step term in the first BDF2 step

        rhs = (a_n
               - self.dt * self.k * self.lap_R @ a_nR
               + aa_nonlinear
               - self.dt * self.epsilon ** 2 * self.bilap_rR @ a_nrR
               + self.dt * self.k * self.lap_rR @ a_nrR)
        return lu_solve((self.lu1, self.piv1), rhs)

    def BDF2(self, a_pre, a_n, a_preR, a_nR, t, W_closure, b_closure, acts_closure):
        an_rR = (2 * a_nR - a_preR)[self.r:]

        aa_pre_nonlinear = self.nl_prev  # computed in the previous step
        aa = np.hstack((a_nR, t - self.dt, self.ubar_test))
        aa_nonlinear = fnn_forward_numpy(aa, W_closure, b_closure, acts_closure)
        self.nl_prev = aa_nonlinear

        rhs = (4 * a_n - a_pre
               - 2 * self.dt * self.k * self.lap_R @ (2 * a_nR - a_preR)
               + 2 * (2 * aa_nonlinear - aa_pre_nonlinear)
               - 2 * self.dt * self.epsilon ** 2 * self.bilap_rR @ an_rR
               + 2 * self.dt * self.k * self.lap_rR @ an_rR)
        return lu_solve((self.lu2, self.piv2), rhs)

    def tester(self):

        self.FNN.eval()
        best_model = torch.load(f'checkpoints/{self.model_name}/checkpoint.pth.tar', map_location=self.device)
        self.FNN.load_state_dict(best_model['state_dict'])
        self.FNN = self.FNN.to(self.device).to(torch.float64)

        self.FNN_nonlinear.eval()
        best_model = torch.load(f'checkpoints/{self.model_name_nonlinear}/checkpoint.pth.tar', map_location=self.device)
        self.FNN_nonlinear.load_state_dict(best_model['state_dict'])
        self.FNN_nonlinear = self.FNN_nonlinear.to(self.device).to(torch.float64)

        W_closure, b_closure, acts_closure = extract_fnn_numpy(self.FNN)
        W_nonlinear, b_nonlinear,acts_nonlinear = extract_fnn_numpy(self.FNN_nonlinear)


        with torch.inference_mode():
            a_save_all = np.zeros((self.R, self.Nt + 1))
            u_0 = self.u0(self.ubar_test)

            u0_v = np.reshape(u_0, (self.Nx * self.Ny), order='C')  ####vectorize the initial condition
            a_0 = self.Phi.T @ u0_v
            a_save_all[:, 0] = a_0
            a_0r = a_0[:self.r]
            a_0R = a_0

            ####warm_up
            # a_input = np.hstack((a_0r, self.dt, self.ubar_test))
            a_input = self.combine_numpy(a_0r, self.dt, self.ubar_test)
            _ = fnn_forward_numpy(a_input, W_closure, b_closure, acts_closure)

            time_all = 0

            aa = time.perf_counter()
            a_1r = self.BDF1(a_0r, a_0R,W_nonlinear, b_nonlinear,acts_nonlinear)
            bb = time.perf_counter()


            # a_r_input = np.hstack((a_1r, self.dt, self.ubar_test))
            a_r_input = self.combine_numpy(a_1r, self.dt, self.ubar_test)
            cc = time.perf_counter()
            a_1rR = fnn_forward_numpy(a_r_input, W_closure, b_closure, acts_closure)
            dd = time.perf_counter()
            time_all += (dd - cc) + (bb - aa)


            a_1R = np.hstack((a_1r, a_1rR))
            a_save_all[:, 1] = a_1R

            for i in range(self.Nt - 1):
                tt1 = time.perf_counter()
                a_nextr = self.BDF2(a_0r, a_1r, a_0R, a_1R, self.dt * (i + 2),W_nonlinear, b_nonlinear,acts_nonlinear)
                tt2 = time.perf_counter()

                # a_nextinput = np.hstack((a_nextr, self.dt * (i + 2), self.ubar_test))
                a_nextinput = self.combine_numpy(a_nextr, self.dt * (i + 2), self.ubar_test)


                tt3 = time.perf_counter()
                a_nextrR =fnn_forward_numpy(a_nextinput, W_closure, b_closure, acts_closure)
                tt4 = time.perf_counter()

                time_all += (tt4 - tt3) + (tt2 - tt1)



                a_nextR = np.hstack((a_nextr, a_nextrR))
                a_save_all[:, i + 2] = a_nextR

                a_0r = a_1r
                a_1r = a_nextr
                a_0R = a_1R
                a_1R = a_nextR
            u_rom_correction = self.Phi @ a_save_all[:, ::self.freq]

        fom = np.load(f'datas/FOM/CH_FOM_dt1e-05_Nx128_T0.02_freq10_u_bar{self.ubar_test}.npz')['u_all']
        rel_error_all = np.linalg.norm(u_rom_correction - fom) / np.linalg.norm(fom)

        rel_error = np.linalg.norm(u_rom_correction - fom, axis=0) / np.linalg.norm(fom, axis=0)

        print(f'AugROM with ubar{self.ubar_test} ({self.r},{self.R}) total time cost {time_all} and relative error {rel_error_all}')

        np.savez(
            f'datas/ROM/CH_nonlinear_NNROM_ubar_{self.ubar_test}_r{self.r}_R_{self.R}_a_all_mu.npz',
            a_all=a_save_all[:, ::self.freq], rel_error=rel_error, rel_error_all=rel_error_all)


