import matplotlib.pyplot as plt
import math
import os
import torch
import numpy as np
from FNN_model import FullyNN, FullyNN_nonlinear

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

########test the AugROM with both closure and nonlinear model
class FNNROM_Nonlinear_tester():
    def __init__(self,  dt=0.05, Nx = 256,domain=(0, 100), T=25,  mu1_test=5.15, mu2_test=0.0285, r=10, R=100):

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dt = dt
        self.domain = domain
        self.T = T
        self.Nx = Nx
        self.mu1_test = mu1_test
        self.mu2_test = mu2_test
        self.r = r
        self.R = R
        self.rR = self.R- self.r

        # grid setup
        self.lx = domain[1] - domain[0]
        self.dx = self.lx/self.Nx
        self.Nt = math.ceil(T / dt)

        self.x = (np.arange(self.Nx) + 0.5) * self.dx
        self.t_range = torch.linspace(0, T, self.Nt + 1)


        self.FNN = FullyNN(d_in=self.r + 3, d_out=self.R - self.r, hidden=(256,256), pdrop=0.0)
        self.FNN_nonlinear = FullyNN_nonlinear(d_in=self.R + 3, d_out=self.r, hidden=(1024,512,256), pdrop=0.0)
        print(self.FNN)
        print(self.FNN_nonlinear)

        self.FNN = self.FNN.to(self.device).to(torch.float64)
        self.FNN_nonlinear = self.FNN_nonlinear.to(self.device).to(torch.float64)


        self.model_name = f'FNN_burgers_r{self.r}_R{self.R}'
        self.model_name_nonlinear = f'FNN_nonlinear_burgers_r{self.r}_R{self.R}'

    def combine(self, a, t, mu1, mu2):
        mu1 = torch.as_tensor(mu1, dtype=torch.float64, device=self.device).unsqueeze(dim=0)
        mu2 = torch.as_tensor(mu2, dtype=torch.float64, device=self.device).unsqueeze(dim=0)
        t = torch.as_tensor(t, dtype=torch.float64, device=self.device).unsqueeze(dim=0)
        a = torch.from_numpy(a).float().to(self.device).to(torch.float64)

        a_train = torch.cat((a, t,mu1, mu2)).unsqueeze(dim=0)

        return a_train

    @staticmethod
    def flux(u):
        return 0.5 * u*u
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

    def compute_fluxes(self, w,mu1):

        F = np.zeros(self.Nx + 1)

        # left boundary (inflow): Godunov between mu1 and first cell
        F[0] = self.godunov_flux(mu1, w[0])

        # interior interfaces
        for i in range(1, self.Nx):
            F[i] = self.godunov_flux(w[i - 1], w[i])

        # right boundary (OUTFLOW): characteristics leave -> use f(w_N)
        F[self.Nx] = self.flux(w[-1])
        return F

    def tester(self):

        self.FNN.eval()
        best_model = torch.load(f'checkpoints/{self.model_name}/checkpoint.pth.tar',map_location=self.device)
        self.FNN.load_state_dict(best_model['state_dict'])
        self.FNN = self.FNN.to(self.device).to(torch.float64)

        self.FNN_nonlinear.eval()
        best_model_nonlinear = torch.load(f'checkpoints/{self.model_name_nonlinear}/checkpoint.pth.tar', map_location=self.device)
        self.FNN_nonlinear.load_state_dict(best_model_nonlinear['state_dict'])
        self.FNN_nonlinear = self.FNN_nonlinear.to(self.device).to(torch.float64)

        Phi = np.load(f'datas/ROM/Burgers_ROM_R200_basis.npz')["basis"][:,:self.R]

        Phir = Phi[:, :self.r]
        u0 = np.ones(self.Nx)
        a0_R = Phi.T @ u0
        a0_r = a0_R[:self.r]
        src = 0.02 * np.exp(self.mu2_test * self.x)

        ### get the ROM simulation with r but R accuracy

        a_save = np.zeros((self.R, self.Nt + 1))
        a_save[:,0] = a0_R
        src_phir = Phir.T@src
        for i in range(self.Nt):
            t = i*self.dt

            Fr = self.FNN_nonlinear(self.combine(a0_R, t,self.mu1_test,self.mu2_test)).detach().cpu().numpy().squeeze()

            a0_r = a0_r - (self.dt / self.dx) * Fr + self.dt * src_phir

            a0_rR = self.FNN(self.combine(a0_r, t+self.dt, self.mu1_test, self.mu2_test)).detach().cpu().numpy().squeeze()
            a0_R = np.hstack((a0_r, a0_rR))
            a_save[:, i + 1] = a0_R

        s_all_correction = Phi@a_save

        fom = np.load(f'datas/FOM/Burgers_FOM_dt{self.dt}_Nx{self.Nx}_T{self.T}_mu1{self.mu1_test}_mu2_{self.mu2_test}.npz')['w_all'][:,:self.Nt+1]

        a_all_r = np.load(f'datas/ROM/Burgers_ROM_all_r{self.r}_mu1{self.mu1_test}_mu2{self.mu2_test}_Nx{self.Nx}_dt{self.dt}.npz')['a_all']
        a_all_R = np.load(f'datas/ROM/Burgers_ROM_all_r{self.R}_mu1{self.mu1_test}_mu2{self.mu2_test}_Nx{self.Nx}_dt{self.dt}.npz')['a_all']


        s_all_r = Phi[:,:self.r]@a_all_r
        s_all_R = Phi[:,:self.R]@a_all_R

        times = [6,12,18,24]
        fig, ax = plt.subplots(figsize=(10, 7))

        # one color per family
        c_fom, c_rom1, c_rom2,c_nn = 'cyan', 'red', 'pink','blue'  # pick whatever you like

        for i, t in enumerate(times):
            tt = int(t / self.dt)
            ax.plot(self.x, fom[:, tt], '-', linewidth=9, color=c_fom,
                    label='FOM' if i == 0 else '_nolegend_')
            ax.plot(self.x, s_all_r[:, tt], '-.', linewidth=2, color=c_rom1,
                    label=f'ROM({self.r})' if i == 0 else '_nolegend_')
            ax.plot(self.x, s_all_R[:, tt], '-.', linewidth=6, color=c_rom2,
                    label=f'ROM({self.R})' if i == 0 else '_nolegend_')
            ax.plot(self.x, s_all_correction[:, tt], '--', linewidth=2, color=c_nn,
                    label=f'AugROM({self.r},{self.R})' if i == 0 else '_nolegend_')


        ax.set_xlabel("x", fontsize=18)
        ax.set_ylabel("u", fontsize=18)
        ax.set_xlim(0,100)
        ax.set_ylim(0,7)
        plt.tick_params(axis='both', width=2, labelsize=16)
        ax.grid(True)
        ax.legend(fontsize=13,loc='lower left',frameon=0)

        plt.show()


if __name__ == "__main__":
    Nx = 256
    dt = 0.05
    T = 25

    test_params = np.array([
        (5.073, 0.0254)])

    r = 10
    R=100
    for i, (mu1, mu2) in enumerate(test_params):
        solver = FNNROM_Nonlinear_tester(dt=dt,Nx=Nx, mu1_test=mu1, mu2_test=mu2, r=r, R=R)
        solver.tester()