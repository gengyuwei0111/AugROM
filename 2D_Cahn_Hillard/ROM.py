import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import diags, eye, kron
import os
from scipy.linalg import lu_factor, lu_solve
class CH_BDF_ROM:
    """
        2D Cahn hilliard equation with source: u_t - Lap(-Lap*epsilon**2*u + f(u)) = 0,
        BDF.
        Domain: x-y in [0, L]^2, Nx Ny cells, periodic boundary condition.
        """

    def __init__(self,basis, r,dt=1e-4,Nx= 128, Ny=128,domain=(0,1,0,1),T=0.05,k=2, freq = 1,epsilon=0.01 ):

        self.dt = dt
        self.Nx=Nx
        self.Ny = Ny
        self.domain = domain
        self.T = T
        self.k = k #### stabilization constant
        self.epsilon = epsilon
        self.freq = freq

        self.lx = domain[1] - domain[0]
        self.ly = domain[3] - domain[2]
        self.dx = self.lx/self.Nx
        self.dy = self.ly/self.Ny
        self.Nt =int((np.rint(self.T/self.dt)))
        self.r = r


        self.phi = np.asarray(basis)[:,:self.r]


        ### Laplace operator
        self.L = self.Operator()
        self.Lr =  self.phi.T @ self.L
        self.lap_r = self.phi.T @ self.L @ self.phi
        self.bilap_r = self.phi.T @ (self.L @ self.L) @ self.phi

        Ir = np.eye(self.r)
        ###BDF offline operator
        BDF1_ope = Ir + self.dt * self.epsilon ** 2 * self.bilap_r - self.dt * self.k * self.lap_r
        BDF2_ope = 3 * Ir + 2 * self.dt * self.epsilon ** 2 * self.bilap_r - 2 * self.dt * self.k * self.lap_r
        self.lu1, self.piv1 = lu_factor(BDF1_ope)
        self.lu2, self.piv2 = lu_factor(BDF2_ope)


    def f(self,u):
        return (u**2-1)*u

    def build_D(self,Phi_trial, Phi_test, L):
        """
        Phi_trial: (N, r_tr)  trial basis
        Phi_test:  (N, r_te)  test basis
        L:         (N, N)     Laplacian (or any linear operator)
        Returns:
          D: (r_te, r_tr, r_tr, r_tr) tensor such that
             y = Phi_test.T @ L @ (Phi_trial @ a)**3
               = np.einsum('kpqr,p,q,r->k', D, a, a, a)
        """
        M = Phi_test.T @ L

        # D[k,p,q,r] = sum_j M[k,j] * Phi_trial[j,p] * Phi_trial[j,q] * Phi_trial[j,r]
        D = np.einsum('kj,jp,jq,jr->kpqr', M, Phi_trial, Phi_trial, Phi_trial)
        return D


    def reduced_Lf(self,a, A, D):
        """
        Compute Phi^T L f(Phi a) for f(u)=u**3 - u using only r-dim ops.
        a: (r,)
        A: (r, r)
        D: (r, r, r, r)
        """
        cubic = np.einsum('kpqr,p,q,r->k', D, a, a, a)  # Phi^T L (u^3)
        linear = A @ a  # Phi^T L u
        return cubic - linear  # Phi^T L (u^3 - u)

    def u0(self,u_bar):
        np.random.seed(88)
        noise  = 2 * np.random.rand(self.Nx, self.Ny) - 1
        u0 = u_bar + 0.05 *noise
        return  u0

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

    def BDF1 (self,a_n):

        rhs = a_n - self.dt * self.k * self.lap_r @ a_n + self.dt * self.Lr @ self.f(self.phi @ a_n)
        u_next = lu_solve((self.lu1, self.piv1), rhs)
        return u_next

    def BDF2(self,a_pre,a_n):

        rhs = (4 * a_n - a_pre + 2 * self.dt * self.k * self.lap_r @ (-2 * a_n + a_pre) +
               2 * self.dt *self.Lr @ (2 * self.f(self.phi @ a_n) - self.f(self.phi @ a_pre)))

        u_next = lu_solve((self.lu2, self.piv2), rhs)
        return u_next

    def solver(self, u_bar):
        """
        Solve the ROM system and save snapshots every self.freq steps.
        """
        save_steps = list(range(0, self.Nt + 1, self.freq))

        if save_steps[-1] != self.Nt:
            save_steps.append(self.Nt)

        save_steps = set(save_steps)
        num_save = len(save_steps)

        a_save = np.zeros((self.r, num_save))

        u0 = self.u0(u_bar)
        u0_v = np.reshape(u0, (self.Nx * self.Ny), order="C")

        a_prev = self.phi.T @ u0_v

        save_idx = 0
        a_save[:, save_idx] = a_prev
        save_idx += 1

        time_all = 0

        # Step 1: BDF1
        aa = time.perf_counter()
        a_curr = self.BDF1(a_prev)
        bb = time.perf_counter()
        time_all += bb-aa

        if 1 in save_steps:
            a_save[:, save_idx] = a_curr
            save_idx += 1
        # Steps 2, ..., Nt: BDF2
        for n in range(2, self.Nt + 1):
            aa = time.perf_counter()
            a_next = self.BDF2(a_prev, a_curr)
            bb = time.perf_counter()
            time_all += bb - aa
            if n in save_steps:
                a_save[:, save_idx] = a_next
                save_idx += 1

            a_prev = a_curr
            a_curr = a_next
        print(f"ROM solve completed with r{self.r} and ubar{u_bar} in {time_all:.4f} seconds.")

        return a_save, self.phi @ a_save

    def plot_snapshots(self, u_save, times, vmin=None, vmax=None, save_dir='figures'):
        os.makedirs(save_dir, exist_ok=True)
        fig = plt.figure(figsize=(13, 3))
        gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 1, 0.1], wspace=0.09, hspace=0)

        axes = [fig.add_subplot(gs[0, i]) for i in range(4)]
        cax = fig.add_subplot(gs[0, 4])

        idx = [int(tt / (self.dt*self.freq)) for tt in times]
        idx = [min(i, u_save.shape[1] - 1) for i in idx]  # Ensure indices are valid

        if vmin == None:
            vmin = np.min(u_save)
        else:
            vmin = vmin
        if vmax == None:
            vmax = np.max(u_save)
        else:
            vmax = vmax

        for i, ax in enumerate(axes):
            im = ax.imshow(u_save[:, idx[i]].reshape((self.Nx, self.Nx), order='C'),
                           extent=(0, 1, 0, 1), vmin=vmin, vmax=vmax, cmap='viridis')
            ax.set_aspect('equal')
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel('x')

        axes[0].set_ylabel('y')

        cb = fig.colorbar(im, cax=cax, extend='neither')
        cb.set_label('u', rotation=90)
        plt.show()
#
