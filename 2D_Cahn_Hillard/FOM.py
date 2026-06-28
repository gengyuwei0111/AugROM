import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import diags, eye, kron
import os
from scipy.linalg import lu_factor, lu_solve
from scipy.sparse.linalg import splu

class CH_BDF:
    """
        2D Cahn hilliard equation with source: u_t - Lap(-Lap*epsilon**2*u + f(u)) = 0,
        BDF.
        Domain: x-y in [0, L]^2, Nx Ny cells, periodic boundary condition.
        """

    def __init__(self, dt=1e-4, Nx=128, Ny=128, domain=(0, 1, 0, 1), T=0.05, k=2, freq=1, epsilon=0.01):

        self.dt = dt
        self.Nx = Nx
        self.Ny = Ny
        self.domain = domain
        self.T = T
        self.k = k  #### stabilization constant
        self.epsilon = epsilon

        self.freq = freq

        self.lx = domain[1] - domain[0]
        self.ly = domain[3] - domain[2]
        self.dx = self.lx / self.Nx
        self.dy = self.ly / self.Ny
        self.Nt = int((np.rint(self.T / self.dt)))


        ### Laplace operator
        self.L = self.Operator()

        In = np.eye(self.Nx*self.Ny)
        ###BDF offline operator
        BDF1_ope = In + self.dt * self.epsilon ** 2 *self.L@self.L - self.dt * self.k * self.L
        BDF2_ope = 3 * In + 2 * self.dt * self.epsilon ** 2 * self.L@self.L - 2 * self.dt * self.k * self.L
        self.lu1, self.piv1 = lu_factor(BDF1_ope)
        self.lu2, self.piv2 = lu_factor(BDF2_ope)

    def f(self, u):
        return (u ** 2 - 1) * u

    def u0(self, u_bar):
        np.random.seed(88)
        noise = 2 * np.random.rand(self.Nx, self.Ny) - 1
        u0 = u_bar + 0.05 * noise
        return u0

    def Operator(self):
        diagonals = [[1] * (self.Nx - 1), [-2] * self.Nx, [1] * (self.Nx - 1)]
        offsets = [-1, 0, 1]  # Positions of the diagonals
        # Create the tridiagonal matrix
        A = diags(diagonals, offsets, shape=(self.Nx, self.Ny), format='lil')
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

    def BDF1(self, a_n):
        rhs = a_n - self.dt * self.k * self.L @ a_n + self.dt * self.L @ self.f(a_n)
        u_next = lu_solve((self.lu1, self.piv1), rhs)
        return u_next

    def BDF2(self, a_pre, a_n):

        rhs = (4 * a_n - a_pre + 2 * self.dt * self.k * self.L @ (-2 * a_n + a_pre) +
               2 * self.dt * self.L @ (2 * self.f(a_n) - self.f(a_pre)))
        u_next = lu_solve((self.lu2, self.piv2), rhs)
        return u_next

    def solver(self, u_bar):
        """
        Solve the 2D Cahn--Hilliard equation and save snapshots every self.freq steps.
        """
        save_steps = set(range(0, self.Nt + 1, self.freq))
        num_save = len(save_steps)

        u_save = np.zeros((self.Nx * self.Ny, num_save))

        u_prev = self.u0(u_bar).reshape(self.Nx * self.Ny, order="C")

        save_idx = 0
        u_save[:, save_idx] = u_prev
        save_idx += 1


        time_all = 0
        # Step 1: BDF1
        aa = time.perf_counter()
        u_curr = self.BDF1(u_prev)
        bb = time.perf_counter()
        time_all+= bb-aa
        if 1 in save_steps:
            u_save[:, save_idx] = u_curr
            save_idx += 1

        # Steps 2, ..., Nt: BDF2

        for n in range(2, self.Nt + 1):
            aa = time.perf_counter()
            u_next = self.BDF2(u_prev, u_curr)
            bb = time.perf_counter()
            time_all+= bb-aa
            if n in save_steps:
                u_save[:, save_idx] = u_next
                save_idx += 1

            u_prev = u_curr
            u_curr = u_next

        print(f"FOM solve completed in {time_all:.4f} seconds.")

        return u_save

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
            im = ax.imshow(u_save[:, idx[i]].reshape((self.Nx, self.Ny), order='C'),
                           extent=(0, 1, 0, 1), vmin=vmin, vmax=vmax, cmap='viridis')
            ax.set_aspect('equal')
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel('x')

        axes[0].set_ylabel('y')

        cb = fig.colorbar(im, cax=cax, extend='neither')
        cb.set_label('u', rotation=90)

        plt.show()
