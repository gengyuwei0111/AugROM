import time

import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import lil_matrix, eye, kron, diags
import os
from pathlib import Path
from scipy.linalg import lu_factor, lu_solve

# import gc
# os.environ["OMP_NUM_THREADS"] = "1"
# os.environ["MKL_NUM_THREADS"] = "1"
class TransportROM:
    """
    POD-Galerkin ROM for the rotating transport equation
    using the same Crank-Nicolson time discretization as the FOM.
    """

    def __init__(self,  Nx_interior, Ny_interior, domain,dt,omega, sigma2,T,r,freq,snap=None,basis=None):

        self.Nx = Nx_interior
        self.Ny = Ny_interior

        self.omega = omega
        self.sigma2 = sigma2
        self.dt = dt
        self.T = T
        self.Nt = int(self.T / self.dt)
        self.r = r
        self.freq = freq

        self.lx = domain[1] - domain[0]
        self.ly = domain[3] - domain[2]

        self.dx = self.lx / (Nx_interior + 1)
        self.dy = self.ly / (Ny_interior + 1)

        # Interior grid points
        self.x = np.linspace(-1 + self.dx, 1 - self.dx, Nx_interior)
        self.y = np.linspace(-1 + self.dy, 1 - self.dy, Ny_interior)

        self.X, self.Y = np.meshgrid(self.x, self.y, indexing='ij')
        self.n_dofs = Nx_interior * Ny_interior

        self.vx = (-self.omega * self.Y).reshape(self.Nx * self.Ny, order='C')
        self.vy = (self.omega * self.X).reshape(self.Nx * self.Ny, order='C')

        if basis is not None:
            self.Phi = np.asarray(basis)[:,:r]

        elif snap is not None:

            snapshots = np.asarray(snap)
            if snapshots.shape[0] != self.n_dofs:
                raise ValueError(f"Snapshots must have shape ({self.n_dofs}, Ns), "
                                 f"got {snapshots.shape}")
            self.snapshots = snapshots

            U, s, _ = np.linalg.svd(snapshots, full_matrices=False)
            self.Phi = U[:, :self.r]
            self.singular_values = s
        else:
            raise ValueError("Either snap or basis must be provided.")

        self.Dx, self.Dy = self.build_derivative_matrices()

    def build_derivative_matrices(self):
        Nx, Ny = self.Nx, self.Ny
        dx, dy = self.dx, self.dy
        def build_D1_1d(N, h):

            D = lil_matrix((N, N))

            # ---- i = 0 ----
            # u' ≈ (u[1] - 0) / (2h)
            D[0, 1] = 1 / (2 * h)

            # ---- i = 1 ----
            # fallback 2nd-order
            # u' ≈ (u[2] - u[0]) / (2h)
            D[1, 0] = -1 / (2 * h)
            D[1, 2] = 1 / (2 * h)

            # ---- interior: 4th-order ----
            for i in range(2, N - 2):
                D[i, i - 2] = 1 / (12 * h)
                D[i, i - 1] = -8 / (12 * h)
                D[i, i + 1] = 8 / (12 * h)
                D[i, i + 2] = -1 / (12 * h)

            # ---- i = N-2 ----
            # fallback 2nd-order
            D[N - 2, N - 3] = -1 / (2 * h)
            D[N - 2, N - 1] = 1 / (2 * h)

            # ---- i = N-1 ----
            # u' ≈ (0 - u[N-2]) / (2h)
            D[N - 1, N - 2] = -1 / (2 * h)

            return D.tocsr()

        Dx_1d = build_D1_1d(Nx, dx)
        Dy_1d = build_D1_1d(Ny, dy)

        # Identity matrices
        Ix = eye(Nx, format='csr')
        Iy = eye(Ny, format='csr')

        Dx = kron(Dx_1d, Iy, format='csr')
        Dy = kron(Ix, Dy_1d, format='csr')

        return Dx, Dy
    def build_cn_matrices(self):

        I = np.eye(self.r)

        Vx = diags(self.vx)
        Vy = diags(self.vy)

        L = -(Vx @ self.Dx + Vy @ self.Dy)
        L_r = self.Phi.T @ L @ self.Phi  # (r,r) dense ndarray

        A = I - 0.5 * self.dt * L_r
        B = I + 0.5 * self.dt * L_r

        return A, B

    def initial_condition(self):
        """Initial condition on INTERIOR points only."""
        r_squared = (self.X + 0.4) ** 2 + (self.Y - 0.4) ** 2
        u0 = np.exp(-r_squared / self.sigma2)
        return u0.reshape(self.Nx * self.Ny, order='C')

    def solve(self):

        u = self.initial_condition()
        a = self.Phi.T @ u

        Ar, Br = self.build_cn_matrices()
        LU = lu_factor(Ar)

        n_steps = int(np.ceil(self.T / self.dt))
        n_save = n_steps // self.freq + 1

        a_save = np.zeros((self.r, n_save))
        u_rom_save = np.zeros((self.Phi.shape[0], n_save))

        save_id = 0
        a_save[:, save_id] = a
        u_rom_save[:, save_id] = self.Phi @ a
        save_id += 1

        total_time = 0
        for n in range(n_steps):

            aa = time.perf_counter()
            rhs = Br @ a
            a = lu_solve(LU, rhs)
            bb = time.perf_counter()

            if (n + 1) % self.freq == 0:
                a_save[:, save_id] = a
                u_rom_save[:, save_id] = self.Phi @ a
                save_id += 1
            total_time +=bb-aa

        print(f'total_time with r{self.r} and w {self.omega} is {total_time}')
        return a_save, u_rom_save

    def plot_snapshots(self, times, u_all, cmap='viridis', save_prefix=None, save_dir=None):
        """
        2D contour plots with distinct visible bands
        """
        Nx, Ny = len(self.x), len(self.y)
        X, Y = np.meshgrid(self.x, self.y, indexing='ij')

        u_min =u_all.min()
        u_max = u_all.max()

        fig = plt.figure(figsize=(4 * len(times) + 1, 4))
        gs = fig.add_gridspec(1, len(times) + 1, width_ratios=[1] * len(times) + [0.05],
                              wspace=0.15)

        axes = []
        for i in range(len(times)):
            ax = fig.add_subplot(gs[0, i])
            axes.append(ax)

        cax = fig.add_subplot(gs[0, -1])

        num_levels = 6
        levels = np.linspace(u_min, u_max, num_levels)

        for idx, (ax, t_target) in enumerate(zip(axes, times)):
            k = int(t_target / (self.dt * self.freq))
            u_k = u_all[:, k].reshape((Nx, Ny), order='C')

            im = ax.contourf(X, Y, u_k, levels=levels,
                             vmin=u_min, vmax=u_max,
                             cmap=cmap)

            ax.contour(X, Y, u_k, levels=levels,
                       colors='black', linewidths=0.8, alpha=0.6)

            ax.set_xlabel("x")
            if idx != 0:
                ax.set_yticks([])

            if idx == 0:
                ax.set_ylabel("y")
            ax.set_aspect("equal")

        cb = fig.colorbar(im, cax=cax)

        if save_dir is not None:
            out = os.path.join(save_dir, f"{save_prefix}.png")
            plt.savefig(out, dpi=300, bbox_inches="tight")

        plt.show()


