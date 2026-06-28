"""
Full Order Model - Interior Points Only
================================================

Since boundary is fixed at zero (Dirichlet BC), we only solve for interior points.

Grid: Nx × Ny interior points
Domain: x ∈ [-1+dx, 1-dx], y ∈ [-1+dy, 1-dy]
State vector: u has Nx*Ny

"""
import os
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import lil_matrix, eye, kron, diags
from scipy.sparse.linalg import splu
from pathlib import Path

class TransportFOM:
    """
    FOM with ONLY interior points (boundaries excluded).
    """

    def __init__(self, Nx_interior=99, Ny_interior=99, domain=(-1,1,-1,1),dt = 0.001,omega=1.0, sigma2=0.01,T=6,freq = 10):
        """
        Parameters:
        -----------
        Nx_interior, Ny_interior : int
            Number of INTERIOR grid points (not including boundaries)
        """
        self.Nx = Nx_interior
        self.Ny = Ny_interior
        self.omega = omega
        self.sigma2 = sigma2
        self.dt = dt
        self.T = T
        self.Nt = int(self.T/self.dt)
        self.freq = freq


        self.lx = domain[1]- domain[0]
        self.ly = domain[3] - domain[2]

        self.dx = self.lx / (Nx_interior + 1)
        self.dy = self.ly / (Ny_interior + 1)

        # Interior grid points
        self.x = np.linspace(domain[0] + self.dx, domain[1] - self.dx, Nx_interior)
        self.y = np.linspace(domain[2] + self.dy, domain[3]- self.dy, Ny_interior)

        self.X, self.Y = np.meshgrid(self.x, self.y, indexing='ij')


        self.n_dofs = Nx_interior * Ny_interior

        # Velocity field as vectors
        self.vx = (-self.omega * self.Y).reshape(self.Nx * self.Ny, order='C')
        self.vy = (self.omega * self.X).reshape(self.Nx * self.Ny, order='C')

        print("Building derivative matrices for interior points...")
        self.Dx, self.Dy = self.build_derivative_matrices()

        # Initial condition
        self.u0 = self.initial_condition()

    def build_derivative_matrices(self):
        """
        Build derivative matrices for INTERIOR points.
        These are pure central differences - no special boundary treatment needed
        because we don't include boundary points!
        """
        Nx, Ny = self.Nx, self.Ny
        dx, dy = self.dx, self.dy

        def build_D1_1d(N, h):
            """
            4th-order central difference for first derivative.
            Interior: 4th-order
            Near boundary: fallback to 2nd-order
            Dirichlet boundary = 0
            """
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
    def initial_condition(self):

        r_squared = (self.X + 0.4)**2 + (self.Y - 0.4)**2

        u0 = np.exp(-r_squared / self.sigma2)

        return u0.reshape(self.Nx * self.Ny, order='C')

    def exact_solution(self):
        """Exact solution on INTERIOR points."""
        u_exact = np.zeros((self.Nx * self.Ny, self.Nt + 1))
        u_exact[:,0] = self.u0.copy()

        for k in range(self.Nt):

            t = (k+1)*self.dt
            theta = -self.omega * t
            cos_t = np.cos(theta)
            sin_t = np.sin(theta)

            X_rot = cos_t * self.X - sin_t * self.Y
            Y_rot = sin_t * self.X + cos_t * self.Y

            r_squared = (X_rot + 0.4)**2 + (Y_rot - 0.4)**2
            u = np.exp(-r_squared / self.sigma2)
            u_exact[:,k+1] = u.reshape(self.Nx * self.Ny, order='C')
        return u_exact[:,::self.freq]




    def build_cn_matrices(self):
        """
        Build Crank-Nicolson matrices.

        Semi-discrete form:
            u_t = L u
        where
            L = -(diag(vx) @ Dx + diag(vy) @ Dy)

        Crank-Nicolson:
            (I - dt/2 L) u^{n+1} = (I + dt/2 L) u^n
        """
        N = self.n_dofs
        I = eye(N, format="csr")

        Vx = diags(self.vx, format="csr")
        Vy = diags(self.vy, format="csr")

        L = -(Vx @ self.Dx + Vy @ self.Dy)

        A = (I - 0.5 * self.dt * L).tocsc()
        B = (I + 0.5 * self.dt * L).tocsr()

        return A, B

    def solve(self):

        n_save = self.Nt // self.freq + 1
        u_save = np.zeros((self.n_dofs, n_save))

        A, B = self.build_cn_matrices()
        solver = splu(A)

        u_vec = self.u0.copy()

        save_id = 0
        u_save[:, save_id] = u_vec
        save_id += 1


        time_all=0
        for n in range(self.Nt):
            aa = time.perf_counter()
            rhs = B @ u_vec
            u_vec = solver.solve(rhs)
            bb = time.perf_counter()
            time_all+=bb-aa
            if (n + 1) % self.freq == 0:
                u_save[:, save_id] = u_vec
                save_id += 1
            if (n + 1) % max(1, self.Nt // 10) == 0:
                print(f"Progress: {100*(n+1)/self.Nt:.1f}%")

        print(f'FOM solution time with w {self.omega} is {time_all}')

        return u_save

    def vec_to_grid(self, u_vec):
        """Convert vector to 2D grid."""
        return u_vec.reshape((self.Nx, self.Ny),order='C')



    def plot_2d_snapshots(self, times, u_all, cmap='viridis', save_prefix=None, save_dir=None):
        """
        2D contour plots with distinct visible bands
        """
        Nx, Ny = len(self.x), len(self.y)
        X, Y = np.meshgrid(self.x, self.y, indexing='ij')

        u_min = u_all.min()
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
    def plot_3d_snapshots(self, times, u_all, cmap='viridis',save_prefix=None, save_dir=None):
        """
        3D surface plots of u(x,y,t) at selected times with ONE shared colorbar.

        Parameters
        ----------
        times  : list of floats
            Times to plot, e.g. [0.0, 2.0, 4.0, 6.0]
        u_all  : 2D array, shape (Nx*Ny, Nt+1)
            Flattened in C-order, same as in plot_2d_snapshots.
        """

        Nx, Ny = len(self.x), len(self.y)
        X, Y = np.meshgrid(self.x, self.y, indexing='ij')

        u_min = np.min(u_all)
        u_max = np.max(u_all)

        fig = plt.figure(figsize=(4 * len(times) + 1, 4))
        gs = fig.add_gridspec(1, len(times) + 1,
                              width_ratios=[1] * len(times) + [0.05],
                              wspace=0.15)

        axes = []
        for i in range(len(times)):
            ax = fig.add_subplot(gs[0, i], projection='3d')
            axes.append(ax)

        surf = None
        for ax, t_target in zip(axes, times):
            k = int(t_target / (self.dt*self.freq))
            u_k = u_all[:, k].reshape((Nx, Ny), order='C')
            ax.plot_surface(
                X, Y, u_k,
                rstride=1, cstride=1,
                cmap=cmap,
                vmin=u_min, vmax=u_max,
                linewidth=0, antialiased=True
            )
            ax.set_title(f"t = {t_target:.2f}")
            ax.set_xlabel("x")
            ax.set_ylabel("y")

            ax.set_zlim(u_min, u_max)

            ax.view_init(elev=30, azim=-45)

        if save_dir is not None:
            out = os.path.join(save_dir, f"{save_prefix}.png")
            plt.savefig(out, dpi=300, bbox_inches="tight")
        plt.show()

