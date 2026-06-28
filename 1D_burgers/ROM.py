import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

class BurgersROM:
    """
        Galerkin POD-ROM for the 1D inviscid Burgers equation with source

            w_t + (0.5 w^2)_x = 0.02 * exp(mu2 * x).

        The spatial flux is approximated using the Godunov scheme and advanced
        in time using forward Euler.

        If snapshots are provided, the class computes a POD basis.
        If a basis is provided, the class uses the first r modes for ROM simulation.
        """

    def __init__(self, snap=None,basis=None,r=20,Nx=256, L=100.0, dt=0.05, T=25.0):
        self.Nx = Nx
        self.L = L
        self.dx = L / (Nx)
        self.dt = dt

        self.Nt = int(np.round(T / dt))


        self.T = self.Nt * dt

        # cell centers and source at centers
        self.x = (np.arange(Nx)+0.5) * self.dx
        self.r = r


        if basis is not None:
            self.phi = np.asarray(basis)[:,:self.r]

        elif snap is not None:
            # Compute POD basis from snapshots
            snap = np.asarray(snap)
            Uu, S, _ = np.linalg.svd(snap, full_matrices=False)

            energy = S ** 2
            total_energy = np.sum(energy)
            cum_energy = np.cumsum(energy) / total_energy  # cumulative energy ratio

            print("Cumulative energy capture for first few modes:")
            for r_show in [10, 20, 30, 40, 50,60,70,80,90]:
                if r_show <= len(S):
                    print(f"  r = {r_show:3d}: {cum_energy[r_show - 1]:.4f}")
            self.phi = Uu[:, :self.r]
            self.singular_values = S
            self.cum_energy = cum_energy
        else:
            raise ValueError("Either snap or basis must be provided.")
        # initial condition: w(x,0)=1
        self.w = np.ones(Nx)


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
        """Return array F of length Nx+1: interfaces 0..Nx."""

        F = np.zeros(self.Nx + 1)

        # left boundary (inflow): Godunov between mu1 and first cell
        F[0] = self.godunov_flux(mu1, w[0])

        # interior interfaces
        for i in range(1, self.Nx):
            F[i] = self.godunov_flux(w[i - 1], w[i])

        # right boundary (OUTFLOW): characteristics leave -> use f(w_N)
        F[self.Nx] = self.flux(w[-1])
        return F

    def step(self, a_old, mu1, src_phi):
        """One Forward-Euler step with explicit Godunov flux."""

        w_old = self.phi @ a_old

        F = self.compute_fluxes(w_old, mu1)

        a_new = (
                a_old
                - (self.dt / self.dx) * self.phi.T @ (F[1:] - F[:-1])
                + self.dt * src_phi
        )

        return a_new

    def solve(self,mu1,mu2):
        w = np.ones(self.Nx)
        a_save = np.zeros((self.r, self.Nt + 1))
        a0 = self.phi.T@w
        a_save[:, 0] = a0.copy()
        a_old = a0.copy()
        src = 0.02 * np.exp(mu2 * self.x)
        src_phi = self.phi.T@src
        for n in range(1, self.Nt + 1):
            a_new = self.step(a_old,mu1,src_phi)
            a_old = a_new.copy()
            a_save[:, n] = a_new.copy()
        return mu1,mu2,a_save, self.phi@a_save


    def plot(self, rom, fom, times):
        fig, ax = plt.subplots(figsize=(8, 6))

        # one color per family
        c_fom, c_rom = 'C0', 'C2'  # pick whatever you like

        for i, t in enumerate(times):
            tt = int(t / self.dt)
            ax.plot(self.x, fom[:, tt], '-', linewidth=7, color=c_fom,
                    label='FOM' if i == 0 else '_nolegend_')
            ax.plot(self.x, rom[:, tt], '-.', linewidth=2, color=c_rom,
                    label='ROM' if i == 0 else '_nolegend_')

        ax.set_xlabel("x", fontsize=15)
        ax.set_ylabel("u", fontsize=15)
        ax.set_xlim(0,100)
        ax.set_ylim(0,6)
        plt.tick_params(axis='both', width=2, labelsize=15)
        ax.grid(True)
        ax.legend(fontsize=18)
        plt.show()
