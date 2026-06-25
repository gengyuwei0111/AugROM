import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


class BurgersGodunov:
    """
    1D inviscid Burgers with source: w_t + (0.5 w^2)_x = 0.02 * exp(mu2 * x),
    Godunov (space) + forward Euler (time).
    Domain: x in [0, L], N cells; inflow BC w(0,t)=mu1; outflow at x=L.
    """

    def __init__(self, Nx=256, L=100.0, dt=0.07, T=35.0, mu1=4.25, mu2=0.02):
        self.Nx = Nx
        self.L = L
        self.dx = L / (Nx)
        self.dt = dt
        self.Nt = int(np.round(T / dt))
        self.T = self.Nt * dt
        self.mu1 = mu1
        self.mu2 = mu2

        # cell centers and source at centers
        self.x = (np.arange(Nx) + 0.5) * self.dx
        self.src = 0.02 * np.exp(mu2 * self.x)

        # initial condition: w(x,0)=1
        self.w = np.ones(Nx)

        self.save = np.zeros((self.Nx, self.Nt+1))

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

    def compute_fluxes(self, w):
        """Return array F of length Nx+1: interfaces 0..Nx."""

        F = np.zeros(self.Nx + 1)

        # left boundary (inflow): Godunov between mu1 and first cell
        F[0] = self.godunov_flux(self.mu1, w[0])

        # interior interfaces
        for i in range(1, self.Nx):
            F[i] = self.godunov_flux(w[i - 1], w[i])

        # right boundary (OUTFLOW): characteristics leave -> use f(w_N)
        F[self.Nx] = self.flux(w[-1])
        return F

    def step(self, w_old):
        """One Forward-Euler step with explicit Godunov flux."""

        F = self.compute_fluxes(w_old)

        w_new = (w_old
                - (self.dt / self.dx) * (F[1:] - F[:-1])
                + self.dt * self.src
        )

        return w_new

    def solve(self):
        self.save[:,0] = self.w.copy()
        w_old = self.w.copy()
        for n in range(1, self.Nt + 1):
            w_new = self.step(w_old)
            w_old = w_new.copy()
            self.save[:, n] = w_new.copy()
        return self.save


    def plot(self, results,times):
        plt.figure(figsize=(8, 5))

        for i in range(len(times)):
            t = times[i]
            nn = int(t/self.dt)
            plt.plot(self.x, results[:,nn], label=f"t = {t}")
        plt.xlabel("x")
        plt.ylabel("w(x,t)")
        plt.title("Burgers’ Equation — Godunov (space) + forward Euler (time)")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":

    save_dir = Path("datas/FOM")
    save_dir.mkdir(parents=True, exist_ok=True)


    mu1_train = np.round(np.linspace(4.25, 5.5, 9), 3)
    mu2_train = np.round(np.linspace(0.015, 0.03, 7), 4)

    for i in range(len(mu1_train)):
        mu1=mu1_train[i]
        for j in range(len(mu2_train)):
            mu2 = mu2_train[j]
            solver = BurgersGodunov(Nx=256, L=100.0, dt=0.05, T=25.0, mu1=mu1, mu2=mu2)

            results = solver.solve()
            np.savez(save_dir/f'Burgers_FOM_dt{0.05}_Nx{256}_T{25}_mu1{mu1}_mu2_{mu2}.npz', w_all=results)
            if j == 0:
                solver.plot(results, times=[6,12,18,24])

    test_params = np.array([
        (4.312, 0.0165),
        (4.587, 0.0198),
        (4.846, 0.0227),
        (5.073, 0.0254),
        (5.281, 0.0276),
        (5.447, 0.0292),
    ])


    for i, (mu1, mu2) in enumerate(test_params):
        solver = BurgersGodunov(Nx=256, L=100.0, dt=0.05, T=25.0, mu1=mu1, mu2=mu2)
        results = solver.solve()
        np.savez(save_dir/f'Burgers_FOM_dt{0.05}_Nx{256}_T{25}_mu1{mu1}_mu2_{mu2}.npz', w_all=results)
        if i == 0:
            solver.plot(results, times=[6,12,18,24])
