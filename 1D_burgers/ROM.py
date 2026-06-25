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

            print("Total energy:", total_energy)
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

#
if __name__ == "__main__":
    save_dir = Path("datas/ROM")
    save_dir.mkdir(parents=True, exist_ok=True)

    mu1_train = np.round(np.linspace(4.25, 5.5, 9), 3)
    mu2_train = np.round(np.linspace(0.015, 0.03, 7), 4)
    train_params = np.array([
        (mu1, mu2)
        for mu1 in mu1_train
        for mu2 in mu2_train
    ])


    T=25
    Nx=256
    dt=0.05
    Nt =int(T/dt)
    #

    ######1.Uncomment the POD - basis block in BurgersROM.py to compute and save R = 200 basis.
    ######2.Comment it back, then run ROM prediction block.
    # r=200
    # snap_all = []
    #
    # for i, (mu1, mu2) in enumerate(train_params):
    #     snaps = np.load(f'datas/FOM/Burgers_FOM_dt{dt}_Nx{Nx}_T{T}_mu1{mu1}_mu2_{mu2}.npz')['w_all']
    #     snap_all.append(snaps)
    # snap_all = np.hstack(snap_all)
    # solver = BurgersROM(snap = snap_all,r=r,Nx=Nx, L=100.0, dt=dt, T=T)
    # np.savez(
    #     save_dir / f'Burgers_ROM_R{r}_basis.npz',
    #     basis=solver.phi,
    #     eigenvalue=solver.singular_values,
    #     cum_energy=solver.cum_energy,
    # )



    #######load the 200 POD basis and solve rom for different reduced basis
    basis = np.load(f'datas/ROM/Burgers_ROM_R200_basis.npz')['basis']
    ######save the rom solution on the test set
    test_params = np.array([
        (4.312, 0.0165),
        (4.587, 0.0198),
        (4.846, 0.0227),
        (5.073, 0.0254),
        (5.281, 0.0276),
        (5.447, 0.0292),
    ])

    #####save the rom solution on the train set
    # test_params = train_params

    r=100

    for i, (mu1, mu2) in enumerate(test_params):
        fom = np.load(f'datas/FOM/Burgers_FOM_dt{dt}_Nx{Nx}_T{T}_mu1{mu1}_mu2_{mu2}.npz')['w_all']
        solver = BurgersROM(snap=None,basis = basis, r=r, Nx=Nx, L=100.0, dt=dt, T=T)

        _, _, a_all, s_all = solver.solve(mu1, mu2)
        rel_error =np.linalg.norm(s_all - fom, axis=0) / np.linalg.norm(fom, axis=0)
        rel_error_all =np.linalg.norm(s_all - fom) / np.linalg.norm(fom)
        print(f'rel_error with mu1{mu1} mu2{mu2} is {rel_error_all}')
        # x = np.linspace(0, 25, len(rel_error))
        # plt.plot(x, rel_error)
        # plt.title("Simple Line Plot")
        # plt.xlabel("X-axis")
        # plt.ylabel("Y-axis")
        # plt.show()

        np.savez(save_dir/f'Burgers_ROM_all_r{r}_mu1{mu1}_mu2{mu2}_Nx{Nx}_dt{dt}.npz',s_all=s_all, a_all=a_all, rel_error = rel_error,rel_error_all = rel_error_all)
