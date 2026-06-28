import numpy as np
from FOM import TransportFOM
from pathlib import Path
from ROM import TransportROM
import os
import matplotlib.pyplot as plt
from pathlib import Path
rom_dir = Path("datas/ROM")
fom_dir = Path("datas/FOM")
figure_dir = Path('figures')
rom_dir.mkdir(parents=True, exist_ok=True)
fom_dir.mkdir(parents=True, exist_ok=True)
figure_dir.mkdir(parents=True, exist_ok=True)


Nx_interior=Ny_interior=254
dt=0.001
sigma2=0.01
T_final = 2 * np.pi
freq=10

w_train = np.linspace(0.5, 2, 16)
w_train = np.around(w_train, 2)

w_test = [0.734, 1.149, 1.377, 1.682, 1.925]

#####run the fom on the train set and generate the first 200 pod basis
snap_all = []
for w in w_train:
    fom = TransportFOM(
        Nx_interior=Nx_interior,
        Ny_interior= Ny_interior,
        domain = [-1,1,-1,1],
        dt=dt,
        T=T_final,
        omega=w,
        sigma2=sigma2,
        freq =freq
    )
    u_all = fom.solve()
    snap_all.append(u_all)



print('Calculating the POD basis')
snap_all = np.hstack(snap_all)
Uu, S, _ = np.linalg.svd(snap_all, full_matrices=False)
np.savez(
     f'datas/ROM/Transport_ROM_R{200}_basis.npz',
    basis=Uu[:, :200],
    singularvalue=S,
)


######run the fom on the test set to calculate the relative error
times = [1,2,4,6]
w_test = [0.734, 1.149, 1.377, 1.682, 1.925]
for w in w_test:
    fom = TransportFOM(
        Nx_interior=Nx_interior,
        Ny_interior=Ny_interior,
        domain = [-1,1,-1,1],
        dt=dt,
        T=T_final,
        omega=w,
        sigma2=sigma2,
        freq = freq
    )
    u_all = fom.solve()
    fom.plot_2d_snapshots(times, u_all)
    fom.plot_3d_snapshots(times, u_all, save_prefix='FOM_3D', save_dir='figures')

    np.savez(f'datas/FOM/Transport_FOM_w{w}_all.npz', u_all=u_all)


#######load basis and compute the rom
save_dir = Path("datas/ROM")
save_dir.mkdir(parents=True, exist_ok=True)


basis = np.load(save_dir / f'Transport_ROM_R{200}_basis.npz')['basis']

r_list_test =[10,20,40,60,80,100]
for r in r_list_test:
    for w in w_test:
        rom = TransportROM(snap=None,basis =basis,  Nx_interior=Nx_interior, Ny_interior=Ny_interior, domain=(-1, 1, -1, 1),
                                 dt=dt, omega=w, sigma2=sigma2, T=T_final, r=r, freq=freq)
        a_save, u_rom_all = rom.solve()
        fom = np.load(f'datas/FOM/Transport_FOM_w{w}_all.npz')['u_all']

        rel_error = np.linalg.norm(u_rom_all - fom, axis=0) / np.linalg.norm(fom, axis=0)
        rel_error_all = np.linalg.norm(u_rom_all - fom) / np.linalg.norm(fom)

        np.savez(save_dir/f'Transport_ROM_r{r}_w{w}_all.npz', a_all = a_save, rel_error = rel_error,rel_error_all = rel_error_all)



r_list_train =[60]
for r in r_list_train:
    for w in w_train:
        rom = TransportROM(snap=None,basis =basis,  Nx_interior=Nx_interior, Ny_interior=Ny_interior, domain=(-1, 1, -1, 1),
                                 dt=dt, omega=w, sigma2=sigma2, T=T_final, r=r, freq=freq)
        a_save, u_rom_all = rom.solve()
        np.savez(save_dir/f'Transport_ROM_r{r}_w{w}_all.npz', a_all = a_save)

def plot_rom_error():

    data_dir = "datas/ROM"

    E_min, E_mean, E_max = [], [], []

    for r in r_list_test:
        E_param = []
        for w in w_test:
            fn = f"{data_dir}/Transport_ROM_r{r}_w{w}_all.npz"
            d = np.load(fn)
            E_param.append(d["rel_error_all"])

        E_param = np.asarray(E_param)
        E_min.append(E_param.min())
        E_mean.append(E_param.mean())
        E_max.append(E_param.max())

    E_min = np.asarray(E_min)
    E_mean = np.asarray(E_mean)
    E_max = np.asarray(E_max)

    plt.figure(figsize=(5.2, 3.8))

    plt.fill_between(r_list_test, E_min, E_max, alpha=0.22)

    yerr = np.vstack([E_mean - E_min, E_max - E_mean])
    plt.errorbar(
        r_list_test,
        E_mean,
        yerr=yerr,
        fmt="o",
        markersize=6,
        capsize=4,
        linewidth=1.8,
    )

    plt.yscale("log")
    plt.xlabel(r"$r$", fontsize=18)
    plt.ylabel("RL2 error", fontsize=18)
    plt.tick_params(labelsize=15)
    plt.tight_layout()

    plt.savefig("figures/Transport_RL2_error.png", dpi=300, bbox_inches="tight")
    plt.show()


def plot_singular_values():
    data_dir = "datas/ROM"
    R = 200
    k = 200

    filepath = os.path.join(data_dir, f"Transport_ROM_R{R}_basis.npz")
    data = np.load(filepath)
    singular_values = data["singularvalue"]

    if k is not None:
        singular_values = singular_values[:k]

    plt.figure(figsize=(5.2, 3.8))

    plt.plot(
        np.arange(1, len(singular_values) + 1),
        singular_values,
        marker="o",
        markevery=10,
        linewidth=2,
    )

    plt.yscale("log")
    plt.xlabel("Mode index", fontsize=18)
    plt.ylabel("Singular value", fontsize=18)
    plt.tick_params(labelsize=15)
    plt.tight_layout()

    plt.savefig("figures/Transport_singular_values.png", dpi=300, bbox_inches="tight")
    plt.show()



os.makedirs("figures", exist_ok=True)

plot_singular_values()
plot_rom_error()



