import numpy as np
from FOM import CH_BDF
from ROM import CH_BDF_ROM
import os
import matplotlib.pyplot as plt
from pathlib import Path
rom_dir = Path("datas/ROM")
fom_dir = Path("datas/FOM")
figure_dir = Path('figures')
rom_dir.mkdir(parents=True, exist_ok=True)
fom_dir.mkdir(parents=True, exist_ok=True)
figure_dir.mkdir(parents=True, exist_ok=True)



dt = 1e-5
Nx = 128
T = 0.02
freq = 10


bar_list = np.linspace(0.1, 0.4, 101)
bar_train = np.around(bar_list, 4)

train_set = set(bar_list.tolist())


sol = CH_BDF(dt=dt, Nx=Nx, Ny=Nx, T=T, freq=freq)


# Compute the POD basis from the FOM training snapshots.
# This step can be time-consuming.
snap_all = []
for i in range(len(bar_train)):
    u_bar = bar_list[i]
    u_all = sol.solver(u_bar = u_bar)
    snap_all.append(u_all)
    print(f"\nFinish FOM with u_bar: {u_bar}")
    if i % 10 == 0:
        sol.plot_snapshots(u_all,times=[0,0.005,0.02,0.05], vmin=-1,vmax=1)
        
snap = np.hstack(snap_all)

Uu, S, _ = np.linalg.svd(snap, full_matrices=False)
np.savez(
    rom_dir / f'CH_ROM_R{500}_basis.npz',
    basis=Uu[:,:500],
    eigenvalue=S,
)

basis = Uu[:,:500]
singular_value = S

# POD modes are unique only up to sign.
# Align the recomputed POD basis with the sign convention used
# by the pretrained neural-network checkpoint.
idx = np.argmax(np.abs(basis), axis=0)
new_signs = np.sign(
    basis[idx, np.arange(500)]
)
target_signs = np.load(
    'CH_R500_basis_signs.npy'
)

flip = target_signs * new_signs
basis = basis * flip[None, :]





####pick 20 random bar which is outside training set and run fom and ssave the data
rng = np.random.default_rng(1)
vals = []
while len(vals) < 20:
    x = float(rng.uniform(0.1, 0.4))
    x4 = round(x, 5)
    if x4 not in train_set:
        vals.append(x4)
bar_test = np.sort(np.array(vals))

#
for j in range(len(bar_test)):
    u_bar = bar_test[j]
    u_all = sol.solver(u_bar=u_bar)
    print(f"\nFinish FOM with u_bar: {u_bar}")
    np.savez(f'datas/FOM/CH_FOM_dt{dt}_Nx{Nx}_T{T}_freq{freq}_u_bar{u_bar}.npz',u_all = u_all)
    if j % 10 == 0:
        sol.plot_snapshots(u_all, times=[0, 0.005, 0.02, 0.05], vmin=-1, vmax=1)


r_list_test = [10,20,50,100,200,300]
#
#
for r in r_list_test:
    sol = CH_BDF_ROM(basis=basis, r=r, dt=dt, Nx=Nx, Ny=Nx, freq=freq, T=T)
    for i in range(len(bar_test)):
        u_bar = bar_test[i]
        fom = np.load(f'datas/FOM/CH_FOM_dt{dt}_Nx{Nx}_T{T}_freq{freq}_u_bar{u_bar}.npz')['u_all']
        a_save, u_rom = sol.solver(u_bar)
        rel_error =np.linalg.norm(u_rom - fom, axis=0) / np.linalg.norm(fom, axis=0)
        rel_error_all = np.linalg.norm(u_rom - fom) / np.linalg.norm(fom)
        np.savez(f'datas/ROM/CH_ROM_ubar_{u_bar}_r_{r}_a_all.npz', a_all=a_save, rel_error = rel_error,rel_error_all = rel_error_all)

r_list_train = [200]
for r in r_list_train:
    sol = CH_BDF_ROM(basis=basis, r=r, dt=dt, Nx=Nx, Ny=Nx, freq=freq, T=T)
    for i in range(len(bar_train)):
        u_bar = bar_train[i]
        a_save, u_rom = sol.solver(u_bar)
        np.savez(f'datas/ROM/CH_ROM_ubar_{u_bar}_r_{r}_a_all.npz', a_all=a_save)


def plot_rom_error():
    data_dir = "datas/ROM"

    E_min, E_mean, E_max = [], [], []

    for r in r_list_test:
        E_param = []
        for ubar in bar_test:
            fn = f"{data_dir}/CH_ROM_ubar_{ubar}_r_{r}_a_all.npz"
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

    plt.savefig("figures/CH_RL2_error.png", dpi=300, bbox_inches="tight")
    plt.show()


def plot_singular_values():
    data_dir = "datas/ROM"
    R = 500
    k = 500

    filepath = os.path.join(data_dir, f"CH_R{R}_basis.npz")
    data = np.load(filepath)
    singular_values = data["eigenvalue"]

    if k is not None:
        singular_values = singular_values[:k]

    plt.figure(figsize=(5.2, 3.8))

    plt.plot(
        np.arange(1, len(singular_values) + 1),
        singular_values,
        marker="o",
        markevery=50,
        linewidth=2,
    )

    plt.yscale("log")
    plt.xlabel("Mode index", fontsize=18)
    plt.ylabel("Singular value", fontsize=18)
    plt.tick_params(labelsize=15)
    plt.tight_layout()

    plt.savefig("figures/CH_singular_values.png", dpi=300, bbox_inches="tight")
    plt.show()


os.makedirs("figures", exist_ok=True)

plot_singular_values()
plot_rom_error()
