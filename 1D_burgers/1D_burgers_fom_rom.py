import numpy as np
from FOM import BurgersGodunov
from ROM import BurgersROM
from pathlib import Path
import matplotlib.pyplot as plt
import os

rom_dir = Path("datas/ROM")
fom_dir = Path("datas/FOM")
figure_dir = Path('figures')
rom_dir.mkdir(parents=True, exist_ok=True)
fom_dir.mkdir(parents=True, exist_ok=True)
figure_dir.mkdir(parents=True, exist_ok=True)

dt=0.05
Nx=256
T=25
Nt =int(T/dt)


#######run the fom on the train set and get the pod basis of the first 200 columns




mu1_train = np.round(np.linspace(4.25, 5.5, 9), 3)
mu2_train = np.round(np.linspace(0.015, 0.03, 7), 4)

snap_all = []
train_params = np.array([(mu1, mu2) for mu1 in mu1_train for mu2 in mu2_train])
for i, (mu1, mu2) in enumerate(train_params):
    solver = BurgersGodunov(Nx=Nx, L=100.0, dt=dt, T=T, mu1=mu1, mu2=mu2)

    results = solver.solve()
    snap_all.append(results)
    if i == 5:
        solver.plot(results, times=[6,12,18,24])

snap_all = np.hstack(snap_all)
Uu, S, _ = np.linalg.svd(snap_all, full_matrices=False)
np.savez(
    rom_dir / f'Burgers_ROM_R{200}_basis.npz',
    basis=Uu[:,:200],
    singularvalue=S,
)


######run the fom on the test set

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
    np.savez(fom_dir/f'Burgers_FOM_dt{0.05}_Nx{256}_T{25}_mu1{mu1}_mu2_{mu2}.npz', w_all=results)
    if i == 0:
        solver.plot(results, times=[6,12,18,24])



#######load the 200 POD basis and solve rom for different reduced basis
basis = np.load(f'datas/ROM/Burgers_ROM_R200_basis.npz')['basis']

######save the rom solution on the test set
r_list_test = [10,20,40,60,80,100]
for r in r_list_test:
    for i, (mu1, mu2) in enumerate(test_params):
        fom = np.load(f'datas/FOM/Burgers_FOM_dt{dt}_Nx{Nx}_T{T}_mu1{mu1}_mu2_{mu2}.npz')['w_all']
        solver = BurgersROM(snap=None,basis = basis, r=r, Nx=Nx, L=100.0, dt=dt, T=T)

        _, _, a_all, s_all = solver.solve(mu1, mu2)
        rel_error =np.linalg.norm(s_all - fom, axis=0) / np.linalg.norm(fom, axis=0)
        rel_error_all =np.linalg.norm(s_all - fom) / np.linalg.norm(fom)
        print(f'rel_error with r{r} mu1{mu1} mu2{mu2} is {rel_error_all}')

        np.savez(f'datas/ROM/Burgers_ROM_all_r{r}_mu1{mu1}_mu2{mu2}_Nx{Nx}_dt{dt}.npz',s_all=s_all, a_all=a_all, rel_error = rel_error,rel_error_all = rel_error_all)



#####save the rom solution with larger r for training
r_list_train = [80, 100]
for r in r_list_train:
    for i, (mu1, mu2) in enumerate(train_params):
        solver = BurgersROM(snap=None, basis=basis, r=r, Nx=Nx, L=100.0, dt=dt, T=T)
        _, _, a_all, s_all = solver.solve(mu1, mu2)
        np.savez( f'datas/ROM/Burgers_ROM_all_r{r}_mu1{mu1}_mu2{mu2}_Nx{Nx}_dt{dt}.npz', s_all=s_all, a_all=a_all)


def plot_rom_error():
    data_dir = "datas/ROM"

    E_min, E_mean, E_max = [], [], []

    for r in r_list_test:
        E_param = []
        for mu1, mu2 in test_params:
            fn = f"{data_dir}/Burgers_ROM_all_r{r}_mu1{mu1}_mu2{mu2}_Nx{Nx}_dt{dt}.npz"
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

    plt.savefig("figures/Burgers_RL2_error.png", dpi=300, bbox_inches="tight")
    plt.show()


def plot_singular_values():
    data_dir = "datas/ROM"
    R = 200
    k = 200

    filepath = os.path.join(data_dir, f"Burgers_ROM_R{R}_basis.npz")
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

    plt.savefig("figures/Burgers_singular_values.png", dpi=300, bbox_inches="tight")
    plt.show()


os.makedirs("figures", exist_ok=True)

plot_singular_values()
plot_rom_error()