from FOM import CylinderFOM_BDF2_SV
import numpy as np
import os
from ROM import CylinderROM_GlobalMeanLifting_BDF2,build_mesh_VQX,assemble_mass
from basis import build_global_mean_basis
import matplotlib.pyplot as plt
from pathlib import Path
rom_dir = Path("datas/ROM")
fom_dir = Path("datas/FOM")
figure_dir = Path('figures')
rom_dir.mkdir(parents=True, exist_ok=True)
fom_dir.mkdir(parents=True, exist_ok=True)
figure_dir.mkdir(parents=True, exist_ok=True)




T=6
dt = 0.002
t0=5
t1=6

#########finite element parameter
Um=1.5
H=0.41
radius=0.05
Lx=2.0
sv_order=2
curve_order=1
bary_nref=1

nu_min, nu_max = 2.5e-4, 4e-3
K = 13
nus_raw = np.geomspace(nu_min, nu_max, K)
nus_train = np.array([float(f"{nu:.4g}") for nu in nus_raw])

nus_test = np.array([2.632e-04, 9.091e-04, 2.857e-03])

# Run fom on the train set and compute the POD basis from the FOM training snapshots.
# This step can be time-consuming. To skip it, load the precomputed
# POD basis provided in datas/ROM/basis_window_5_6_GLOBALMEAN_LIFT.npz.

snapshot_all = []

for nu in nus_train:
    solver = CylinderFOM_BDF2_SV(
        Um=Um, H=H, radius=radius, Lx=Lx,
        nu=nu,
        tend=T,
        tau=dt,
        sv_order=sv_order,
        curve_order = curve_order,
        use_barycentric_refine=True,
        bary_nref=bary_nref,
        t_save_start=0,
        t_save_end=T,
    )

    solver.run(draw_gui=False)
    solver.save_npz()
    snapshot_all.append(
        { "times": solver.times,
            "vel": solver.vel_snapshots,
        }
    )

# build mass matrix
mesh, V, Q, X = build_mesh_VQX(
    Um=Um,
    H=H,
    radius=radius,
    Lx=Lx,
    sv_order=sv_order,
    curve_order=curve_order,
    bary_nref=bary_nref,
)

M = assemble_mass(V)

# build basis
basis_file = f"datas/ROM/basis_window_{t0}_{t1}_GLOBALMEAN_LIFT.npz"

_, _ = build_global_mean_basis(
    snapshot_all=snapshot_all,
    M=M,
    R=200,
    t0=t0,
    t1=t1,
    save_path=basis_file,
    Um=Um,
    H=H,
    radius=radius,
    Lx=Lx,
    sv_order=sv_order,
    curve_order=curve_order,
    bary_nref=bary_nref,
)


    # #
for nu in nus_test:
    solver = CylinderFOM_BDF2_SV(
        Um=Um, H=H, radius=radius, Lx=Lx,
        nu=nu,
        tend=T,
        tau=dt,
        sv_order=sv_order,
        curve_order=curve_order,
        use_barycentric_refine=True,
        bary_nref=bary_nref,
        t_save_start=0,
        t_save_end=T,
    )
    solver.run(draw_gui=False)
    solver.save_npz()



r_list_test = [10,20,60,80,100]
#
for r in r_list_test:
    for i in range(len(nus_test)):
        nu = nus_test[i]
        #####use the solution of fom at t=t0 as the initial of the rom
        fom_file = os.path.join(
            "datas", "FOM",
            f"FOM_cylinder_BDF2_SV_nu{nu}_dt{dt}_T{T}.npz"
        )
        rom = CylinderROM_GlobalMeanLifting_BDF2(
            basis_npz=basis_file,
            nu=nu,
            r=r,
            t0=t0, t1=t1, tau=dt,
            out_dir="datas/ROM",
            verbose_div_checks=True
        )
        rom.run_from_fom(fom_file, save=True)

r_list_train = [60]

for r in r_list_train:
    for i in range(len(nus_train)):
        nu = nus_train[i]
        fom_file = os.path.join(
            "datas", "FOM",
            f"FOM_cylinder_BDF2_SV_nu{nu}_dt{dt}_T{T}.npz"
        )

        rom = CylinderROM_GlobalMeanLifting_BDF2(
            basis_npz=basis_file,
            nu=nu,
            r=r,
            t0=t0, t1=t1, tau=dt,
            out_dir="datas/ROM",
            verbose_div_checks=True
        )
        rom.run_from_fom(fom_file, save=True)


# ==========================================================
# Parameters
# ==========================================================

Re_labels = [
    int(round((2.0 * Um / 3.0) * 2.0 * radius / nu))
    for nu in nus_test
]
markers = ["o", "s", "^"]

# ==========================================================
# Singular values
# ==========================================================

def plot_singular_values(k=100):

    data = np.load(basis_file)
    singular_values = data["singvals"][:k]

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
    plt.savefig(
        "figures/NS_singular_values.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.show()


# ==========================================================
# ROM error
# ==========================================================

def plot_rom_error():

    plt.figure(figsize=(5.2, 3.8))

    for i, nu in enumerate(nus_test):

        errors = []

        for r in r_list_test:

            fn = (
                f"datas/ROM/ROM_globalMeanLift_"
                f"nu{nu:.3e}_t{t0}_{t1}_dt{dt}_r{r}.npz"
            )

            data = np.load(fn)

            errors.append(data["rel_error_all"])

        plt.plot(
            r_list_test,
            errors,
            marker=markers[i],
            linewidth=2,
            label=rf"$Re={Re_labels[i]}$",
        )

    plt.yscale("log")
    plt.xlabel(r"$r$", fontsize=18)
    plt.ylabel("RL2 error", fontsize=18)

    plt.legend(fontsize=14)
    plt.tick_params(labelsize=15)

    plt.tight_layout()

    plt.savefig(
        "figures/NS_RL2_error.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.show()

# ==========================================================
# Main
# ==========================================================

os.makedirs("figures", exist_ok=True)

plot_singular_values()
plot_rom_error()
