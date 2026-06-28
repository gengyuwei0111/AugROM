import numpy as np
import matplotlib.pyplot as plt
import os
from trainer import FNNROM
from test import FNNROMTester
from train_nonlinear import FNNROM_Nonlinear
from test_nonlinear import FNNROM_Nonlinear_tester
from pathlib import Path

nn_error_dir = Path("datas/NN_error")
nn_error_dir.mkdir(parents=True, exist_ok=True)





r = 10
R = 80
Nx=256
dt = 0.05
T=25
# ==========================================================
# Train the closure model.
#
# Pretrained checkpoints are included in the repository.
# Running this script trains a new model and saves it with
# the "retrain" suffix, leaving the provided checkpoints
# unchanged.
# ==========================================================
retrain = False




mu1_train = np.round(np.linspace(4.25, 5.5, 9), 3)
mu2_train = np.round(np.linspace(0.015, 0.03, 7), 4)
train_params = np.array([(mu1, mu2) for mu1 in mu1_train for mu2 in mu2_train])

test_params = np.array([
    (4.312, 0.0165),
    (4.587, 0.0198),
    (4.846, 0.0227),
    (5.073, 0.0254),
    (5.281, 0.0276),
    (5.447, 0.0292),
])


if retrain==True:
    #######train clousre model
    train_closure = FNNROM(dt=dt, Nx=Nx,train_params =train_params, test_params = test_params,r=r,R=R,retrain=retrain)
    train_closure.trainer()

    #####train nonlinear prediction model
    train_nonlinear = FNNROM_Nonlinear( dt=dt, Nx=Nx, train_params =train_params, test_params=test_params, r=r, R=R,retrain=retrain)
    train_nonlinear.trainer()





for i, (mu1, mu2) in enumerate(test_params):
    #######test AugROM(w/o NL) on the test set
    solve_colsure = FNNROMTester(dt=dt, Nx=Nx, mu1_test=mu1, mu2_test=mu2, r=r, R=R, retrain=retrain)
    solve_colsure .tester()

    #######test AugROM on the test set
    solve_both  = FNNROM_Nonlinear_tester(dt=dt,Nx=Nx, mu1_test=mu1, mu2_test=mu2, r=r, R=R,retrain=retrain)
    solve_both .tester()


def load_mean_errors(r, R, Nx, dt, test_params, data_dir, nn_data_dir, use_nonlinear=False):
    rom_all = []
    augrom_all = []
    nn_all = []

    for mu1, mu2 in test_params:
        rom_file = os.path.join(
            data_dir,
            f"Burgers_ROM_all_r{R}_mu1{mu1}_mu2{mu2}_Nx{Nx}_dt{dt}.npz"
        )
        rom_all.append(np.load(rom_file)["rel_error"])

        if use_nonlinear:
            augrom_file = os.path.join(
                data_dir,
                f"Burgers_nonlinear_NNROM_all_r{r}_R{R}_mu1{mu1}_mu2{mu2}_Nx{Nx}_dt{dt}.npz"
            )
            nn_file = os.path.join(
                nn_data_dir,
                f"nonlinear_neural_network_error_mu1{mu1}_mu2{mu2}_r{r}_R{R}.npz"
            )
        else:
            augrom_file = os.path.join(
                data_dir,
                f"Burgers_NNROM_all_r{r}_R{R}_mu1{mu1}_mu2{mu2}_Nx{Nx}_dt{dt}.npz"
            )
            nn_file = os.path.join(
                nn_data_dir,
                f"neural_network_error_mu1{mu1}_mu2{mu2}_r{r}_R{R}.npz"
            )

        augrom_all.append(np.load(augrom_file)["rel_error"])
        nn_all.append(np.load(nn_file)["RL2_error"])

    rom_all = np.asarray(rom_all)
    augrom_all = np.asarray(augrom_all)
    nn_all = np.asarray(nn_all)

    rom_mean = np.mean(rom_all, axis=0)[1:]
    augrom_mean = np.mean(augrom_all, axis=0)[1:]
    nn_mean = np.mean(nn_all, axis=0)[1:]

    return rom_mean, augrom_mean, nn_mean


def plot_error_curves(
    data_dir="datas/ROM",
    nn_data_dir="datas/NN_error",
    use_nonlinear=False,
):

    rom_mean, augrom_mean, nn_mean = load_mean_errors(
        r, R, Nx, dt, test_params, data_dir, nn_data_dir, use_nonlinear
    )

    Nt = len(rom_mean)
    time = np.arange(Nt) * dt

    plt.figure(figsize=(5.2, 4))

    plt.plot(time, rom_mean, linewidth=2, linestyle="-")
    plt.plot(time, augrom_mean, linewidth=2, linestyle="--")
    plt.plot(time, nn_mean, linewidth=1.8, linestyle=":")

    plt.yscale("log")

    if use_nonlinear:
        plt.ylim(1e-4, 1e-1)
        labels = [
            f"ROM({R})",
            rf"AugROM$({r},{R})$",
            r"${\mathrm{NN}_{nl}}$",
        ]
        save_name = f"figures/Burgers_nonlinear_L2_errors_r{r}_R{R}.png"
    else:
        plt.ylim(5e-4, 1e-1)
        labels = [
            f"ROM({R})",
            rf"AugROM (w/o $\mathrm{{NN}}_{{nl}}$)$({r},{R})$",
            r"${\mathrm{NN}_{cm}}$",
        ]
        save_name = f"figures/Burgers_L2_errors_r{r}_R{R}.png"

    plt.xlabel("Time", fontsize=18)
    plt.ylabel("RL2 error", fontsize=18)
    plt.tick_params(labelsize=15)

    plt.legend(labels, frameon=False, fontsize=12, loc="upper right")

    plt.tight_layout()
    plt.savefig(save_name, dpi=300, bbox_inches="tight")
    plt.show()


os.makedirs("figures", exist_ok=True)

# AugROM without nonlinear prediction model
plot_error_curves( use_nonlinear=False)

# AugROM with nonlinear prediction model
plot_error_curves( use_nonlinear=True)


