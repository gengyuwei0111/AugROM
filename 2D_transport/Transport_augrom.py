import os
import matplotlib.pyplot as plt
import numpy as np
from trainer import FNNROM
from test import FNNROM_tester
from pathlib import Path
nn_error_dir = Path("datas/NN_error")
nn_error_dir.mkdir(parents=True, exist_ok=True)


Nx_interior=Ny_interior=254
dt=0.001
sigma2=0.01
T_final = 2 * np.pi
freq=10
domain = [-1, 1, -1, 1]



w_train = np.linspace(0.5, 2, 16)
w_train = np.around(w_train, 2)

w_test = [0.734, 1.149, 1.377, 1.682, 1.925]

r = 10
R = 60


# ==========================================================
# Train the closure model.
#
# Pretrained checkpoints are included in the repository.
# Running this script trains a new model and saves it with
# the "retrain" suffix, leaving the provided checkpoints
# unchanged.
# ==========================================================
retrain = True

if retrain == True:
    ####train closure model
    train_closure = FNNROM(Nx=Nx_interior, Ny=Ny_interior, domain=domain, dt=dt, T=T_final, w_train=w_train, w_test=w_test, r=r, R=R, freq=freq,retrain = retrain)
    train_closure.trainer()


#### test the AugROM on the test set
for w in w_test:
    solver = FNNROM_tester(Nx=Nx_interior, Ny=Ny_interior, domain=domain, dt=dt, T=T_final, w_test=w, r=r, R=R, freq=freq,retrain=retrain)
    solver.tester()

def load_mean_errors(r, R,w_test, data_dir, nn_data_dir):
    rom_all = []
    augrom_all = []
    nn_all = []

    for w in w_test:
        rom_file = os.path.join(
            data_dir,
            f"Transport_ROM_r{R}_w{w}_all.npz"
        )
        rom_all.append(np.load(rom_file)["rel_error"])

        augrom_file = os.path.join(
            data_dir,
            f"Transport_NNROM_r{r}_R{R}_w{w}_all.npz"
        )
        nn_file = os.path.join(
            nn_data_dir,
            f"neural_network_error_w{w}_r{r}_R{R}.npz"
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
    r=10,
    R=80,
    data_dir="datas/ROM",
    nn_data_dir="datas/NN_error",
):


    rom_mean, augrom_mean, nn_mean = load_mean_errors(r, R,w_test, data_dir, nn_data_dir)

    T = T_final
    time = np.linspace(0, T, len(rom_mean))

    plt.figure(figsize=(5.2, 4))

    plt.plot(time, rom_mean, linewidth=2, linestyle="-")
    plt.plot(time, augrom_mean, linewidth=2, linestyle="--")
    plt.plot(time, nn_mean, linewidth=1.8, linestyle=":")

    plt.yscale("log")


    plt.ylim(1e-4, 1e-1)
    labels = [
        f"ROM({R})",
        rf"AugROM$({r},{R})$",
        r"${\mathrm{NN}_{cm}}$",
    ]
    save_name = f"figures/Transport_L2_errors_r{r}_R{R}.png"

    plt.xlabel("Time", fontsize=18)
    plt.ylabel("RL2 error", fontsize=18)
    plt.tick_params(labelsize=15)

    plt.legend(labels, frameon=False, fontsize=12, loc="upper right")

    plt.tight_layout()
    plt.savefig(save_name, dpi=300, bbox_inches="tight")
    plt.show()



os.makedirs("figures", exist_ok=True)
plot_error_curves(r=r, R=R)


