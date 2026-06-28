from trainer import FNNROM
import numpy as np
from test import FNNROM_test
from trainer_nonlinear import FNNROM_nonlinear
from test_nonlinear import FNNROM_test_nonlinear
import os
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter



dt = 1e-5
Nx =Ny= 128
T = 0.02
freq = 10
r=20
R=200


bar_list = np.linspace(0.1, 0.4, 101)
bar_train = np.around(bar_list, 4)

train_set = set(bar_list.tolist())

rng = np.random.default_rng(1)
vals = []
while len(vals) < 20:
    x = float(rng.uniform(0.1, 0.4))
    x4 = round(x, 5)
    if x4 not in train_set:
        vals.append(x4)
bar_test = np.sort(np.array(vals))


# ==========================================================
# Train the closure model.
#
# Pretrained checkpoints are included in the repository.
# Running this script trains a new model and saves it with
# the "retrain" suffix, leaving the provided checkpoints
# unchanged.
# ==========================================================
retrain = False



if retrain ==True:
    #######train clousre model
    train_closure = FNNROM(dt=dt, ubar_train=bar_train, ubar_test = bar_test,T=T,r=r,R=R,freq= freq,retrain=retrain)
    train_closure.trainer()
    #####train nonlinear prediction model
    train_nonlinear = FNNROM_nonlinear(dt=dt, ubar_train=bar_train, ubar_test = bar_test,T=T,r=r,R=R,freq= freq,retrain=retrain)
    train_nonlinear.trainer()



#####test the AugROM (W/O NL) on the test set
for ubar_test in bar_test:
    test_closure = FNNROM_test( Nx= Nx, Ny=Ny,domain=(0,1,0,1),dt=dt,T=T,ubar_test = ubar_test,epsilon=0.01, r=r,R=R,retrain=retrain)
    test_closure.tester()
#####test the AugROM on the test set
if r==20:
    for ubar_test in bar_test:
        solver = FNNROM_test_nonlinear(Nx=Nx, Ny=Ny, domain=(0, 1, 0, 1), dt=dt, T=T, ubar_test=ubar_test, epsilon=0.01, r=r, R=R,retrain=retrain)
        solver.tester()


def load_ch_mean_errors(
    r,
    R,
    data_dir="data/ROM",
    use_nonlinear=True,
):
    rom_all = []
    augrom_all = []

    ROM_FMT = "CH_ROM_ubar_{bar}_r_{r}_a_all.npz"

    if use_nonlinear:
        AUGROM_FMT = (
            "CH_nonlinear_NNROM_ubar_"
            "{bar}_r{r}_R_{R}_a_all_mu.npz"
        )
    else:
        AUGROM_FMT = (
            "CH_NNROM_ubar_"
            "{bar}_r{r}_R_{R}_a_all.npz"
        )

    for bar in bar_test:
        rom_file = os.path.join(
            data_dir,
            ROM_FMT.format(bar=bar, r=R),
        )

        augrom_file = os.path.join(
            data_dir,
            AUGROM_FMT.format(bar=bar, r=r, R=R),
        )

        rom_all.append(np.load(rom_file)["rel_error"])
        augrom_all.append(np.load(augrom_file)["rel_error"])

    rom_all = np.asarray(rom_all)
    augrom_all = np.asarray(augrom_all)

    rom_mean = np.mean(rom_all, axis=0)[1:]
    augrom_mean = np.mean(augrom_all, axis=0)[1:]

    return rom_mean, augrom_mean


def plot_ch_error_curves(
    r=20,
    R=200,
    dt=1e-5,
    data_dir="datas/ROM",
    fig_dir="figures",
    use_nonlinear=True,
):
    os.makedirs(fig_dir, exist_ok=True)

    rom_mean, augrom_mean = load_ch_mean_errors(
        r=r,
        R=R,
        data_dir=data_dir,
        use_nonlinear=use_nonlinear,
    )

    Nt = len(rom_mean)
    time = np.arange(Nt) * dt * 10

    plt.figure(figsize=(5.2, 3.8))

    plt.plot(
        time,
        augrom_mean,
        color="#ff7f0e",
        linewidth=2,
        linestyle="-.",
    )

    plt.plot(
        time,
        rom_mean,
        color="#2ca02c",
        linewidth=2,
        linestyle="-",
    )

    plt.yscale("log")
    plt.xlabel("Time", fontsize=18)
    plt.ylabel("RL2 error", fontsize=18)
    plt.tick_params(labelsize=15)
    plt.ylim(1e-2, 1)
    plt.gca().xaxis.set_major_formatter(StrMethodFormatter("{x:.3g}"))

    if use_nonlinear:
        labels = [
            rf"AugROM$({r},{R})$",
            rf"ROM$({R})$",
        ]
        save_name = os.path.join(
            fig_dir,
            f"CH_nonlinear_RL2_errors_r{r}_R{R}.png",
        )
    else:
        labels = [
            rf"AugROM (w/o $\mathrm{{NN}}_{{nl}}$)$({r},{R})$",
            rf"ROM$({R})$",
        ]
        save_name = os.path.join(
            fig_dir,
            f"CH_RL2_errors_r{r}_R{R}.png",
        )

    plt.legend(
        labels,
        frameon=False,
        fontsize=12,
        loc="upper left",
    )

    plt.tight_layout()
    plt.savefig(save_name, dpi=300, bbox_inches="tight")
    plt.show()



if r==20:
    plot_ch_error_curves(
        r=r,
        R=R,
        dt=dt,
        data_dir="datas/ROM",
        fig_dir="figures",
        use_nonlinear=True,)


plot_ch_error_curves(
    r=r,
    R=R,
    dt=dt,
    data_dir="datas/ROM",
    fig_dir="figures",
    use_nonlinear=False,
)
