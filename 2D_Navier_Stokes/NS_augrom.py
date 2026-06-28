from trainer import FNNROM
import numpy as np
from test import FNNROM_test
import os
from pathlib import Path
augrom_dir = Path("datas/ROM/NN_globalMean")
augrom_dir.mkdir(parents=True, exist_ok=True)


r = 10
R=60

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
#
nus_test = np.array([2.632e-04, 9.091e-04, 2.857e-03])

# ==========================================================
# Train the closure model.
#
# Pretrained checkpoints are included in the repository.
# Running this script trains a new model and saves it with
# the "retrain" suffix, leaving the provided checkpoints
# unchanged.
# ==========================================================
retrain = True


if retrain ==True:
    #### train closure model
    train_closure = FNNROM(nu_train=nus_train, nu_test =nus_test,t0=t0,t1=t1,nu_min =nu_min,nu_max =nu_max, r=r,R=R,retrain=retrain)
    train_closure.trainer()


def fom_path(nu, base_dir="datas/FOM", dt=dt, T=T):
    return os.path.join(
        base_dir,
        f"FOM_cylinder_BDF2_SV_nu{nu}_dt{dt}_T{T}.npz",
    )
basis_path = "datas/ROM/basis_window_5_6_GLOBALMEAN_LIFT.npz"

#####test the augrom on the test set
for nu_test in nus_test:
    fom_file = fom_path(nu_test)
    rom = FNNROM_test(
        basis_path=basis_path,
        nu_test=nu_test,
        dt=dt,
        R=R,
        r=r,
        bary_nref=bary_nref,
        curve_order=curve_order,
        sv_order=sv_order,
        t0=t0,
        t1=t1,
        retrain=retrain,
    )

    rom.build_fe_from_fom(fom_file)
    rom.build_offline_terms()
    rom.build_offline_convection_bases()
    rom.run(
        fom_file,
        t0=t0,
        t1=t1,
        save=True,
    )