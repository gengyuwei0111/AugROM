# AugROM

Implementation of the **Augmented Reduced-Order Modeling (AugROM)** framework.

Currently, the repository contains examples for:

- 1D Burgers equation
- 2D Transport equation
- 2D Navier--Stokes equations
- 2D Cahn--Hilliard equation

---

# Workflow

Each example follows the same workflow.

## Step 1. Generate the POD basis and training data

Run the corresponding `*_fom_rom.py` script.

| Example | Script |
|---------|--------|
| Burgers | `1D_burgers_fom_rom.py` |
| Transport | `Transport_fom_rom.py` |
| Navier--Stokes | `NS_fom_rom.py` |
| Cahn--Hilliard | `CH_fom_rom.py` |

This step will

- generate the full-order simulations,
- construct the POD basis,
- generate the reduced snapshots,
- prepare the training data for AugROM.

---

## Step 2. Train the AugROM neural network and test the AugROM accuracy

Run the corresponding `*_augrom.py` script.

For example,

| Example | Script |
|---------|--------|
| Burgers | `1D_burgers_augrom.py` |
| Transport | `Transport_augrom.py` |
| Navier--Stokes | `NS_augrom.py` |
| Cahn--Hilliard | `CH_augrom.py` |

By default, these scripts load the pretrained checkpoints included in this repository.

The provided checkpoints reproduce the numerical results reported in the paper.

---

## Optional: Retrain the neural network

Retraining is **not required**.

If you wish to train the neural network from scratch or experiment with different hyperparameters, simply set

```python
retrain = True
```

in the corresponding `*_augrom.py` script.

New checkpoints will be saved with the `_retrain` suffix, so the provided pretrained checkpoints will not be overwritten.

---

## Notes

- Pretrained checkpoints are included for all examples.
- Running the `*_augrom.py` scripts directly reproduces the results in the paper.
- Retraining is optional and intended only for users who wish to customize the models.
## Requirements

Most examples depend only on standard Python scientific libraries (NumPy, SciPy, PyTorch, Matplotlib, etc.).

The **2D Navier--Stokes** example additionally depends on **NGSolve**, which must be installed before running

- `NS_fom_rom.py`
- `NS_augrom.py`

Please refer to the official NGSolve installation guide:

https://ngsolve.org/installation.html
