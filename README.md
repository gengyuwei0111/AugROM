# AugROM
Implementation of the Augmented Reduced-Order Modeling (AugROM) framework.
# Burgers Example
## Workflow

The Burgers example should be run in the following order:

1. **Run the FOM.py**

   * Generate the full-order solution.

2. **Run the ROM.py**

   * Compute the POD basis and save the ROM coefficients used for training.

3. **Train the closure model with trainer.py**

   * Pretrained checkpoints are already provided in this repository.
   * Retraining is **optional**.
   * If you retrain the closure model, the newly trained checkpoint will be saved with the `_retrain` suffix to avoid overwriting the provided pretrained checkpoint.

4. **Train the nonlinear model trainer_nonlinear.py**

   * This step requires the trained closure model.
   * As above, retrained checkpoints are saved with the `_retrain` suffix.

5. **Testing**

   * `test.py` evaluates the AugROM with the closure model.
   * `test_nonlinear.py` evaluates the AugROM with both the closure model and the nonlinear prediction model.

## Notes

* The provided pretrained checkpoints reproduce the results reported in the paper.
* Retraining is not required unless you wish to train the models from scratch or experiment with different hyperparameters.
* Additional examples (e.g., other PDEs) will be added to this repository in future updates.
