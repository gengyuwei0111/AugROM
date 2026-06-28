import os
import numpy as np
# from scipy.linalg import eigh


def matmat_cols(A, X):
    vx = A.CreateColVector()
    vy = A.CreateColVector()
    Y = np.zeros_like(X, dtype=np.float64)

    for j in range(X.shape[1]):
        vx.FV().NumPy()[:] = X[:, j]
        vy.data = A * vx
        Y[:, j] = vy.FV().NumPy()

    return Y


def build_global_mean_basis(
    snapshot_all,
    M,
    R=200,
    t0=5.0,
    t1=6.0,
    save_path="datas/ROM/basis_window_5_6_GLOBALMEAN_LIFT.npz",
    Um=1.5,
    H=0.41,
    radius=0.05,
    Lx=2.0,
    sv_order=2,
    curve_order=1,
    bary_nref=1,
):
    snap_all = []

    for snap in snapshot_all:
        times = snap["times"]
        vel = snap["vel"]

        idx0 = np.argmin(np.abs(times - t0))
        idx1 = np.argmin(np.abs(times - t1))

        snap_all.append(vel[idx0:idx1 + 1])

    snap_all = np.vstack(snap_all)

    # global mean lifting
    g_mean = np.mean(snap_all, axis=0)

    # lifted snapshots: shape = (ndof, Ns)
    X = (snap_all - g_mean).T

    # mass-weighted snapshot POD
    MX = matmat_cols(M, X)

    C = X.T @ MX
    C = 0.5 * (C + C.T)

    eigvals, eigvecs = np.linalg.eigh(C)

    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]

    tol = 1e-14 * max(1.0, float(eigvals[0]))
    r_eff = min(R, np.sum(eigvals > tol))

    eigvals_R = eigvals[:r_eff]
    eigvecs_R = eigvecs[:, :r_eff]

    Phi = X @ (eigvecs_R / np.sqrt(eigvals_R)[None, :])

    MPhi = matmat_cols(M, Phi)
    G = Phi.T @ MPhi
    G = 0.5 * (G + G.T)

    gl, Q = np.linalg.eigh(G)
    gl = np.maximum(gl, 1e-14 * max(1.0, float(gl.max())))

    Phi = Phi @ (Q * (1.0 / np.sqrt(gl))) @ Q.T

    # energy information
    eigvals_pos = np.maximum(eigvals, 0.0)
    cum_energy = np.cumsum(eigvals_pos / np.sum(eigvals_pos))

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    np.savez(
        save_path,
        Phi=Phi,
        lifting_g_mean=g_mean,
        singvals=np.sqrt(np.clip(eigvals, 0, None)),
        cum_energy=cum_energy,
        R=R,
        t0=t0,
        t1=t1,
        Um=Um,
        H=H,
        radius=radius,
        Lx=Lx,
        sv_order=sv_order,
        curve_order=curve_order,
        bary_nref=bary_nref,
    )

    print(f"Basis saved to {save_path}")
    print(f"Phi shape: {Phi.shape}")
    print(f"r_eff = {r_eff}")

    return Phi, g_mean