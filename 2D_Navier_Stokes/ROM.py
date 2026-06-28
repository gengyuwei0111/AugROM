import os
import time

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

from scipy.linalg import lu_factor, lu_solve
from ngsolve import *
from netgen.geom2d import SplineGeometry


# ============================================================
# Mesh + SV spaces
# ============================================================
def build_mesh_VQX(
    Um=1.5,
    H=0.41,
    radius=0.05,
    Lx=2.0,
    sv_order=2,
    curve_order=1,
    bary_nref=1,
):
    geo = SplineGeometry()
    x1 = Lx / 4.0
    x2 = 2.0 * Lx / 4.0

    geo.AddRectangle(
        (0, 0), (x1, H),
        leftdomain=1,
        rightdomain=0,
        bcs=("wall", None, "wall", "inlet"),
    )
    geo.AddRectangle(
        (x1, 0), (x2, H),
        leftdomain=2,
        rightdomain=0,
        bcs=("wall", None, "wall", None),
    )
    geo.AddRectangle(
        (x2, 0), (Lx, H),
        leftdomain=3,
        rightdomain=0,
        bcs=("wall", "outlet", "wall", None),
    )

    cx, cy = 0.2, 0.2
    cyl_dom = 1 if cx < x1 else (2 if cx < x2 else 3)

    geo.AddCircle(
        (cx, cy),
        r=radius,
        leftdomain=0,
        rightdomain=cyl_dom,
        bc="cyl",
        maxh=0.005,
    )

    geo.SetDomainMaxH(1, 0.01)
    geo.SetDomainMaxH(2, 0.02)
    geo.SetDomainMaxH(3, 0.04)

    mesh = Mesh(geo.GenerateMesh(maxh=0.04))
    mesh.Curve(curve_order)

    if not hasattr(mesh, "SplitElements_Alfeld"):
        raise RuntimeError("Need mesh.SplitElements_Alfeld().")

    for _ in range(int(bary_nref)):
        mesh.SplitElements_Alfeld()

    mesh.Curve(curve_order)

    V = VectorH1(mesh, order=int(sv_order), dirichlet="wall|cyl|inlet")
    Q = L2(mesh, order=int(sv_order - 1))
    X = V * Q

    return mesh, V, Q, X


def assemble_mass(V):
    u, v = V.TrialFunction(), V.TestFunction()
    M = BilinearForm(V, symmetric=True)
    M += InnerProduct(u, v) * dx
    M.Assemble()
    return M.mat


def assemble_stiffness(V, nu):
    u, v = V.TrialFunction(), V.TestFunction()
    K = BilinearForm(V, symmetric=True)
    K += float(nu) * InnerProduct(grad(u), grad(v)) * dx
    K.Assemble()
    return K.mat


def build_conv_form_like_FOM(V):
    u, v = V.TrialFunction(), V.TestFunction()
    w_gf = GridFunction(V)

    C = BilinearForm(V)
    C += ((grad(u) * w_gf) * v) * dx

    return C, w_gf


# ============================================================
# Linear algebra helpers
# ============================================================
def matvec(A, x):
    vx = A.CreateColVector()
    vy = A.CreateColVector()

    vx.FV().NumPy()[:] = x
    vy.data = A * vx

    return vy.FV().NumPy().copy()


def matmat_cols(A, X):
    vx = A.CreateColVector()
    vy = A.CreateColVector()

    Y = np.zeros_like(X, dtype=np.float64)

    for j in range(X.shape[1]):
        vx.FV().NumPy()[:] = X[:, j]
        vy.data = A * vx
        Y[:, j] = vy.FV().NumPy()

    return Y


def mass_norm(M, x):
    Mx = matvec(M, x)
    val = float(np.dot(x, Mx))
    return np.sqrt(max(val, 0.0))


# ============================================================
# Optional divergence check
# ============================================================
def div_metrics(mesh, vel_vec, V, Q):
    vel_gf = GridFunction(V)
    vel_gf.vec.FV().NumPy()[:] = vel_vec

    q = Q.TestFunction()
    lf = LinearForm(Q)
    lf += div(vel_gf) * q * dx
    lf.Assemble()

    weak_res = float(Norm(lf.vec))

    gf_divQ = GridFunction(Q)
    gf_divQ.Set(div(vel_gf))

    q_norm = float(sqrt(Integrate(gf_divQ * gf_divQ, mesh)))
    mean_div = float(Integrate(div(vel_gf), mesh))

    return {
        "weak_res": weak_res,
        "q_norm": q_norm,
        "mean_div": mean_div,
    }


# ============================================================
# Normal ROM with global-mean lifting
# ============================================================
class CylinderROM_GlobalMeanLifting_BDF2:
    def __init__(
        self,
        basis_npz,
        nu,
        r,
        t0=5.0,
        t1=6.0,
        tau=0.002,
        out_dir="datas/ROM",
        verbose_div_checks=True,
    ):
        self.nu = nu
        self.r = int(r)
        self.t0 = t0
        self.t1 = t1
        self.tau = tau
        self.out_dir = out_dir
        self.verbose_div_checks = bool(verbose_div_checks)

        os.makedirs(self.out_dir, exist_ok=True)

        b = np.load(basis_npz, allow_pickle=True)

        Phi_all = b["Phi"].astype(np.float64)
        self.Phi = Phi_all[:, :self.r].copy()
        self.ndof = self.Phi.shape[0]

        self.g_vec = b["lifting_g_mean"].astype(np.float64).copy()

        self.Um = b["Um"]
        self.H = b["H"]
        self.radius = b["radius"]
        self.Lx = b["Lx"]
        self.sv_order = b["sv_order"]
        self.curve_order = b["curve_order"]
        self.bary_nref =b["bary_nref"]

        self.mesh, self.V, self.Q, self.X = build_mesh_VQX(
            Um=self.Um,
            H=self.H,
            radius=self.radius,
            Lx=self.Lx,
            sv_order=self.sv_order,
            curve_order=self.curve_order,
            bary_nref=self.bary_nref,
        )


        self.M = assemble_mass(self.V)
        self.K = assemble_stiffness(self.V, self.nu)
        self.Cform, self.w_gf = build_conv_form_like_FOM(self.V)

        KPhi = matmat_cols(self.K, self.Phi)
        self.Kr = self.Phi.T @ KPhi

        Kg = matvec(self.K, self.g_vec)
        self.Kg_r = self.Phi.T @ Kg

        MPhi = matmat_cols(self.M, self.Phi)
        G = self.Phi.T @ MPhi
        self.Morth_err = float(np.max(np.abs(G - np.eye(self.r))))

        print(f"\n\n[ROM] ndof={self.ndof}, r={self.r}, nu={self.nu:.6e}")
        print(f"[CHECK] max |Phi^T M Phi - I| = {self.Morth_err:.6e}")

        if self.verbose_div_checks:
            gm = div_metrics(self.mesh, self.g_vec, self.V, self.Q)
            print(
                f"[CHECK] div(g_mean): "
                f"weak_res={gm['weak_res']:.6e}, "
                f"q_norm={gm['q_norm']:.6e}, "
                f"mean_div={gm['mean_div']:.6e}"
            )

        self._precompute_conv_reduction()

        self.times = None
        self.a_hist = None
        self.u_rom_all = None
        self.rel_error = None
        self.rel_error_all = None

    def _assemble_C_reduce(self, w_full_vec):
        self.w_gf.vec.FV().NumPy()[:] = w_full_vec
        self.Cform.Assemble()
        Cmat = self.Cform.mat

        CPhi = matmat_cols(Cmat, self.Phi)
        Cr = self.Phi.T @ CPhi

        Cg = matvec(Cmat, self.g_vec)
        Cg_r = self.Phi.T @ Cg

        return Cr, Cg_r

    def _precompute_conv_reduction(self):
        r = self.r

        print("[ROM] Offline precompute convection bases...")
        t0 = time.perf_counter()

        self.Cr_g, self.Cg_g = self._assemble_C_reduce(self.g_vec)

        self.Cr_phi = np.zeros((r, r, r), dtype=np.float64)
        self.Cg_phi = np.zeros((r, r), dtype=np.float64)

        for j in range(r):
            Crj, Cgj = self._assemble_C_reduce(self.Phi[:, j])
            self.Cr_phi[j, :, :] = Crj
            self.Cg_phi[j, :] = Cgj

        t1 = time.perf_counter()
        print(f"[ROM] Offline convection bases done. time={t1 - t0:.3f} s")

    def _assemble_C_reduce_fast_from_b(self, b):
        Cr = self.Cr_g + np.tensordot(b, self.Cr_phi, axes=(0, 0))
        Cg = self.Cg_g + b @ self.Cg_phi
        return Cr, Cg

    def _project_hom(self, u_full):
        u0 = u_full - self.g_vec
        Mu0 = matvec(self.M, u0)
        return self.Phi.T @ Mu0

    def _reconstruct_full(self, a):
        return self.g_vec + self.Phi @ a

    def run_from_fom(
        self,
        fom_npz,
        save=True,
        plot_rel=True,
    ):
        d = np.load(fom_npz, allow_pickle=True)

        times_fom = np.asarray(d["times"], dtype=np.float64)
        vel_fom = np.asarray(d["vel"], dtype=np.float64)

        idx0 = int(np.argmin(np.abs(times_fom - self.t0)))
        idx1 = int(np.argmin(np.abs(times_fom - self.t1)))

        times_run = times_fom[idx0:idx1 + 1].copy()
        fom_window = vel_fom[idx0:idx1 + 1, :].copy()

        Nt = len(times_run) - 1

        print(
            f"[RUN] FOM total range: {times_fom[0]:.6f} to {times_fom[-1]:.6f}"
        )
        print(
            f"[RUN] compare window: {times_run[0]:.6f} to {times_run[-1]:.6f}, "
            f"Nt={Nt}, dt={self.tau}"
        )

        a_hist = np.zeros((Nt + 1, self.r), dtype=np.float64)
        u_rom_all = np.zeros_like(fom_window, dtype=np.float64)

        u0_full = fom_window[0, :]
        a0 = self._project_hom(u0_full)

        a_hist[0, :] = a0
        u_rom_all[0, :] = self._reconstruct_full(a0)

        time_all = 0.0

        # Euler startup
        t_start = time.perf_counter()

        Cr0, Cg0 = self._assemble_C_reduce_fast_from_b(a0)

        A = np.eye(self.r) + self.tau * (self.Kr + Cr0)
        rhs = a0 - self.tau * (self.Kg_r + Cg0)

        lu, piv = lu_factor(A)
        a1 = lu_solve((lu, piv), rhs)

        t_end = time.perf_counter()
        time_all += t_end - t_start

        a_hist[1, :] = a1
        u_rom_all[1, :] = self._reconstruct_full(a1)

        a_prev2 = a0
        a_prev = a1

        # BDF2 loop
        for n in range(1, Nt):
            t_start = time.perf_counter()

            b_extrap = 2.0 * a_prev - a_prev2
            Cr, Cg = self._assemble_C_reduce_fast_from_b(b_extrap)

            A = 3.0 * np.eye(self.r) + 2.0 * self.tau * (self.Kr + Cr)
            rhs = (
                4.0 * a_prev
                - a_prev2
                - 2.0 * self.tau * (self.Kg_r + Cg)  #####global mean lifting
            )

            lu, piv = lu_factor(A)
            a_new = lu_solve((lu, piv), rhs)

            t_end = time.perf_counter()
            time_all += t_end - t_start

            a_hist[n + 1, :] = a_new
            u_rom_all[n + 1, :] = self._reconstruct_full(a_new)

            a_prev2 = a_prev
            a_prev = a_new

        print(f"[RUN] online time = {time_all:.6f} s")

        # ========================================================
        # Relative L2(M) errors
        # ========================================================
        err_abs_M = np.zeros(Nt + 1, dtype=np.float64)
        fom_norm_M = np.zeros(Nt + 1, dtype=np.float64)

        for i in range(Nt + 1):
            err_abs_M[i] = mass_norm(self.M, u_rom_all[i] - fom_window[i])
            fom_norm_M[i] = mass_norm(self.M, fom_window[i])

        rel_error = err_abs_M / fom_norm_M

        rel_error_all = (
            np.sqrt(np.sum(err_abs_M ** 2))
            / np.sqrt(np.sum(fom_norm_M ** 2))
        )

        self.times = times_run
        self.a_hist = a_hist
        self.u_rom_all = u_rom_all
        self.rel_error = rel_error
        self.rel_error_all = rel_error_all

        print("=== Relative L2(M) error ===")
        print(f"rel_error_all = {rel_error_all:.6e}")


        if save:
            nu_str = f"{self.nu:.3e}"
            out = os.path.join(
                self.out_dir,
                f"ROM_globalMeanLift_nu{nu_str}_t{self.t0}_{self.t1}_dt{self.tau}_r{self.r}.npz",
            )

            np.savez(
                out,
                nu=self.nu,
                t0=self.t0,
                t1=self.t1,
                dt=self.tau,
                times=times_run,
                a=a_hist,
                u_rom=u_rom_all,
                u_fom=fom_window,
                err_abs_M=err_abs_M,
                fom_norm_M=fom_norm_M,
                rel_error=rel_error,
                rel_error_all=rel_error_all,
                r=self.r,
                ndof=self.ndof,
                Morth_err=self.Morth_err,
            )

            print(f"[SAVE] {out}")

        return times_run, u_rom_all, a_hist, rel_error, rel_error_all

