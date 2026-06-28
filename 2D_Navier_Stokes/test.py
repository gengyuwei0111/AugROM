import time
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import torch
import matplotlib

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

from scipy.linalg import lu_factor, lu_solve
from ngsolve import *
from netgen.geom2d import SplineGeometry

from utils import fnn_forward_numpy, extract_fnn_numpy
from model import FullyNN


def alfeld_barycentric_refine(mesh, nref=1):
    if not hasattr(mesh, "SplitElements_Alfeld"):
        raise RuntimeError("Need mesh.SplitElements_Alfeld() for SV/Alfeld refinement.")
    for _ in range(int(nref)):
        mesh.SplitElements_Alfeld()
    return mesh


def build_mesh_like_fom(
    H=0.41,
    radius=0.05,
    Lx=2.0,
    curve_order=1,
    use_barycentric_refine=True,
    bary_nref=1,
):
    geo = SplineGeometry()
    x1 = Lx / 4.0
    x2 = 2.0 * Lx / 4.0

    geo.AddRectangle(
        (0, 0), (x1, H),
        leftdomain=1, rightdomain=0,
        bcs=("wall", None, "wall", "inlet"),
    )
    geo.AddRectangle(
        (x1, 0), (x2, H),
        leftdomain=2, rightdomain=0,
        bcs=("wall", None, "wall", None),
    )
    geo.AddRectangle(
        (x2, 0), (Lx, H),
        leftdomain=3, rightdomain=0,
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
    mesh.Curve(int(curve_order))

    if use_barycentric_refine:
        mesh = alfeld_barycentric_refine(mesh, nref=bary_nref)
        mesh.Curve(int(curve_order))

    return mesh


def select_idx_by_time(times, tmin, tmax):
    times = np.asarray(times, dtype=float)
    return np.where((times >= tmin - 1e-15) & (times <= tmax + 1e-15))[0]


def apply_mat(MatV, vec_full):
    vx = MatV.CreateColVector()
    vy = MatV.CreateColVector()

    vx.FV().NumPy()[:] = vec_full
    vy.data = MatV * vx

    return vy.FV().NumPy().copy()


def mass_norm(vec, Mmat):
    mv = apply_mat(Mmat, vec)
    val = float(np.dot(vec, mv))
    return np.sqrt(max(val, 0.0))


def coeff_Morth(vec_full, Mmat, Phi):
    mv = apply_mat(Mmat, vec_full)
    return Phi.T @ mv


class FNNROM_test:
    def __init__(
        self,
        basis_path,
        nu_test,
        dt,
        R=50,
        r=10,
        bary_nref=1,
        curve_order=1,
        sv_order=2,
        t0=5.0,
        t1=6.0,
        retrain=False,
    ):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.nu = nu_test
        self.dt = dt
        self.R = int(R)
        self.r = int(r)

        self.t0 = t0
        self.t1 = t1

        self.bary_nref = bary_nref
        self.curve_order = curve_order
        self.sv_order = sv_order

        self.retrain = retrain
        suffix = "_retrain" if self.retrain else ""

        basis = np.load(basis_path, allow_pickle=True)

        Phi = basis["Phi"].astype(np.float64)
        self.Phi = Phi[:, :self.R].copy()
        self.Ndof = self.Phi.shape[0]

        self.PhiR = self.Phi
        self.Phir = self.Phi[:, :self.r].copy()
        self.Phi_tail = self.Phi[:, self.r:self.R].copy()

        self.uL_mean = basis["lifting_g_mean"].astype(np.float64).copy()

        self.Ir = np.eye(self.r, dtype=np.float64)

        self.model_name = f"FNN_NS_r{self.r}_R{self.R}{suffix}"

        self.FNN = FullyNN(
            d_in=self.r + 2,
            d_out=self.R - self.r,
            hidden=(128, 128),
            pdrop=0.0,
        )

        self.FNN.eval()
        best_model = torch.load(
            f"checkpoints/{self.model_name}/checkpoint.pth.tar",
            map_location=self.device,
        )
        self.FNN.load_state_dict(best_model["state_dict"])
        self.FNN.eval()

        self.W_list, self.b_list, self.acts = extract_fnn_numpy(self.FNN)

        self._nn_x = np.empty(self.r + 2, dtype=np.float64)

        self.aR_nm1 = np.empty(self.R, dtype=np.float64)
        self.aR_n = np.empty(self.R, dtype=np.float64)
        self.bR_extrap = np.empty(self.R, dtype=np.float64)

        self.mesh = None
        self.V = None
        self.M = None
        self.K = None
        self.conv = None
        self.gfw = None

        self.KrR = None
        self.KuL_r = None

        self.CrR_uL = None
        self.CuL_uL = None
        self.CrR_phi = None
        self.CuL_phi = None

    def nn_tail_numpy(self, a_r, t):
        self._nn_x[:self.r] = a_r
        self._nn_x[self.r] = t
        self._nn_x[self.r + 1] = self.nu

        return fnn_forward_numpy(
            self._nn_x,
            self.W_list,
            self.b_list,
            self.acts,
        )

    def build_fe_from_fom(self, fom_npz):
        data = np.load(fom_npz, allow_pickle=True)

        self.H = data["H"]
        self.Lx = data["Lx"]
        self.radius =data["radius"]
        self.Um = data["Um"]

        self.mesh = build_mesh_like_fom(
            H=self.H,
            radius=self.radius,
            Lx=self.Lx,
            curve_order=self.curve_order,
            use_barycentric_refine=True,
            bary_nref=self.bary_nref,
        )

        self.V = VectorH1(
            self.mesh,
            order=self.sv_order,
            dirichlet="wall|cyl|inlet",
        )

        if self.V.ndof != self.Ndof:
            raise RuntimeError(
                f"[DOF mismatch] FE ndof={self.V.ndof} != basis Ndof={self.Ndof}"
            )

        u, v = self.V.TrialFunction(), self.V.TestFunction()

        self.M = BilinearForm(self.V, symmetric=True)
        self.M += InnerProduct(u, v) * dx
        self.M.Assemble()

        self.K = BilinearForm(self.V, symmetric=True)
        self.K += InnerProduct(grad(u), grad(v)) * dx
        self.K.Assemble()

        self.gfw = GridFunction(self.V)

        self.conv = BilinearForm(self.V)
        self.conv += InnerProduct(grad(u) * self.gfw, v) * dx

        MPhi = self.proj_mat(self.M.mat, self.PhiR, self.PhiR)
        Morth_err = np.max(np.abs(MPhi - np.eye(self.R)))

        print(f"\n\n[AUGROM] ndof={self.Ndof}, r={self.r}, R={self.R}, nu={self.nu:.6e}")
        print(f"[CHECK] max |Phi_R^T M Phi_R - I| = {Morth_err:.6e}")
        print(f"[FE] V.ndof={self.V.ndof}, ne={self.mesh.ne}")
        print(f"[LIFT] ||uL_mean||_M = {mass_norm(self.uL_mean, self.M.mat):.6e}")

    def proj_mat(self, MatV, Phi_test, Phi_trial):
        Nv, r_trial = Phi_trial.shape

        vx = MatV.CreateColVector()
        vy = MatV.CreateColVector()

        Y = np.zeros((Nv, r_trial), dtype=np.float64)

        for j in range(r_trial):
            vx.FV().NumPy()[:] = Phi_trial[:, j]
            vy.data = MatV * vx
            Y[:, j] = vy.FV().NumPy()

        return Phi_test.T @ Y

    def proj_vec(self, vec_full):
        return self.Phir.T @ vec_full

    def build_offline_terms(self):
        self.KrR = self.proj_mat(self.K.mat, self.Phir, self.PhiR)
        self.KuL_r = self.proj_vec(apply_mat(self.K.mat, self.uL_mean))

    def build_offline_convection_bases(self):
        r, R = self.r, self.R

        print("[OFFLINE] building reduced convection bases...")
        t0 = time.perf_counter()

        def assemble_reduce_for_wind(w_full_vec):
            self.gfw.vec.FV().NumPy()[:] = w_full_vec
            self.conv.Assemble()

            CrR = self.proj_mat(self.conv.mat, self.Phir, self.PhiR)
            CuL = self.proj_vec(apply_mat(self.conv.mat, self.uL_mean))

            return CrR, CuL

        self.CrR_uL, self.CuL_uL = assemble_reduce_for_wind(self.uL_mean)

        self.CrR_phi = np.zeros((R, r, R), dtype=np.float64)
        self.CuL_phi = np.zeros((R, r), dtype=np.float64)

        for k in range(R):
            CrRk, CuLk = assemble_reduce_for_wind(self.PhiR[:, k])
            self.CrR_phi[k, :, :] = CrRk
            self.CuL_phi[k, :] = CuLk

        t1 = time.perf_counter()
        print(f"[OFFLINE] convection bases done. time = {t1 - t0:.3f} s")

    def conv_reduced_fast_from_b(self, bR):
        CrR = self.CrR_uL + np.tensordot(bR, self.CrR_phi, axes=(0, 0))
        CuL = self.CuL_uL + bR @ self.CuL_phi

        return CrR, CuL

    def run(
        self,
        fom_npz,
        t0=5.0,
        t1=6.0,
        save=True,
        save_dir="datas/ROM/NN_globalMean",
    ):
        data = np.load(fom_npz, allow_pickle=True)

        vel_all = data["vel"].astype(np.float64)
        times_all = data["times"].astype(np.float64)

        idx = select_idx_by_time(times_all, t0, t1)

        vel = vel_all[idx]
        times = times_all[idx]
        Nt = len(times)

        print(
            f"[RUN] compare window: {times[0]:.6f} to {times[-1]:.6f}, "
            f"Nt={Nt - 1}, dt={self.dt}"
        )

        u0_res = vel[0] - self.uL_mean
        a0_R = coeff_Morth(u0_res, self.M.mat, self.PhiR)

        a0_r = a0_R[:self.r].copy()
        a0_tail = a0_R[self.r:].copy()


        a_r_hist = np.zeros((Nt, self.r), dtype=np.float64)
        tail_nn_hist = np.zeros((Nt, self.R - self.r), dtype=np.float64)
        u_rom = np.zeros_like(vel, dtype=np.float64)

        a_r_hist[0, :] = a0_r
        tail_nn_hist[0, :] = a0_tail
        u_rom[0, :] = self.uL_mean + self.Phir @ a0_r + self.Phi_tail @ a0_tail

        Kr_rr = self.KrR[:, :self.r]
        Kr_rt = self.KrR[:, self.r:self.R]

        time_all = 0.0

        # Euler startup
        t_step0 = time.perf_counter()

        CrR0, CuL_r0 = self.conv_reduced_fast_from_b(a0_R)

        Cr_rr = CrR0[:, :self.r]
        Cr_rt = CrR0[:, self.r:self.R]

        A = self.Ir + self.dt * (self.nu * Kr_rr + Cr_rr)

        rhs = (
            a0_r
            - self.dt * (self.nu * (Kr_rt @ a0_tail) + Cr_rt @ a0_tail)
            - self.dt * (self.nu * self.KuL_r + CuL_r0)
        )

        lu, piv = lu_factor(A)
        a1_r = lu_solve((lu, piv), rhs)

        t_step1 = time.perf_counter()
        time_all += t_step1 - t_step0

        t_nn0 = time.perf_counter()
        tail1 = self.nn_tail_numpy(a1_r, times[1])
        t_nn1 = time.perf_counter()
        time_all += t_nn1 - t_nn0

        a_r_hist[1, :] = a1_r
        tail_nn_hist[1, :] = tail1
        u_rom[1, :] = self.uL_mean + self.Phir @ a1_r + self.Phi_tail @ tail1

        # BDF2 loop
        for n in range(1, Nt - 1):
            self.aR_nm1[:self.r] = a_r_hist[n - 1]
            self.aR_nm1[self.r:] = tail_nn_hist[n - 1]

            self.aR_n[:self.r] = a_r_hist[n]
            self.aR_n[self.r:] = tail_nn_hist[n]

            self.bR_extrap[:] = 2.0 * self.aR_n - self.aR_nm1

            t_step0 = time.perf_counter()

            CrR, CuL_r = self.conv_reduced_fast_from_b(self.bR_extrap)

            Cr_rr = CrR[:, :self.r]
            Cr_rt = CrR[:, self.r:self.R]

            tail_n = tail_nn_hist[n]
            tail_nm1 = tail_nn_hist[n - 1]
            tail_np1_ex = 2.0 * tail_n - tail_nm1

            A = 3.0 * self.Ir + 2.0 * self.dt * (self.nu * Kr_rr + Cr_rr)

            rhs = (
                4.0 * a_r_hist[n]
                - a_r_hist[n - 1]
                - 2.0 * self.dt * (
                    self.nu * (Kr_rt @ tail_np1_ex)
                    + Cr_rt @ tail_np1_ex
                )
                - 2.0 * self.dt * (self.nu * self.KuL_r + CuL_r)
            )

            lu, piv = lu_factor(A)
            a_next_r = lu_solve((lu, piv), rhs)

            t_step1 = time.perf_counter()
            time_all += t_step1 - t_step0

            t_nn0 = time.perf_counter()
            tail_next = self.nn_tail_numpy(a_next_r, times[n + 1])
            t_nn1 = time.perf_counter()
            time_all += t_nn1 - t_nn0

            a_r_hist[n + 1, :] = a_next_r
            tail_nn_hist[n + 1, :] = tail_next

            u_rom[n + 1, :] = (
                self.uL_mean
                + self.Phir @ a_next_r
                + self.Phi_tail @ tail_next
            )

        print(f"[RUN] online time = {time_all:.6f} s")

        # ========================================================
        # Relative L2(M) errors
        # ========================================================
        err_abs_M = np.zeros(Nt, dtype=np.float64)
        fom_norm_M = np.zeros(Nt, dtype=np.float64)

        for i in range(Nt):
            err_abs_M[i] = mass_norm(u_rom[i] - vel[i], self.M.mat)
            fom_norm_M[i] = mass_norm(vel[i], self.M.mat)

        rel_error = err_abs_M / fom_norm_M

        rel_error_all = (
            np.sqrt(np.sum(err_abs_M ** 2))
            / np.sqrt(np.sum(fom_norm_M ** 2))
        )

        print("\n=== Relative L2(M) error ===")
        print(f"rel_error_all = {rel_error_all:.6e}")

        if save:
            os.makedirs(save_dir, exist_ok=True)

            out = os.path.join(
                save_dir,
                f"NS_NN_GLOBALMEAN_"
                f"nu{self.nu:.3e}_R{self.R}_r{self.r}_t{t0:.3f}-{t1:.3f}.npz",
            )

            np.savez(
                out,
                times=times,
                u_rom=u_rom,
                u_fom=vel,
                a_r=a_r_hist,
                tail_nn=tail_nn_hist,
                err_abs_M=err_abs_M,
                fom_norm_M=fom_norm_M,
                rel_error=rel_error,
                rel_error_all=rel_error_all,
                nu=self.nu,
                dt=self.dt,
                R=self.R,
                r=self.r,
                lifting_mode="global_mean_from_basis",
                convection_mode="offline_linear_wind_decomposition",
                nn_mode="numpy_export",
            )

            print(f"[SAVE] {out}")

        return (
            times,
            u_rom,
            a_r_hist,
            tail_nn_hist,
            rel_error,
            err_abs_M,
            rel_error_all,
        )

