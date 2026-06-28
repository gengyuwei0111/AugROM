import time

from ngsolve import *
from netgen.geom2d import SplineGeometry
import numpy as np
import os

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import matplotlib

matplotlib.use("TkAgg")


def alfeld_barycentric_refine(mesh, nref=1):

    if not hasattr(mesh, "SplitElements_Alfeld"):
        raise RuntimeError(
            "Your NGSolve build does NOT have mesh.SplitElements_Alfeld().\n"
            "This is required for proper Scott-Vogelius divergence-free property.\n"
            "Solution: pip install --pre --upgrade ngsolve"
        )

    for _ in range(int(nref)):
        mesh.SplitElements_Alfeld()

    return mesh


class CylinderFOM_BDF2_SV:
    """
    BDF2 + semi-implicit (linearized) convection, with Stokes initial condition.

    Space: Scott–Vogelius (typical lowest order)
        V = VectorH1(order = k)  (continuous P_k)
        Q = L2(order = k-1)      (discontinuous P_{k-1})
    """

    def __init__(self,
                 Um=1.5, H=0.41, radius=0.05, Lx=2.0,
                 nu=4.0e-3,
                 tend=3.0, tau=0.002,
                 sv_order=2,  # k in SV; lowest order usually k=2
                 maxh=0.01, curve_order=1,
                 use_barycentric_refine=True,
                 bary_nref=1,
                 t_save_start=0.0, t_save_end=None,
                 output_dir="datas/FOM"):

        self.Um = Um
        self.H = H
        self.radius = radius
        self.Lx =Lx

        self.nu = nu
        self.tend = tend
        self.tau = tau

        self.sv_order = int(sv_order)  # velocity order k
        self.p_order = int(sv_order - 1)  # pressure order k-1 (disc)
        if self.p_order < 0:
            raise ValueError("sv_order must be >= 1")

        self.maxh = float(maxh)
        self.curve_order = int(curve_order)

        self.use_barycentric_refine = bool(use_barycentric_refine)
        self.bary_nref = int(bary_nref)

        self.t_save_start = float(t_save_start)
        self.t_save_end = float(self.tend if t_save_end is None else t_save_end)

        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

        # filled after setup/run
        self.mesh = None
        self.V = None
        self.Q = None
        self.X = None

        self.a = None
        self.mass = None
        self.conv_imp = None

        self.gfu = None
        self.vel = None
        self.pres = None

        self.gfw = None  # stores advecting velocity

        # data
        self.Re = None
        self.times = None
        self.vel_snapshots = None
        self.pres_snapshots = None

    # -----------------------------
    # setup mesh
    # -----------------------------
    def build_mesh(self):
        geo = SplineGeometry()

        x1 = self.Lx / 4.0
        x2 = 2.0 * self.Lx / 4.0

        geo.AddRectangle((0, 0), (x1, self.H),
                         leftdomain=1, rightdomain=0,
                         bcs=("wall", None, "wall", "inlet"))

        geo.AddRectangle((x1, 0), (x2, self.H),
                         leftdomain=2, rightdomain=0,
                         bcs=("wall", None, "wall", None))

        geo.AddRectangle((x2, 0), (self.Lx, self.H),
                         leftdomain=3, rightdomain=0,
                         bcs=("wall", "outlet", "wall", None))

        cx, cy = 0.2, 0.2
        if cx < x1:
            cyl_dom = 1
        elif cx < x2:
            cyl_dom = 2
        else:
            cyl_dom = 3

        geo.AddCircle((cx, cy), r=self.radius,
                      leftdomain=0, rightdomain=cyl_dom,
                      bc="cyl", maxh=0.005)

        geo.SetDomainMaxH(1, 0.01)
        geo.SetDomainMaxH(2, 0.02)
        geo.SetDomainMaxH(3, 0.04)

        global_maxh = max(0.01, 0.02, 0.04)
        self.mesh = Mesh(geo.GenerateMesh(maxh=global_maxh))
        self.mesh.Curve(self.curve_order)

        print(f"Mesh before Alfeld: {self.mesh.ne} elements, {self.mesh.nv} vertices")

        if self.use_barycentric_refine:
            self.mesh = alfeld_barycentric_refine(self.mesh, nref=self.bary_nref)
            self.mesh.Curve(self.curve_order)
            print(f"Mesh after Alfeld:  {self.mesh.ne} elements, {self.mesh.nv} vertices")

    # -----------------------------
    # build SV spaces & operators
    # -----------------------------
    def build_spaces_and_operators(self):
        # Scott–Vogelius:
        # V = [P_k]^d ∩ H1 (continuous)
        # Q = P_{k-1} discontinuous => L2
        self.V = VectorH1(self.mesh, order=self.sv_order, dirichlet="wall|cyl|inlet")
        self.Q = L2(self.mesh, order=self.p_order)  # <-- discontinuous pressure
        self.X = self.V * self.Q

        u, p = self.X.TrialFunction()
        v, q = self.X.TestFunction()

        # Stokes operator:
        # note: pressure in L2 => no grad(p) term; the mixed form is still (div v, p) + (div u, q)(make the matrix symmetric)
        stokes = (self.nu * InnerProduct(grad(u), grad(v))
                  + div(u) * q
                  + div(v) * p)

        # Pressure stabilization:
        pstab = 1e-12
        stokes += (-pstab) * p * q

        self.a = BilinearForm(self.X, symmetric=True)
        self.a += stokes * dx
        self.a.Assemble()

        # mass (velocity block)
        self.mass = BilinearForm(self.X, symmetric=True)
        self.mass += InnerProduct(u, v) * dx
        self.mass.Assemble()

        # convection operator C_w(u,v) = ((w·∇)u, v)
        self.gfw = GridFunction(self.X)
        w_cf = self.gfw.components[0]
        self.conv_imp = BilinearForm(self.X)
        self.conv_imp += ((grad(u) * w_cf) * v * dx)

        # solution
        self.gfu = GridFunction(self.X)
        self.vel, self.pres = self.gfu.components

        print(f"[SV] V.ndof={self.V.ndof}, Q.ndof={self.Q.ndof}, X.ndof={self.V.ndof + self.Q.ndof}")

    def apply_inlet_bc(self):
        uin = CoefficientFunction((self.Um * 4.0 * y * (self.H - y) / (self.H * self.H), 0))
        self.vel.Set(uin, definedon=self.mesh.Boundaries("inlet"))

    def solve_initial_stokes(self):
        f = LinearForm(self.X)
        f.Assemble()

        inv_stokes = self.a.mat.Inverse(self.X.FreeDofs())
        res = f.vec.CreateVector()
        res.data = f.vec - self.a.mat * self.gfu.vec
        self.gfu.vec.data += inv_stokes * res

        print("Initial Stokes solution computed")

    # -----------------------------
    # run simulation
    # -----------------------------

    def check_divfree(self,mesh, vel, Q, label="", verbose=True):
        """
        Returns dict with:
          - weak_res: ||(div u, q)|| (assembled residual in Q)
          - proj_err: ||div u - P_Q(div u)||_L2  (tests if div u is representable in Q)
          - q_norm:   ||P_Q(div u)||_L2          (div magnitude in Q)
          - mean_div: ∫ div u dx
        """
        # ---- weak constraint residual: (div u, q) for all q in Q ----
        q = Q.TestFunction()
        lf = LinearForm(Q)
        lf += div(vel) * q * dx
        lf.Assemble()
        weak_res = float(Norm(lf.vec))

        # ---- L2 projection of div(u) into Q ----
        gf_divQ = GridFunction(Q)
        gf_divQ.Set(div(vel))  # L2-fit/projection into Q

        # ---- projection error: if div(u) ∈ Q, this should be ~ machine eps (on affine meshes) ----
        proj_err = float(sqrt(Integrate((div(vel) - gf_divQ) * (div(vel) - gf_divQ), mesh)))

        # ---- norm of projected divergence in Q ----
        q_norm = float(sqrt(Integrate(gf_divQ * gf_divQ, mesh)))

        # ---- mean divergence (global) ----
        mean_div = float(Integrate(div(vel), mesh))

        if verbose:
            print(f"[div-check]{' ' + label if label else ''} "
                  f"weak_res={weak_res:.3e}, proj_err={proj_err:.3e}, "
                  f"q_norm={q_norm:.3e}, mean_div={mean_div:.3e}")

        return {
            "weak_res": weak_res,
            "proj_err": proj_err,
            "q_norm": q_norm,
            "mean_div": mean_div
        }

    def run(self, draw_gui=False):
        print(f"\n=== Running FOM BDF2 (SV) semi-implicit convection for nu={self.nu} ===")
        U_mean = 2.0 * self.Um / 3.0
        self.Re = float(U_mean * 2.0 * self.radius / self.nu)
        print(f"Computed Reynolds number Re = {self.Re:.2f}")

        self.build_mesh()
        self.build_spaces_and_operators()
        self.apply_inlet_bc()
        self.solve_initial_stokes()
        self.check_divfree(self.mesh, self.vel, self.Q, label="after Stokes")

        Nt = int(round(self.tend / self.tau))

        gfu_prev2 = GridFunction(self.X)  # u^{n-1}
        gfu_prev = GridFunction(self.X)  # u^{n}
        gfu_prev2.vec.data = self.gfu.vec  # u^0

        times = []
        vel_snaps = []
        pres_snaps = []

        # save t=0
        t = 0.0
        times.append(t)
        vel_snaps.append(self.vel.vec.FV().NumPy().copy())
        pres_snaps.append(self.pres.vec.FV().NumPy().copy())

        if draw_gui:
            Draw(self.mesh)
            Draw(Norm(self.vel), self.mesh, "velocity_norm", sd=3)
            Redraw()

        n_saved = 0

        with TaskManager():
            # ---- Euler start ----
            print("\nStep 1: semi-implicit Euler to get u^1")

            self.gfw.vec.data = gfu_prev2.vec
            self.conv_imp.Assemble()
            time_all = 0

            aa = time.perf_counter()


            lhs_euler = self.mass.mat.CreateMatrix()
            lhs_euler.AsVector().data = (
                    self.mass.mat.AsVector()
                    + self.tau * self.a.mat.AsVector()
                    + self.tau * self.conv_imp.mat.AsVector()
            )
            inv_lhs_euler = lhs_euler.Inverse(self.X.FreeDofs())

            rhs_euler = self.mass.mat * gfu_prev2.vec

            self.gfu.vec.data = gfu_prev2.vec

            res_eu = self.gfu.vec.CreateVector()
            res_eu.data = rhs_euler - lhs_euler * self.gfu.vec
            self.gfu.vec.data += inv_lhs_euler * res_eu

            bb = time.perf_counter()

            time_all+= bb-aa

            # self.check_divfree(self.mesh, self.vel, self.Q, label="after Euler")

            t = self.tau
            if self.t_save_start <= t <= self.t_save_end:
                times.append(t)
                vel_snaps.append(self.vel.vec.FV().NumPy().copy())
                pres_snaps.append(self.pres.vec.FV().NumPy().copy())
                n_saved += 1

            gfu_prev.vec.data = self.gfu.vec
            print(f"u^1 computed at t={t:.4f}")

            # ---- BDF2 loop ----
            print("\nStarting BDF2 time stepping...")
            for n in range(1, Nt):
                t = (n + 1) * self.tau
                t1= time.perf_counter()

                self.gfw.vec.data = 2.0 * gfu_prev.vec - gfu_prev2.vec
                self.conv_imp.Assemble()

                lhs_bdf2 = self.mass.mat.CreateMatrix()
                lhs_bdf2.AsVector().data = (
                        3.0 * self.mass.mat.AsVector()
                        + 2.0 * self.tau * self.a.mat.AsVector()
                        + 2.0 * self.tau * self.conv_imp.mat.AsVector()
                )
                inv_lhs_bdf2 = lhs_bdf2.Inverse(self.X.FreeDofs())

                tmp_vec = 4.0 * gfu_prev.vec - gfu_prev2.vec
                rhs_bdf2 = self.gfu.vec.CreateVector()
                rhs_bdf2.data = self.mass.mat * tmp_vec

                self.gfu.vec.data = gfu_prev.vec

                res_bdf2 = self.gfu.vec.CreateVector()
                res_bdf2.data = rhs_bdf2 - lhs_bdf2 * self.gfu.vec
                self.gfu.vec.data += inv_lhs_bdf2 * res_bdf2

                gfu_prev2.vec.data = gfu_prev.vec
                gfu_prev.vec.data = self.gfu.vec

                t2 = time.perf_counter()

                time_all += t2-t1

                if self.t_save_start <= t <= self.t_save_end:
                    times.append(t)
                    vel_snaps.append(self.vel.vec.FV().NumPy().copy())
                    pres_snaps.append(self.pres.vec.FV().NumPy().copy())
                    n_saved += 1

                if draw_gui:
                    Redraw()

            print(f"FOM solve completed in {time_all:.4f} seconds.")

        print("\nTime stepping complete!")

        self.times = np.array(times)
        self.vel_snapshots = np.stack(vel_snaps, axis=0)
        self.pres_snapshots = np.stack(pres_snaps, axis=0)

        print(f"Snapshots stored in memory: {len(self.times)}")
        print(f"Final velocity dof-norm: {np.linalg.norm(self.vel_snapshots[-1]):.6f}")
        return self.times, self.vel_snapshots, self.pres_snapshots

    def save_npz(self, filename=None):
        if self.times is None:
            raise RuntimeError("No data. Run simulation first.")

        if filename is None:
            filename = os.path.join(
                self.output_dir,
                f"FOM_cylinder_BDF2_SV_nu{self.nu:.6g}_dt{self.tau}_T{self.tend}.npz"
            )

        np.savez(
            filename,
            times=self.times,
            vel=self.vel_snapshots,
            pres=self.pres_snapshots,
            nu=self.nu,
            Re=self.Re,
            Um=self.Um,
            H=self.H,
            radius=self.radius,
            Lx=self.Lx,
            dt=self.tau,
            T=self.tend,
            sv_order=self.sv_order,
            p_order=self.p_order,
            bary_refine=self.use_barycentric_refine,
            bary_nref=self.bary_nref
        )
        print(f"Saved to: {filename}")
        return filename

    def plot_vnorm_at_times(self, plot_times,nu, figsize=None, aspect="equal",
                            save=False, out_dir="figures",
                            nx=700*2, ny=160*2, field="norm"):
        """
        Scheme B: sample on a regular rectangular grid and plot with pcolormesh.
        This avoids triangulation interpolation artifacts ("icicles") near boundaries.

        field:
          - "norm" : ||u||
          - "ux"   : u_x
          - "uy"   : u_y
        """
        if self.times is None:
            raise RuntimeError("No snapshots. Run simulation first.")

        if figsize is None:
            ratio = self.Lx / self.H
            h = 3.2
            w = min(14.0, max(8.0, ratio * h))
            figsize = (w, h)

        # build regular grid
        xs = np.linspace(0.0, self.Lx, int(nx))
        ys = np.linspace(0.0, self.H, int(ny))

        gfuV = GridFunction(self.V)

        # choose coefficient function to sample
        if field.lower() in ["ux", "u_x", "x"]:
            cf = gfuV[0]
            title_name = "u_x"
        elif field.lower() in ["uy", "u_y", "y"]:
            cf = gfuV[1]
            title_name = "u_y"
        else:
            cf = Norm(gfuV)
            title_name = "||u||"

        for t_req in plot_times:
            # idx = int(np.argmin(np.abs(self.times - t_req)))
            # t_snap = float(self.times[idx])
            # idx = int(t_req/self.tau)

            idx = int(np.argmin(np.abs(self.times - t_req)))
            t_snap = float(self.times[idx])

            # load snapshot coefficients
            gfuV.vec.FV().NumPy()[:] = self.vel_snapshots[idx]

            # sample on grid
            Z = np.full((len(ys), len(xs)), np.nan, dtype=float)
            for j, yy in enumerate(ys):
                for i, xx in enumerate(xs):
                    try:
                        Z[j, i] = float(cf(self.mesh(xx, yy)))
                    except Exception:
                        # outside domain (e.g., inside cylinder) -> keep NaN
                        pass

            plt.figure(figsize=figsize)
            plt.pcolormesh(xs, ys, Z, shading="auto")
            plt.colorbar()
            plt.title(f"{title_name} at t≈{t_snap:.3f} (requested {t_req})")
            plt.xlabel("x")
            plt.ylabel("y")

            if aspect == "equal":
                plt.gca().set_aspect("equal", adjustable="box")
            else:
                plt.gca().set_aspect("auto")

            plt.xlim(0, self.Lx)
            plt.ylim(0, self.H)
            plt.tight_layout()
            if save:
                os.makedirs(out_dir, exist_ok=True)
                nu_str = f"{float(nu):.3e}"
                fname = os.path.join(out_dir, f"u_norm_0.03_nu{nu_str}_t{t_snap:.3f}.png")
                print(f"Saved: {fname}")
                plt.savefig(fname, dpi=200)


            # plt.show()
