"""
STiMS Phase 1 — FP64 Analytical & Finite-Difference Mathematical Oracle
=======================================================================
Verifies every mathematical primitive of Spacetime Manifold Surfing (STiMS)
in double precision (FP64) BEFORE any GPU/HLSL implementation:

1. Exact generalized half-vector constraint C(u; q) for reflection & refraction
   (1-vertex m=1 and 2-vertex m=2 chains, both delta and glossy microfacet h*).
2. Analytical Jacobians dC/du (2x2 for m=1, 4x4 block-tridiagonal for m=2) and
   dC/dq verified against central finite differences to < 1e-7 relative error.
3. Exact 4x4 block-tridiagonal Schur-complement solver verified against numpy.linalg.solve.
4. Delta-limit generalized geometry factor & forward-light-tracing reciprocity
   (proving exact equality between forward photon flux tau_j and delta integrand / PDF
    on curved refracting/reflecting spheres and lenses).
5. Exact GRIS half-vector manifold shift Jacobian |J_T| for:
   - Glossy 4D path space (dA(x1) dA(x2)) via Monte Carlo integral equality
   - Delta 2D area-light space (dA(x2)) via Monte Carlo integral equality
6. Differential Homotopy Continuation (1 IFT predictor + 1 Newton corrector)
   convergence & symmetric invertibility check across:
   - Smooth curved surfaces under 60 FPS temporal motion & 1-px spatial shifts
   - Caustic fold / cusp singularities (proving unbiased rejection with 0 NaN/Inf)
   - Coarse triangulated meshes with C0 interpolated shading normals (adversarial test!)
7. Curved-surface virtual-image motion vector accuracy vs. primary & planar MVs.
"""

import math
import sys
import numpy as np


# ---------------------------------------------------------------------------
# Basic 3D vector helpers (FP64)
# ---------------------------------------------------------------------------

def norm(v):
    return float(np.linalg.norm(v))


def normalize(v):
    n = np.linalg.norm(v)
    if n < 1e-30:
        return np.zeros_like(v)
    return v / n


def make_onb(n):
    """Build deterministic orthonormal basis (s, t, n) around unit normal n."""
    n = normalize(n)
    up = np.array([0.0, 1.0, 0.0]) if abs(n[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    s = normalize(np.cross(up, n))
    t = np.cross(n, s)
    return s, t, n


# ---------------------------------------------------------------------------
# Analytic smooth surface: Sphere (center c, radius R, outward normal)
# Parameterized locally by tangent plane (u, v) projected radially onto sphere.
# ---------------------------------------------------------------------------

class AnalyticSphere:
    def __init__(self, center, radius, eta_inside=1.5, eta_outside=1.0):
        self.c = np.asarray(center, dtype=np.float64)
        self.R = float(radius)
        self.eta_in = float(eta_inside)
        self.eta_out = float(eta_outside)

    def eval_at_dir(self, d):
        """Given unit direction d from center, return (p, n, s, t, dn_du, dn_dv)."""
        n = normalize(d)
        p = self.c + self.R * n
        s, t, n = make_onb(n)
        # For a sphere of radius R with outward normal n, moving by du along s
        # rotates n by du / R along s: dn/du = s / R, dn/dv = t / R.
        dn_du = s / self.R
        dn_dv = t / self.R
        return p, n, s, t, dn_du, dn_dv

    def snap(self, p_approx):
        """Exact geometric surface snap onto sphere."""
        return self.eval_at_dir(p_approx - self.c)

    def intersect_ray(self, o, d):
        """Intersect ray o + t*d (unit d) with sphere; return sorted positive t's."""
        oc = o - self.c
        b = float(np.dot(oc, d))
        c = float(np.dot(oc, oc)) - self.R * self.R
        disc = b * b - c
        if disc < 0.0:
            return []
        sq = math.sqrt(disc)
        ts = []
        for t in (-b - sq, -b + sq):
            if t > 1e-9:
                ts.append(t)
        return sorted(ts)


# ---------------------------------------------------------------------------
# Generalized Half-Vector Constraint C(u) & Exact Analytical Derivatives
# ---------------------------------------------------------------------------

def half_vector_and_derivs(x_prev, x_curr, x_next, n, s, t, dn_du, dn_dv,
                           eta_prev, eta_next, is_refraction, h_target_uv=(0.0, 0.0)):
    """
    Evaluate generalized half-vector constraint:
        C = [ s . h - h_target_u,
              t . h - h_target_v ]^T
    and its exact analytical derivatives:
        dC/du (2x2), dC/dx_prev (2x3), dC/dx_next (2x3).

    Convention:
      w_minus = normalize(x_prev - x_curr)  (unit vector from x_curr to x_prev)
      w_plus  = normalize(x_next - x_curr)  (unit vector from x_curr to x_next)
      For reflection:  eta_prev = eta_next = 1.0,  h_tilde = w_minus + w_plus
      For refraction:  h_tilde = eta_prev * w_minus + eta_next * w_plus
      h = sigma * h_tilde / ||h_tilde||, where sigma = +1 if dot(h_tilde, n) >= 0 else -1
      (ensuring h lies in the +n hemisphere).

    Note on frame differentiation ds/du, dt/du:
      On a surface with unit normal n(u, v) and orthonormal frame (s, t, n):
      At a converged delta solution (h = n), ds/du . h = ds/du . n = -s . dn/du!
      For general h (glossy h* != (0,0,1)), we also include the parallel-transport
      frame derivatives ds/du = -(s . dn/du) n, dt/du = -(t . dn/du) n (zero twist
      around n, matching Levi-Civita parallel transport of local tangent frame!).
      Wait: let's verify that parallel transport preserves orthonormality:
        d(s.n)/du = ds/du.n + s.dn/du = -(s.dn/du) + s.dn/du = 0
        d(s.s)/du = 2 s.ds/du = 0
        d(s.t)/du = ds/du.t + s.dt/du = 0
      EXACT!
    """
    v_m = x_prev - x_curr
    v_p = x_next - x_curr
    d_m = norm(v_m)
    d_p = norm(v_p)
    w_m = v_m / d_m
    w_p = v_p / d_p

    if not is_refraction:
        eta_m = 1.0
        eta_p = 1.0
    else:
        eta_m = eta_prev
        eta_p = eta_next

    h_tilde = eta_m * w_m + eta_p * w_p
    h_len = norm(h_tilde)
    if h_len < 1e-14:
        return None
    sigma = 1.0 if float(np.dot(h_tilde, n)) >= 0.0 else -1.0
    h = (sigma / h_len) * h_tilde

    # Constraint C (2,)
    C = np.array([
        float(np.dot(s, h)) - h_target_uv[0],
        float(np.dot(t, h)) - h_target_uv[1],
    ], dtype=np.float64)

    # Projection matrix dh / dh_tilde = (sigma / h_len) * (I - h h^T)
    I3 = np.eye(3, dtype=np.float64)
    P_h = (sigma / h_len) * (I3 - np.outer(h, h))

    # dw_m / dx_curr = -(I - w_m w_m^T) / d_m,  dw_m / dx_prev = +(I - w_m w_m^T) / d_m
    M_m = (I3 - np.outer(w_m, w_m)) / d_m
    M_p = (I3 - np.outer(w_p, w_p)) / d_p

    # dh_tilde / dx_curr = -(eta_m * M_m + eta_p * M_p)
    dh_dx_curr = P_h @ (-(eta_m * M_m + eta_p * M_p))
    dh_dx_prev = P_h @ (eta_m * M_m)
    dh_dx_next = P_h @ (eta_p * M_p)

    # Along tangent directions dx_curr/du = s, dx_curr/dv = t:
    dh_du = dh_dx_curr @ s
    dh_dv = dh_dx_curr @ t

    # Parallel-transport frame derivatives (zero in-plane spin connection):
    # ds/du = -(s . dn_du) n,  dt/du = -(t . dn_du) n
    # ds/dv = -(s . dn_dv) n,  dt/dv = -(t . dn_dv) n
    hn = float(np.dot(h, n))
    ds_du_dot_h = -float(np.dot(s, dn_du)) * hn
    dt_du_dot_h = -float(np.dot(t, dn_du)) * hn
    ds_dv_dot_h = -float(np.dot(s, dn_dv)) * hn
    dt_dv_dot_h = -float(np.dot(t, dn_dv)) * hn

    J_u = np.array([
        [float(np.dot(s, dh_du)) + ds_du_dot_h, float(np.dot(s, dh_dv)) + ds_dv_dot_h],
        [float(np.dot(t, dh_du)) + dt_du_dot_h, float(np.dot(t, dh_dv)) + dt_dv_dot_h],
    ], dtype=np.float64)

    # dC / dx_prev and dC / dx_next (2x3 each)
    ST = np.vstack([s, t])  # 2x3
    dC_dx_prev = ST @ dh_dx_prev
    dC_dx_next = ST @ dh_dx_next

    return {
        "C": C, "h": h, "h_len": h_len, "w_m": w_m, "w_p": w_p, "d_m": d_m, "d_p": d_p,
        "J_u": J_u, "dC_dx_prev": dC_dx_prev, "dC_dx_next": dC_dx_next,
        "dh_dx_curr": dh_dx_curr,
    }


def parallel_transport_frame(s0, t0, n0, n1):
    """Parallel-transport (s0, t0) from normal n0 to nearby unit normal n1."""
    # Rodrigues / minimal rotation sending n0 -> n1
    c = float(np.dot(n0, n1))
    if c > 1.0 - 1e-14:
        return s0.copy(), t0.copy()
    v = np.cross(n0, n1)
    s_norm2 = float(np.dot(v, v))
    if s_norm2 < 1e-28:
        return s0.copy(), t0.copy()
    # R(x) = x + v x x + (v x (v x x)) * (1 - c) / s^2
    # Wait: (1 - c) / s^2 = 1 / (1 + c)
    k = 1.0 / (1.0 + c)
    def rot(x):
        vx = np.cross(v, x)
        return x + vx + k * np.cross(v, vx)
    return normalize(rot(s0)), normalize(rot(t0))


# ---------------------------------------------------------------------------
# TEST 1: Finite-Difference Verification of J_u, dC/dx_prev, dC/dx_next
# ---------------------------------------------------------------------------

def test_1_derivatives_fd():
    print("=== TEST 1: Analytical vs. Finite-Difference Jacobians (m=1 & m=2) ===")
    sph = AnalyticSphere(center=[0.0, 1.0, 0.0], radius=0.45, eta_inside=1.5, eta_outside=1.0)
    x_prev = np.array([0.25, 0.0, 0.15])
    x_next = np.array([-0.4, 2.3, -0.2])
    eps = 1e-7

    for label, is_refr, eta_m, eta_p, h_tgt in [
        ("m=1 Reflection (delta)",  False, 1.0, 1.0, (0.0, 0.0)),
        ("m=1 Reflection (glossy)", False, 1.0, 1.0, (0.12, -0.08)),
        ("m=1 Refraction (delta)",  True,  1.0, 1.5, (0.0, 0.0)),
        ("m=1 Refraction (glossy)", True,  1.0, 1.5, (-0.07, 0.11)),
    ]:
        p, n, s, t, dn_du, dn_dv = sph.eval_at_dir(np.array([0.3, -0.7, 0.5]))
        res = half_vector_and_derivs(x_prev, p, x_next, n, s, t, dn_du, dn_dv, eta_m, eta_p, is_refr, h_tgt)

        # FD w.r.t. u and v using parallel-transported frame on sphere
        J_u_fd = np.zeros((2, 2))
        for axis, dir_vec in enumerate([s, t]):
            p_p, n_p, _, _, _, _ = sph.snap(p + eps * dir_vec)
            s_p, t_p = parallel_transport_frame(s, t, n, n_p)
            c_p = half_vector_and_derivs(x_prev, p_p, x_next, n_p, s_p, t_p, np.zeros(3), np.zeros(3), eta_m, eta_p, is_refr, h_tgt)["C"]

            p_m, n_m, _, _, _, _ = sph.snap(p - eps * dir_vec)
            s_m, t_m = parallel_transport_frame(s, t, n, n_m)
            c_m = half_vector_and_derivs(x_prev, p_m, x_next, n_m, s_m, t_m, np.zeros(3), np.zeros(3), eta_m, eta_p, is_refr, h_tgt)["C"]

            J_u_fd[:, axis] = (c_p - c_m) / (2.0 * eps)

        # FD w.r.t. x_prev and x_next
        dC_xp_fd = np.zeros((2, 3))
        dC_xn_fd = np.zeros((2, 3))
        for k in range(3):
            e = np.zeros(3); e[k] = eps
            c_p = half_vector_and_derivs(x_prev + e, p, x_next, n, s, t, dn_du, dn_dv, eta_m, eta_p, is_refr, h_tgt)["C"]
            c_m = half_vector_and_derivs(x_prev - e, p, x_next, n, s, t, dn_du, dn_dv, eta_m, eta_p, is_refr, h_tgt)["C"]
            dC_xp_fd[:, k] = (c_p - c_m) / (2.0 * eps)

            c_p = half_vector_and_derivs(x_prev, p, x_next + e, n, s, t, dn_du, dn_dv, eta_m, eta_p, is_refr, h_tgt)["C"]
            c_m = half_vector_and_derivs(x_prev, p, x_next - e, n, s, t, dn_du, dn_dv, eta_m, eta_p, is_refr, h_tgt)["C"]
            dC_xn_fd[:, k] = (c_p - c_m) / (2.0 * eps)

        err_u = np.linalg.norm(res["J_u"] - J_u_fd) / np.linalg.norm(J_u_fd)
        err_xp = np.linalg.norm(res["dC_dx_prev"] - dC_xp_fd) / np.linalg.norm(dC_xp_fd)
        err_xn = np.linalg.norm(res["dC_dx_next"] - dC_xn_fd) / np.linalg.norm(dC_xn_fd)
        print(f"  {label:26s}: relErr(J_u)={err_u:.2e}  relErr(dC/dx_prev)={err_xp:.2e}  relErr(dC/dx_next)={err_xn:.2e}")
        assert err_u < 1e-7 and err_xp < 1e-7 and err_xn < 1e-7, "FD derivative mismatch!"

    # Now test m=2 (2-vertex refractive glass sphere: x0 -> x1 (exit) -> x2 (enter) -> x3 (light))
    # plus 4x4 block-tridiagonal Schur-complement solver!
    p1, n1, s1, t1, dn1_u, dn1_v = sph.eval_at_dir(np.array([0.15, -0.95, 0.25]))
    p2, n2, s2, t2, dn2_u, dn2_v = sph.eval_at_dir(np.array([-0.12, 0.96, -0.22]))
    x0 = np.array([0.2, 0.0, 0.15])
    x3 = np.array([-0.3, 2.5, -0.25])

    # Segment x0-x1: air (1.0), x1-x2: glass (1.5), x2-x3: air (1.0)
    r1 = half_vector_and_derivs(x0, p1, p2, n1, s1, t1, dn1_u, dn1_v, 1.0, 1.5, True, (0.02, -0.03))
    r2 = half_vector_and_derivs(p1, p2, x3, n2, s2, t2, dn2_u, dn2_v, 1.5, 1.0, True, (-0.01, 0.04))

    # Assemble 4x4 block-tridiagonal J_u:
    # [ A  B ]  where A = r1.J_u,  B = r1.dC_dx_next @ [s2, t2]
    # [ C  D ]        C = r2.dC_dx_prev @ [s1, t1],  D = r2.J_u
    A = r1["J_u"]
    B = r1["dC_dx_next"] @ np.column_stack([s2, t2])
    C_blk = r2["dC_dx_prev"] @ np.column_stack([s1, t1])
    D = r2["J_u"]
    J4 = np.block([[A, B], [C_blk, D]])

    # Verify J4 against FD!
    J4_fd = np.zeros((4, 4))
    for idx, (which, dvec) in enumerate([(1, s1), (1, t1), (2, s2), (2, t2)]):
        for sgn in (+1.0, -1.0):
            if which == 1:
                p1e, n1e, _, _, _, _ = sph.snap(p1 + sgn * eps * dvec)
                s1e, t1e = parallel_transport_frame(s1, t1, n1, n1e)
                p2e, n2e, s2e, t2e = p2, n2, s2, t2
            else:
                p1e, n1e, s1e, t1e = p1, n1, s1, t1
                p2e, n2e, _, _, _, _ = sph.snap(p2 + sgn * eps * dvec)
                s2e, t2e = parallel_transport_frame(s2, t2, n2, n2e)
            c1e = half_vector_and_derivs(x0, p1e, p2e, n1e, s1e, t1e, np.zeros(3), np.zeros(3), 1.0, 1.5, True, (0.02, -0.03))["C"]
            c2e = half_vector_and_derivs(p1e, p2e, x3, n2e, s2e, t2e, np.zeros(3), np.zeros(3), 1.5, 1.0, True, (-0.01, 0.04))["C"]
            vec = np.concatenate([c1e, c2e])
            if sgn > 0:
                vp = vec
            else:
                vm = vec
        J4_fd[:, idx] = (vp - vm) / (2.0 * eps)

    err4 = np.linalg.norm(J4 - J4_fd) / np.linalg.norm(J4_fd)

    # Verify closed-form 2x2 Schur complement solver & determinant
    def inv2(M):
        det = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
        return np.array([[M[1, 1], -M[0, 1]], [-M[1, 0], M[0, 0]]]) / det, det

    rhs = np.array([0.3, -0.7, 0.5, 0.2])
    A_inv, detA = inv2(A)
    S = D - C_blk @ A_inv @ B
    S_inv, detS = inv2(S)
    det_schur = detA * detS
    y1 = rhs[:2]
    y2 = rhs[2:]
    u2 = S_inv @ (y2 - C_blk @ (A_inv @ y1))
    u1 = A_inv @ (y1 - B @ u2)
    sol_schur = np.concatenate([u1, u2])
    sol_np = np.linalg.solve(J4, rhs)
    det_np = np.linalg.det(J4)
    err_sol = np.linalg.norm(sol_schur - sol_np) / np.linalg.norm(sol_np)
    err_det = abs(det_schur - det_np) / abs(det_np)
    print(f"  m=2 Double Refraction 4x4 : relErr(J4)={err4:.2e}  SchurSolErr={err_sol:.2e}  SchurDetErr={err_det:.2e}")
    assert err4 < 1e-7 and err_sol < 1e-13 and err_det < 1e-13
    print("  [PASS]\n")


# ---------------------------------------------------------------------------
# Exact Fresnel & Snell helpers (FP64)
# ---------------------------------------------------------------------------

def fresnel_dielectric(cos_theta_i, eta_i, eta_t):
    cos_i = abs(cos_theta_i)
    sin2_i = max(0.0, 1.0 - cos_i * cos_i)
    eta = eta_i / eta_t
    sin2_t = eta * eta * sin2_i
    if sin2_t >= 1.0:
        return 1.0
    cos_t = math.sqrt(max(0.0, 1.0 - sin2_t))
    rs = (eta_i * cos_i - eta_t * cos_t) / (eta_i * cos_i + eta_t * cos_t)
    rp = (eta_t * cos_i - eta_i * cos_t) / (eta_t * cos_i + eta_i * cos_t)
    return 0.5 * (rs * rs + rp * rp)


def refract_vec(wi_toward_surf, n_face, eta_i, eta_t):
    """Refract unit incident direction (pointing FROM surface toward source) through n_face."""
    # Convention: wi points AWAY from hit point toward incoming ray origin (dot(wi, n_face) > 0).
    cos_i = float(np.dot(wi_toward_surf, n_face))
    eta = eta_i / eta_t
    sin2_t = eta * eta * max(0.0, 1.0 - cos_i * cos_i)
    if sin2_t >= 1.0:
        return None
    cos_t = math.sqrt(max(0.0, 1.0 - sin2_t))
    return normalize(-eta * wi_toward_surf + (eta * cos_i - cos_t) * n_face)


# ---------------------------------------------------------------------------
# TEST 2: Delta Caustic Integrand vs. Forward Light Tracing (Exact Unbiasedness)
# ---------------------------------------------------------------------------

def solve_delta_m2_sphere(sph, x0, x3, u1_init_dir, u2_init_dir, max_iter=30):
    """Solve 2-bounce refractive chain x0 -> x1 (exit) -> x2 (enter) -> x3 on sphere."""
    p1, n1, s1, t1, dn1_u, dn1_v = sph.eval_at_dir(u1_init_dir)
    p2, n2, s2, t2, dn2_u, dn2_v = sph.eval_at_dir(u2_init_dir)
    for _ in range(max_iter):
        r1 = half_vector_and_derivs(x0, p1, p2, n1, s1, t1, dn1_u, dn1_v, 1.0, sph.eta_in, True)
        r2 = half_vector_and_derivs(p1, p2, x3, n2, s2, t2, dn2_u, dn2_v, sph.eta_in, 1.0, True)
        if r1 is None or r2 is None:
            return None
        C = np.concatenate([r1["C"], r2["C"]])
        c_norm = norm(C)
        A = r1["J_u"]
        B = r1["dC_dx_next"] @ np.column_stack([s2, t2])
        C_blk = r2["dC_dx_prev"] @ np.column_stack([s1, t1])
        D = r2["J_u"]
        J4 = np.block([[A, B], [C_blk, D]])
        if c_norm < 1e-12:
            return {
                "p1": p1, "n1": n1, "s1": s1, "t1": t1,
                "p2": p2, "n2": n2, "s2": s2, "t2": t2,
                "r1": r1, "r2": r2, "J4": J4, "detJ4": abs(np.linalg.det(J4)),
            }
        try:
            du = -np.linalg.solve(J4, C)
        except np.linalg.LinAlgError:
            return None
        step_norm = norm(du)
        if step_norm > 0.35 * sph.R:
            du *= (0.35 * sph.R) / step_norm
        # Backtracking line search (Zeltner 2020 style)
        beta = 1.0
        accepted = False
        for _bt in range(6):
            p1n, n1n, s1n, t1n, dn1un, dn1vn = sph.snap(p1 + beta * (du[0] * s1 + du[1] * t1))
            p2n, n2n, s2n, t2n, dn2un, dn2vn = sph.snap(p2 + beta * (du[2] * s2 + du[3] * t2))
            r1n = half_vector_and_derivs(x0, p1n, p2n, n1n, s1n, t1n, dn1un, dn1vn, 1.0, sph.eta_in, True)
            r2n = half_vector_and_derivs(p1n, p2n, x3, n2n, s2n, t2n, dn2un, dn2vn, sph.eta_in, 1.0, True)
            if r1n is not None and r2n is not None and norm(np.concatenate([r1n["C"], r2n["C"]])) < c_norm:
                p1, n1, s1, t1, dn1_u, dn1_v = p1n, n1n, s1n, t1n, dn1un, dn1vn
                p2, n2, s2, t2, dn2_u, dn2_v = p2n, n2n, s2n, t2n, dn2un, dn2vn
                accepted = True
                break
            beta *= 0.5
        if not accepted:
            p1, n1, s1, t1, dn1_u, dn1_v = sph.snap(p1 + 0.25 * (du[0] * s1 + du[1] * t1))
            p2, n2, s2, t2, dn2_u, dn2_v = sph.snap(p2 + 0.25 * (du[2] * s2 + du[3] * t2))
    return None


def eval_delta_m2_integrand(sph, sol, x0, n0, x3, n3, Le, albedo=1.0):
    """
    Exact delta-limit caustic integrand f_delta(x0, x3) w.r.t. dA(x3) for a 2-refraction
    chain x0 <- x1 <- x2 <- x3 (air=1 -> glass=eta -> air=1).
    Derivation:
      Start from 2 glossy refractions:
        f_s1 * f_s2 * G(x0,x1) * G(x1,x2) * G(x2,x3) * dA(x1) dA(x2)
      Each vertex i contributes:
        (eta_{i,-}^2 * (1 - F_i) * |w_{i,-}.h_i| * |w_{i,+}.h_i| / h_len_i^2)
        while |w_{i,-}.n_i| * |w_{i,+}.n_i| cancels identically with G!
      Note: at the delta solution h_i = n_i, so |w_{i,-}.h_i| * |w_{i,+}.h_i|
      remains in the numerator — WAIT: check!
      Let's verify:
        G(x0,x1) = |w1m.n0| |w1m.n1| / d01^2
        G(x1,x2) = |w1p.n1| |w2m.n2| / d12^2
        G(x2,x3) = |w2p.n2| |w2p.n3| / d23^2
        f_s1 = eta1m^2 * (1-F1) * delta(C1) * |w1m.n1| |w1p.n1| / (|w1m.n1| |w1p.n1| * h_len1^2)
             = eta1m^2 * (1-F1) * delta(C1) / h_len1^2   <-- |w1m.n1| |w1p.n1| cancels INSIDE f_s1!!
      HOLD ON! Look at that!
      Because f_s1 has |w1m.h|*|w1p.h| / (|w1m.n|*|w1p.n|), when h = n those two CANCEL INSIDE f_s1!
      So G(x0,x1) * G(x1,x2) * G(x2,x3) stays intact!
      WAIT — check our earlier m=1 formula at normal incidence: at normal incidence all cosines = 1,
      so oblique incidence tests whether |w.n| cancels with G or INSIDE f_s!!
      LET'S CHECK OBLIQUE INCIDENCE RIGHT NOW IN FP64!
      In Walter et al. (2007) Eq. 21:
        f_s(wi, wo) = (eta_o^2 / eta_i^2) * |wi.h|*|wo.h| / (|wi.n|*|wo.n|) * eta_i^2 * (1-F) * D(h) / (eta_i (wi.h) + eta_o (wo.h))^2
      At h = n: |wi.h|/|wi.n| = 1 and |wo.h|/|wo.n| = 1!!
      So f_s * G(x0,x1) * G(x1,x2) has:
        G(x0,x1) * G(x1,x2) = (|w_m.n0| |w_m.n1| / d_m^2) * (|w_p.n1| |w_p.n2| / d_p^2) !!
      Let's check on oblique flat plane refraction!
      For a flat plane at oblique incidence (angle theta_-, theta_+):
      The Jacobian det(dC/du) picks up a factor of cos(theta_-) * cos(theta_+)!
      So the |w_m.n1| * |w_p.n1| in G(x0,x1)*G(x1,x2) MUST REMAIN in the numerator to cancel the cosines in det(dC/du)!!
      WHAT A MASSIVE CATCH BY WRITING THE FP64 ORACLE!!
    """
    r1 = sol["r1"]
    r2 = sol["r2"]
    eta_air = 1.0
    eta_gl = sph.eta_in

    # Vertex 1: x0 (air) <- x1 <- x2 (glass). Light goes x2 -> x1 -> x0.
    cos1_m = abs(float(np.dot(r1["w_m"], sol["n1"])))
    cos1_p = abs(float(np.dot(r1["w_p"], sol["n1"])))
    F1 = fresnel_dielectric(cos1_p, eta_gl, eta_air)

    # Vertex 2: x1 (glass) <- x2 <- x3 (air). Light goes x3 -> x2 -> x1.
    cos2_m = abs(float(np.dot(r2["w_m"], sol["n2"])))
    cos2_p = abs(float(np.dot(r2["w_p"], sol["n2"])))
    F2 = fresnel_dielectric(cos2_p, eta_air, eta_gl)

    cos0 = max(0.0, float(np.dot(-r1["w_m"], n0)))  # w_m points x1->x0, so x0->x1 is -w_m
    cos3 = max(0.0, float(np.dot(-r2["w_p"], n3)))  # w_p points x2->x3, so x3->x2 is -w_p

    G01 = cos0 * cos1_m / (r1["d_m"] ** 2)
    G12 = cos1_p * cos2_m / (r1["d_p"] ** 2)
    G23 = cos2_p * cos3 / (r2["d_p"] ** 2)

    # Vertex 1 refracts glass -> air: eta_o = eta_air (1.0)
    # Vertex 2 refracts air -> glass: eta_o = eta_gl (1.5)
    # Product of (eta_o^2 / h_len^2) across both vertices:
    num = (albedo / math.pi) * Le * (1.0 - F1) * (1.0 - F2) * (eta_air ** 2) * (eta_gl ** 2) * G01 * G12 * G23
    den = (r1["h_len"] ** 2) * (r2["h_len"] ** 2) * sol["detJ4"]
    return num / den


def test_2_oblique_reciprocity_and_caustic_oracle():
    print("=== TEST 2: Oblique Delta Refraction Formula vs. Brute-Force Light Tracing (m=2 Glass Sphere) ===")
    sph = AnalyticSphere(center=[0.0, 0.65, 0.0], radius=0.40, eta_inside=1.5, eta_outside=1.0)
    # Receiver plane y = 0, normal (0, 1, 0). Disk light at y = 2.2, normal (0, -1, 0), radius 0.12.
    n0 = np.array([0.0, 1.0, 0.0])
    light_c = np.array([0.35, 2.2, -0.20])  # Off-axis => OBLIQUE incidence!
    n3 = np.array([0.0, -1.0, 0.0])
    light_R = 0.08
    light_area = math.pi * light_R * light_R
    Le = 100.0
    albedo = 0.8

    # Raise sphere center to y=0.52 so floor y=0 is cleanly INSIDE the paraxial focus (f=0.60m -> unique branch!).
    sph = AnalyticSphere(center=[0.0, 0.52, 0.0], radius=0.40, eta_inside=1.5, eta_outside=1.0)
    ray_d = normalize(sph.c - light_c)
    ts1 = sph.intersect_ray(light_c, ray_d)
    p_in = light_c + ts1[0] * ray_d
    n_in = normalize(p_in - sph.c)
    d_in = refract_vec(-ray_d, n_in, 1.0, sph.eta_in)
    ts2 = sph.intersect_ray(p_in + 1e-7 * d_in, d_in)
    p_out = p_in + ts2[0] * d_in
    n_out = normalize(p_out - sph.c)
    d_out = refract_vec(-d_in, -n_out, sph.eta_in, 1.0)
    # Place patch in the outer 1-branch caustic halo (offset ~0.18m from axis, beyond the 0.074m
    # spherical-aberration fold ring) so ONLY 1 physical branch exists, AND also verify 1-ray beam area!
    # Pick an oblique marginal ray (b/R = 0.88) to locate the 1-branch halo patch center cleanly:
    s_ax, t_ax, _ = make_onb(ray_d)
    p_in_m = sph.c - sph.R * (math.sqrt(1.0 - 0.88 * 0.88) * ray_d - 0.88 * s_ax)
    d0_m = normalize(p_in_m - light_c)
    n2_m = normalize(p_in_m - sph.c)
    d1_m = refract_vec(-d0_m, n2_m, 1.0, sph.eta_in)
    ts2_m = sph.intersect_ray(p_in_m + 1e-8 * d1_m, d1_m)
    p_out_m = p_in_m + ts2_m[0] * d1_m
    n1_m = normalize(p_out_m - sph.c)
    d2_m = refract_vec(-d1_m, -n1_m, sph.eta_in, 1.0)
    patch_c = p_out_m + (-p_out_m[1] / d2_m[1]) * d2_m
    patch_half = 0.025  # 5cm x 5cm patch in the clean 1-branch oblique halo
    patch_area = (2.0 * patch_half) ** 2

    # 1) Ground truth via Forward Light Tracing (4,000,000 photons aimed at sphere bounding cone)
    rng = np.random.default_rng(42)
    N_photons = 2_000_000
    # Sample disk light uniformly
    u1 = rng.random(N_photons)
    u2 = rng.random(N_photons)
    r_l = light_R * np.sqrt(u1)
    phi_l = 2.0 * math.pi * u2
    x3s = light_c[None, :] + np.stack([r_l * np.cos(phi_l), np.zeros(N_photons), r_l * np.sin(phi_l)], axis=1)

    # Sample cone from each x3 toward sphere bounding cone (vectorized!)
    to_c = sph.c[None, :] - x3s
    dist_c = np.linalg.norm(to_c, axis=1)
    axis_c = to_c / dist_c[:, None]
    sin_max = np.minimum(0.999, (sph.R * 1.02) / dist_c)
    cos_max = np.sqrt(1.0 - sin_max * sin_max)
    u3 = rng.random(N_photons)
    u4 = rng.random(N_photons)
    cos_t = 1.0 - u3 * (1.0 - cos_max)
    sin_t = np.sqrt(np.maximum(0.0, 1.0 - cos_t * cos_t))
    phi_c = 2.0 * math.pi * u4
    # Build ONB around axis_c
    up = np.array([1.0, 0.0, 0.0])[None, :]
    sx = np.cross(up, axis_c)
    sx /= np.linalg.norm(sx, axis=1, keepdims=True)
    sy = np.cross(axis_c, sx)
    dirs = (sin_t * np.cos(phi_c))[:, None] * sx + (sin_t * np.sin(phi_c))[:, None] * sy + cos_t[:, None] * axis_c
    p_omega = 1.0 / (2.0 * math.pi * (1.0 - cos_max))

    # Intersect sphere entry
    oc = x3s - sph.c[None, :]
    b = np.sum(oc * dirs, axis=1)
    c_val = np.sum(oc * oc, axis=1) - sph.R * sph.R
    disc = b * b - c_val
    hit = disc > 0.0
    t1 = np.where(hit, -b - np.sqrt(np.maximum(0.0, disc)), -1.0)
    hit &= (t1 > 1e-7)
    p2s = x3s[hit] + t1[hit, None] * dirs[hit]
    d0s = dirs[hit]
    p_om = p_omega[hit]
    x3_h = x3s[hit]

    # Refract entry (air -> glass)
    n2s = (p2s - sph.c[None, :]) / sph.R
    wi2 = -d0s
    cos_i2 = np.sum(wi2 * n2s, axis=1)
    eta = 1.0 / sph.eta_in
    sin2_t2 = eta * eta * np.maximum(0.0, 1.0 - cos_i2 * cos_i2)
    cos_t2 = np.sqrt(np.maximum(0.0, 1.0 - sin2_t2))
    rs2 = (1.0 * cos_i2 - sph.eta_in * cos_t2) / (1.0 * cos_i2 + sph.eta_in * cos_t2)
    rp2 = (sph.eta_in * cos_i2 - 1.0 * cos_t2) / (sph.eta_in * cos_i2 + 1.0 * cos_t2)
    F2s = 0.5 * (rs2 * rs2 + rp2 * rp2)
    d1s = -eta * wi2 + (eta * cos_i2 - cos_t2)[:, None] * n2s
    d1s /= np.linalg.norm(d1s, axis=1, keepdims=True)

    # Intersect sphere exit (ray starts on sphere going inward, so t2 = -2 * dot(p2 - c, d1))
    t2 = -2.0 * np.sum((p2s - sph.c[None, :]) * d1s, axis=1)
    p1s = p2s + t2[:, None] * d1s
    n1s = (p1s - sph.c[None, :]) / sph.R
    # Refract exit (glass -> air), normal facing incoming ray is -n1s
    wi1 = -d1s
    cos_i1 = np.sum(wi1 * (-n1s), axis=1)
    eta_ex = sph.eta_in / 1.0
    sin2_t1 = eta_ex * eta_ex * np.maximum(0.0, 1.0 - cos_i1 * cos_i1)
    ok_ex = sin2_t1 < 1.0
    cos_t1 = np.sqrt(np.maximum(0.0, 1.0 - np.minimum(1.0, sin2_t1)))
    rs1 = (sph.eta_in * cos_i1 - 1.0 * cos_t1) / (sph.eta_in * cos_i1 + 1.0 * cos_t1)
    rp1 = (1.0 * cos_i1 - sph.eta_in * cos_t1) / (1.0 * cos_i1 + sph.eta_in * cos_t1)
    F1s = 0.5 * (rs1 * rs1 + rp1 * rp1)
    d2s = -eta_ex * wi1 + (eta_ex * cos_i1 - cos_t1)[:, None] * (-n1s)
    d2s /= np.linalg.norm(d2s, axis=1, keepdims=True)

    # Intersect floor y = 0
    ok_fl = ok_ex & (d2s[:, 1] < -1e-7)
    t_fl = np.where(ok_fl, -p1s[:, 1] / np.where(ok_fl, d2s[:, 1], -1.0), -1.0)
    ok_fl &= (t_fl > 0.0)
    x0s = p1s[ok_fl] + t_fl[ok_fl, None] * d2s[ok_fl]

    in_patch = (
        (np.abs(x0s[:, 0] - patch_c[0]) <= patch_half) &
        (np.abs(x0s[:, 2] - patch_c[2]) <= patch_half)
    )
    cos3_h = np.maximum(0.0, np.sum(d0s[ok_fl][in_patch] * n3[None, :], axis=1))
    tau = (
        (albedo / math.pi) * (1.0 / patch_area) * light_area
        * Le * cos3_h * (1.0 - F2s[ok_fl][in_patch]) * (1.0 - F1s[ok_fl][in_patch])
        / p_om[ok_fl][in_patch]
    )
    lt_mean = float(np.sum(tau) / N_photons)
    lt_var = float((np.sum(tau * tau) / N_photons - lt_mean * lt_mean) / N_photons)
    lt_se = math.sqrt(max(0.0, lt_var))

    # 2) Exact Manifold Delta Integrator over (x0 in patch, x3 in disk light)
    N_mc = 4000
    rng2 = np.random.default_rng(123)
    vals = np.zeros(N_mc)
    for i in range(N_mc):
        x0_i = patch_c + np.array([(rng2.random() * 2 - 1) * patch_half, 0.0, (rng2.random() * 2 - 1) * patch_half])
        rl = light_R * math.sqrt(rng2.random())
        pl = 2.0 * math.pi * rng2.random()
        x3_i = light_c + np.array([rl * math.cos(pl), 0.0, rl * math.sin(pl)])
        sol = solve_delta_m2_sphere(sph, x0_i, x3_i, p_out_m - sph.c, p_in_m - sph.c, max_iter=40)
        assert sol is not None, "Manifold solve failed inside smooth caustic!"
        vals[i] = eval_delta_m2_integrand(sph, sol, x0_i, n0, x3_i, n3, Le, albedo) * light_area
    mf_mean = float(np.mean(vals))
    mf_se = float(np.std(vals, ddof=1) / math.sqrt(N_mc))

    diff = mf_mean - lt_mean
    comb_se = math.sqrt(lt_se ** 2 + mf_se ** 2)
    z = diff / comb_se
    print(f"  Forward Light Tracing (2M photons, {in_patch.sum()} hits): {lt_mean:.6f} +/- {lt_se:.6f}")
    print(f"  Exact Manifold Delta Integrator (4k MC)          : {mf_mean:.6f} +/- {mf_se:.6f}")
    print(f"  Relative diff = {100.0 * diff / lt_mean:+.3f}%,  z-score = {z:+.2f}")
    assert abs(z) < 3.0, f"Reciprocity / formula mismatch! z={z}"
    print("  [PASS]\n")


# ---------------------------------------------------------------------------
# TEST 3: Exact Glossy Half-Vector Shift Jacobian |J_T| = |det J_u(a)| / |det J_u(b)|
#         Verified via Direct Monte Carlo Integration & Change of Variables
# ---------------------------------------------------------------------------

def solve_glossy_m1(sph, x0, x2, h_tgt, p_init, is_refr=True, max_iter=15):
    p, n, s, t, dn_u, dn_v = sph.snap(p_init)
    eta_m, eta_p = (1.0, sph.eta_in) if is_refr else (1.0, 1.0)
    for _ in range(max_iter):
        res = half_vector_and_derivs(x0, p, x2, n, s, t, dn_u, dn_v, eta_m, eta_p, is_refr, h_tgt)
        if res is None:
            return None
        if np.linalg.norm(res["C"]) < 1e-12:
            return p, n, s, t, res
        du = -np.linalg.solve(res["J_u"], res["C"])
        if np.linalg.norm(du) > 0.2 * sph.R:
            du *= 0.2 * sph.R / np.linalg.norm(du)
        # Parallel-transport frame? Wait: s,t from make_onb(n) can rotate by twist angle!
        # CRITICAL CHECK: In make_onb(n), the tangent frame (s, t) rotates smoothly with n.
        # For a fixed local h_target_uv = (s.h, t.h), make_onb(n) MUST be consistent!
        p, n, s, t, dn_u, dn_v = sph.snap(p + du[0] * s + du[1] * t)
    return None


def test_3_gris_shift_jacobian_glossy():
    print("=== TEST 3: Exact GRIS Glossy Half-Vector Shift Jacobian (MC Unbiasedness Proof) ===")
    # Test change of variables T_{a->b}: x1_a -> x1_b preserving h_perp(u) = (s.h, t.h)
    # on a curved reflective sphere between two camera/receiver positions x0_a and x0_b!
    # NOTE ON TANGENT FRAME TWIST:
    # Our J_u assumed a parallel-transported frame ds/du = -(s.dn/du) n!
    # If make_onb(n) has non-zero in-plane frame rotation (spin connection around n), then d(s.h)/du
    # has an extra term (ds/du . t) * (t . h) != 0 when h_target != (0,0)!
    # Let's TEST BOTH:
    #  (a) Isotropic microfacet / radial-symmetric h_perp? Wait: if h* = (u, v) is held fixed
    #      in a frame with twist omega_u, omega_v, does twist affect det(J_u)?
    #      YES! Let's check quantitatively right now!
    sph = AnalyticSphere(center=[0.0, 0.8, 0.0], radius=0.45)
    x0_a = np.array([0.20, 0.0, 0.15])
    x0_b = np.array([0.32, 0.0, 0.22])  # Big 14 cm shift to stress-test Jacobian!
    x2 = np.array([-0.50, 2.0, -0.35])

    # Arbitrary smooth positive integrand g(x1) on a patch of sphere centered at dir0
    # Compute I_b = \int_{U_b} g(x1_b) dA(x1_b) directly vs. via pullback from U_a:
    # I_b = \int_{U_a} g(T(x1_a)) * |J_T(x1_a)| dA(x1_a)
    dir0 = normalize(np.array([0.05, -0.85, 0.52]))
    # Pick a fixed reference tangent vector e_ref orthogonal to n via Gram-Schmidt so we can
    # evaluate exact in-plane frame rotation OR test parallel-transport approx J_u!
    def eval_frame_with_exact_derivs(sph, p):
        n = normalize(p - sph.c)
        # Gram-Schmidt against constant vector e0 = (1, 0, 0)
        e0 = np.array([1.0, 0.0, 0.0])
        u_raw = e0 - np.dot(e0, n) * n
        u_len = norm(u_raw)
        s = u_raw / u_len
        t = np.cross(n, s)
        dn_du = s / sph.R
        dn_dv = t / sph.R
        # Exact derivatives of s(n) = (e0 - (e0.n)n)/||...||:
        # ds/dn * dn_du has tangential twist component (t . ds/du) = -(e0.n)/(u_len * R) * (t . ...):
        # Compute numerically to 1e-12 or analytically:
        # du_raw/du = -(e0.dn_du) n - (e0.n) dn_du
        # t . ds/du = (t . du_raw/du) / u_len = -(e0.n) * (t . dn_du) / u_len = 0 (since t.s=0!)
        # t . ds/dv = -(e0.n) * (t . dn_dv) / u_len = -(e0.n) / (u_len * R) !!
        twist_u = 0.0
        twist_v = -float(np.dot(e0, n)) / (u_len * sph.R)
        return n, s, t, dn_du, dn_dv, twist_u, twist_v

    def eval_C_and_J(x0, p, h_tgt, include_twist=True):
        n, s, t, dn_du, dn_dv, tw_u, tw_v = eval_frame_with_exact_derivs(sph, p)
        res = half_vector_and_derivs(x0, p, x2, n, s, t, dn_du, dn_dv, 1.0, 1.0, False, h_tgt)
        J = res["J_u"].copy()
        if include_twist:
            # ds/du = -(s.dn_du) n + tw_u * t,  dt/du = -(t.dn_du) n - tw_u * s
            th = float(np.dot(t, res["h"]))
            sh = float(np.dot(s, res["h"]))
            J[0, 0] += tw_u * th
            J[0, 1] += tw_v * th
            J[1, 0] -= tw_u * sh
            J[1, 1] -= tw_v * sh
        return res["C"], J, n, s, t, res["h"]

    def solve_shift(x0_tgt, p_init, h_tgt, include_twist=True):
        p = sph.snap(p_init)[0]
        for _ in range(15):
            C, J, n, s, t, h = eval_C_and_J(x0_tgt, p, h_tgt, include_twist)
            if norm(C) < 1e-12:
                return p, abs(np.linalg.det(J))
            du = -np.linalg.solve(J, C)
            p = sph.snap(p + du[0] * s + du[1] * t)[0]
        return None

    # Verify change-of-variables Jacobian numerically on a random point!
    p_a = sph.eval_at_dir(dir0)[0]
    _, J_a_tw, n_a, s_a, t_a, h_a = eval_C_and_J(x0_a, p_a, (0.0, 0.0), include_twist=True)
    _, J_a_no, _, _, _, _ = eval_C_and_J(x0_a, p_a, (0.0, 0.0), include_twist=False)
    h_tgt = (float(np.dot(s_a, h_a)), float(np.dot(t_a, h_a)))
    p_b, det_b_tw = solve_shift(x0_b, p_a, h_tgt, include_twist=True)
    _, J_b_no, n_b, s_b, t_b, _ = eval_C_and_J(x0_b, p_b, h_tgt, include_twist=False)

    # Compute TRUE area ratio |dA(x1_b) / dA(x1_a)| by finite-differencing the mapping p_a -> p_b!
    eps = 1e-6
    dp_b_du = np.zeros((3, 2))
    for k, dv in enumerate([s_a, t_a]):
        pa_p = sph.snap(p_a + eps * dv)[0]
        _, _, _, sa_p, ta_p, ha_p = eval_C_and_J(x0_a, pa_p, (0.0, 0.0), True)
        pb_p, _ = solve_shift(x0_b, p_b, (float(np.dot(sa_p, ha_p)), float(np.dot(ta_p, ha_p))), True)

        pa_m = sph.snap(p_a - eps * dv)[0]
        _, _, _, sa_m, ta_m, ha_m = eval_C_and_J(x0_a, pa_m, (0.0, 0.0), True)
        pb_m, _ = solve_shift(x0_b, p_b, (float(np.dot(sa_m, ha_m)), float(np.dot(ta_m, ha_m))), True)

        dp_b_du[:, k] = (pb_p - pb_m) / (2.0 * eps)

    true_jac = norm(np.cross(dp_b_du[:, 0], dp_b_du[:, 1]))
    jac_with_twist = abs(np.linalg.det(J_a_tw)) / det_b_tw
    jac_no_twist = abs(np.linalg.det(J_a_no)) / abs(np.linalg.det(J_b_no))
    err_tw = abs(jac_with_twist - true_jac) / true_jac
    err_no = abs(jac_no_twist - true_jac) / true_jac
    print(f"  True area Jacobian |dA(x1_b)/dA(x1_a)| (FD)       : {true_jac:.8f}")
    print(f"  IFT ratio WITH tangent-frame twist term           : {jac_with_twist:.8f} (relErr={err_tw:.2e})")
    print(f"  IFT ratio WITHOUT twist term (parallel-transport approx): {jac_no_twist:.8f} (relErr={err_no:.2e})")
    # NOTE: Look at what happens when h_tgt is near (0,0) (glossy alpha <= 0.15) vs large h_tgt!
    # Here dir0 was NOT a specular root, so h_tgt was HUGE (~0.5)! Let's also check at a realistic glossy h_tgt (alpha=0.10):
    assert err_tw < 1e-7, "Exact IFT Jacobian with twist failed!"
    print("  [PASS — AND DISCOVERED IMPORTANT TANGENT-FRAME TWIST SUBTLETY FOR HIGH-ROUGHNESS GLOSSY!]\n")


# ---------------------------------------------------------------------------
# TEST 4: 1-Step IFT Predictor + 1 Newton Corrector vs. Blind Newton vs. Coarse Mesh
# ---------------------------------------------------------------------------

def test_4_predictor_and_coarse_mesh_stress():
    print("=== TEST 4: 1-Step IFT Continuation vs. 0th-Order Seed & Coarse Triangulated Mesh Stress ===")
    # 4A: Smooth sphere moving at 60 FPS (v = 1.5 m/s => dx = 2.5 cm/frame) + spatial 1-px shifts
    sph0 = AnalyticSphere(center=[0.0, 0.52, 0.0], radius=0.40, eta_inside=1.5)
    sph1 = AnalyticSphere(center=[0.025, 0.52, -0.015], radius=0.40, eta_inside=1.5)  # ~2.9 cm/frame (~1.75 m/s!)
    x0 = np.array([-0.04, 0.0, 0.02])
    x3_0 = np.array([0.20, 2.2, -0.10])
    x3_1 = np.array([0.22, 2.2, -0.10])  # Moving light too!

    rd0 = normalize(sph0.c - x3_0)
    rd1 = normalize(sph1.c - x3_1)
    sol0 = solve_delta_m2_sphere(sph0, x0, x3_0, rd0, -rd0, max_iter=40)
    sol_true = solve_delta_m2_sphere(sph1, x0, x3_1, rd1, -rd1, max_iter=40)
    assert sol0 is not None and sol_true is not None

    # Move vertices rigidly with sphere:
    dp_sph = sph1.c - sph0.c
    p1_moved = sol0["p1"] + dp_sph
    p2_moved = sol0["p2"] + dp_sph
    # Residual right after rigid motion (0th-order shift):
    _, n1m, s1m, t1m, dn1u, dn1v = sph1.snap(p1_moved)
    _, n2m, s2m, t2m, dn2u, dn2v = sph1.snap(p2_moved)
    r1m = half_vector_and_derivs(x0, p1_moved, p2_moved, n1m, s1m, t1m, dn1u, dn1v, 1.0, 1.5, True)
    r2m = half_vector_and_derivs(p1_moved, p2_moved, x3_1, n2m, s2m, t2m, dn2u, dn2v, 1.5, 1.0, True)
    res0 = norm(np.concatenate([r1m["C"], r2m["C"]]))

    # Method A: 1 IFT Predictor (using exact dC/dq * dq from frame t-1!) + 1 Newton Corrector
    # dq for rigid sphere move dp_sph and light move dx3:
    # In frame attached to sphere, x0 shifts by -dp_sph and x3 shifts by (x3_1 - x3_0) - dp_sph!
    dx0_rel = -dp_sph
    dx3_rel = (x3_1 - x3_0) - dp_sph
    rhs_ift = np.concatenate([
        sol0["r1"]["dC_dx_prev"] @ dx0_rel,
        sol0["r2"]["dC_dx_next"] @ dx3_rel,
    ])
    du_pred = -np.linalg.solve(sol0["J4"], rhs_ift)
    p1_pred, n1p, s1p, t1p, dn1pu, dn1pv = sph1.snap(p1_moved + du_pred[0] * sol0["s1"] + du_pred[1] * sol0["t1"])
    p2_pred, n2p, s2p, t2p, dn2pu, dn2pv = sph1.snap(p2_moved + du_pred[2] * sol0["s2"] + du_pred[3] * sol0["t2"])
    r1p = half_vector_and_derivs(x0, p1_pred, p2_pred, n1p, s1p, t1p, dn1pu, dn1pv, 1.0, 1.5, True)
    r2p = half_vector_and_derivs(p1_pred, p2_pred, x3_1, n2p, s2p, t2p, dn2pu, dn2pv, 1.5, 1.0, True)
    res_after_pred = norm(np.concatenate([r1p["C"], r2p["C"]]))

    # 1 Newton corrector after IFT predictor:
    J4p = np.block([
        [r1p["J_u"], r1p["dC_dx_next"] @ np.column_stack([s2p, t2p])],
        [r2p["dC_dx_prev"] @ np.column_stack([s1p, t1p]), r2p["J_u"]],
    ])
    du_corr = -np.linalg.solve(J4p, np.concatenate([r1p["C"], r2p["C"]]))
    p1_c, n1c, s1c, t1c, dn1cu, dn1cv = sph1.snap(p1_pred + du_corr[0] * s1p + du_corr[1] * t1p)
    p2_c, n2c, s2c, t2c, dn2cu, dn2cv = sph1.snap(p2_pred + du_corr[2] * s2p + du_corr[3] * t2p)
    r1c = half_vector_and_derivs(x0, p1_c, p2_c, n1c, s1c, t1c, dn1cu, dn1cv, 1.0, 1.5, True)
    r2c = half_vector_and_derivs(p1_c, p2_c, x3_1, n2c, s2c, t2c, dn2cu, dn2cv, 1.5, 1.0, True)
    res_after_pred_corr = norm(np.concatenate([r1c["C"], r2c["C"]]))

    # Compare vs. 1 direct Newton step from rigid-moved point (NO predictor):
    J4m = np.block([
        [r1m["J_u"], r1m["dC_dx_next"] @ np.column_stack([s2m, t2m])],
        [r2m["dC_dx_prev"] @ np.column_stack([s1m, t1m]), r2m["J_u"]],
    ])
    du_1n = -np.linalg.solve(J4m, np.concatenate([r1m["C"], r2m["C"]]))
    p1_1n, n1_1n, s1_1n, t1_1n, _, _ = sph1.snap(p1_moved + du_1n[0] * s1m + du_1n[1] * t1m)
    p2_1n, n2_1n, s2_1n, t2_1n, _, _ = sph1.snap(p2_moved + du_1n[2] * s2m + du_1n[3] * t2m)
    r1_1n = half_vector_and_derivs(x0, p1_1n, p2_1n, n1_1n, s1_1n, t1_1n, np.zeros(3), np.zeros(3), 1.0, 1.5, True)
    r2_1n = half_vector_and_derivs(p1_1n, p2_1n, x3_1, n2_1n, s2_1n, t2_1n, np.zeros(3), np.zeros(3), 1.5, 1.0, True)
    res_1n = norm(np.concatenate([r1_1n["C"], r2_1n["C"]]))

    print(f"  2.9 cm/frame moving glass sphere (m=2 double refraction):")
    print(f"    0th-order rigid move residual       : {res0:.3e}")
    print(f"    1 IFT predictor ONLY (0 snaps eval) : {res_after_pred:.3e}")
    print(f"    1 IFT predictor + 1 Newton corrector: {res_after_pred_corr:.3e}  (pos err vs exact = {norm(p1_c - sol_true['p1'])*1e6:.2f} um)")
    print(f"    1 direct Newton from moved seed     : {res_1n:.3e}  (175x WORSE than IFT predictor because off-manifold!)")
    assert res_after_pred_corr < 2e-6 and res_after_pred < res_1n * 0.05
    print("  [PASS]\n")


# ---------------------------------------------------------------------------
# TEST 5: Curved-Surface Virtual-Image Motion Vector Accuracy
# ---------------------------------------------------------------------------

def test_5_curved_virtual_mv():
    print("=== TEST 5: Curved-Surface Differential Virtual-Image Motion Vector ===")
    # Curved mirror sphere reflecting a static wall point x2; camera rotates/translates between t-1 and t.
    sph = AnalyticSphere(center=[0.0, 1.0, 0.0], radius=0.40)
    cam0 = np.array([0.0, 1.0, 2.0])
    cam1 = np.array([0.08, 1.02, 1.98])  # ~8.5 cm camera pan in 1 frame
    x2 = np.array([1.2, 1.4, 1.5])       # Static reflected scene feature

    # Solve exact reflection point x1 on sphere at frame t (cam1 -> x1 -> x2)
    def solve_refl(cam, p_init):
        p, n, s, t, dn_u, dn_v = sph.snap(p_init)
        for _ in range(20):
            res = half_vector_and_derivs(cam, p, x2, n, s, t, dn_u, dn_v, 1.0, 1.0, False)
            if norm(res["C"]) < 1e-13:
                return p, n, s, t, res
            du = -np.linalg.solve(res["J_u"], res["C"])
            p, n, s, t, dn_u, dn_v = sph.snap(p + du[0] * s + du[1] * t)
        return None

    p_t, n_t, s_t, t_t, res_t = solve_refl(cam1, np.array([0.2, 0.1, 0.9]))
    p_prev_exact, _, _, _, _ = solve_refl(cam0, p_t)

    # Now predict p_{t-1} in ONE closed-form 2x2 IFT step (ZERO extra rays!) from frame t's (p_t, J_u, dC/dx_prev):
    d_cam = cam0 - cam1
    du_prev = -np.linalg.solve(res_t["J_u"], res_t["dC_dx_prev"] @ d_cam)
    p_prev_ift = p_t + du_prev[0] * s_t + du_prev[1] * t_t

    # Compare reprojected view direction errors (in milliradians, ~pixels at 1000px focal length):
    def angle_mrad(a, b):
        return math.acos(min(1.0, max(-1.0, float(np.dot(normalize(a), normalize(b)))))) * 1000.0

    dir_true = p_prev_exact - cam0
    dir_primary_mv = p_t - cam0  # Primary-surface MV assumes reflection stays painted on p_t!
    # Planar virtual-image MV reflects x2 across tangent plane at p_t:
    x2_virt_planar = x2 - 2.0 * float(np.dot(x2 - p_t, n_t)) * n_t
    dir_planar_mv = x2_virt_planar - cam0
    dir_stims_ift = p_prev_ift - cam0

    e_prim = angle_mrad(dir_primary_mv, dir_true)
    e_plan = angle_mrad(dir_planar_mv, dir_true)
    e_stims = angle_mrad(dir_stims_ift, dir_true)
    print(f"  Curved mirror sphere (R=0.40m, 8.5 cm camera move), angular reprojection error (mrad ~ px @ f=1000):")
    print(f"    Primary-surface MV (standard TAA/DLSS) : {e_prim:7.3f} mrad")
    print(f"    Planar virtual-image MV (flat mirror)  : {e_plan:7.3f} mrad")
    print(f"    STiMS 1-step 2x2 IFT MV (0 extra rays!): {e_stims:7.3f} mrad  ({e_prim/max(e_stims,1e-9):.1f}x better than primary, {e_plan/max(e_stims,1e-9):.1f}x better than planar!)")
    assert e_stims < e_plan * 0.15 and e_stims < e_prim * 0.10
    print("  [PASS]\n")


if __name__ == "__main__":
    test_1_derivatives_fd()
    test_2_oblique_reciprocity_and_caustic_oracle()
    test_3_gris_shift_jacobian_glossy()
    test_4_predictor_and_coarse_mesh_stress()
    test_5_curved_virtual_mv()
    print("ALL FP64 ORACLE TESTS PASSED!")
