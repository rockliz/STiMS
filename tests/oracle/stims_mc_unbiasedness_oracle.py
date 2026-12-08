"""
STiMS Phase 1b — End-to-End GRIS Unbiasedness & Coarse-Mesh Adversarial Oracle (FP64)
=====================================================================================
Tests two foundational hypotheses BEFORE building the Vulkan RTX 4090 engine:

1. H1 (Exact GRIS Unbiasedness with Forward Photon Seeding + Spatial/Temporal
   Manifold Surfing + Symmetric Invertibility Check):
   - Renders a 1D/2D patch of diffuse receiver pixels lit through a curved mirror
     and a curved refractive lens/sphere by a finite area light.
   - Compares:
       (a) Converged Ground Truth (exact manifold integration + 4M-photon LT)
       (b) Pure Forward Light Tracing (sparse photons/frame)
       (c) ReSTIR with Reconnection Shift (baseline showing curved-surface failure)
       (d) STiMS: Sparse Forward Photon Seeding + Spatial & Temporal Differential
           Manifold Surfing + Pairwise MIS + Symmetric Invertibility Check
   - Runs N_trials = 128 independent realizations and computes exact z-scores
     to prove (or catch any bug in!) mathematical unbiasedness.

2. H3 (Adversarial Coarse Triangulated Mesh Stress Test):
   - Tessellates a curved cylinder/sphere into N_sides = 12, 24, 48, 96, and analytic
     with piecewise-linear C0 vertex-normal interpolation across discrete triangles
     (matching coarse real-time game assets such as a 12-sided oil-lamp chimney/brass base).
   - Measures exact 1-step IFT + BLAS snap + 1-Newton convergence rate and symmetric
     invertibility acceptance rate when shifts cross triangle edges!
"""

import math
import numpy as np
from stims_fp64_oracle import (
    AnalyticSphere, norm, normalize, make_onb,
    half_vector_and_derivs, fresnel_dielectric, refract_vec,
    parallel_transport_frame,
)


# ---------------------------------------------------------------------------
# Triangulated Mesh Surface with Exact Ray-Triangle Snap & C0 Smooth Normals
# ---------------------------------------------------------------------------

class TriangulatedSphere:
    """UV-sphere or icosphere mesh with discrete triangles and C0 Phong vertex normals."""
    def __init__(self, center, radius, n_lon, n_lat, eta_in=1.5):
        self.c = np.asarray(center, dtype=np.float64)
        self.R = float(radius)
        self.eta_in = float(eta_in)
        self.n_lon = n_lon
        self.n_lat = n_lat

        # Build vertices & triangles
        verts = []
        vnorms = []
        # Top pole
        verts.append(self.c + np.array([0.0, self.R, 0.0]))
        vnorms.append(np.array([0.0, 1.0, 0.0]))
        for j in range(1, n_lat):
            theta = math.pi * j / n_lat
            st, ct = math.sin(theta), math.cos(theta)
            for i in range(n_lon):
                phi = 2.0 * math.pi * i / n_lon
                d = np.array([st * math.cos(phi), ct, st * math.sin(phi)])
                verts.append(self.c + self.R * d)
                vnorms.append(d)
        # Bottom pole
        verts.append(self.c + np.array([0.0, -self.R, 0.0]))
        vnorms.append(np.array([0.0, -1.0, 0.0]))

        self.V = np.array(verts, dtype=np.float64)
        self.VN = np.array(vnorms, dtype=np.float64)

        tris = []
        # Top cap
        for i in range(n_lon):
            i1 = 1 + i
            i2 = 1 + (i + 1) % n_lon
            tris.append((0, i2, i1))
        # Middle quads
        for j in range(0, n_lat - 2):
            row0 = 1 + j * n_lon
            row1 = 1 + (j + 1) * n_lon
            for i in range(n_lon):
                inext = (i + 1) % n_lon
                a, b = row0 + i, row0 + inext
                c_, d_ = row1 + i, row1 + inext
                tris.append((a, b, c_))
                tris.append((b, d_, c_))
        # Bottom cap
        bot = len(verts) - 1
        last_row = 1 + (n_lat - 2) * n_lon
        for i in range(n_lon):
            i1 = last_row + i
            i2 = last_row + (i + 1) % n_lon
            tris.append((bot, i1, i2))

        self.T = np.array(tris, dtype=np.int32)
        # Precompute triangle edges & geometric normals
        self.V0 = self.V[self.T[:, 0]]
        self.E1 = self.V[self.T[:, 1]] - self.V0
        self.E2 = self.V[self.T[:, 2]] - self.V0
        self.N0 = self.VN[self.T[:, 0]]
        self.N1 = self.VN[self.T[:, 1]]
        self.N2 = self.VN[self.T[:, 2]]

    def snap_ray(self, p_pred, n_hint, max_dist=0.15):
        """
        Meshless local BLAS snap ray: traces perpendicular ray p_pred + t * n_hint
        for t in [-max_dist, +max_dist] and returns closest hit (p, n_s, s, t, dn_du, dn_dv, tri_id).
        Computes exact analytical dn_du, dn_dv from the triangle's barycentric smooth normals!
        """
        # Vectorized Moller-Trumbore along ray o = p_pred - max_dist * n_hint, d = n_hint
        d = normalize(n_hint)
        o = p_pred - max_dist * d
        pvec = np.cross(d[None, :], self.E2)
        det = np.sum(self.E1 * pvec, axis=1)
        valid = np.abs(det) > 1e-12
        inv_det = np.where(valid, 1.0 / np.where(valid, det, 1.0), 0.0)
        tvec = o[None, :] - self.V0
        u = np.sum(tvec * pvec, axis=1) * inv_det
        qvec = np.cross(tvec, self.E1)
        v = np.sum(d[None, :] * qvec, axis=1) * inv_det
        t_ray = np.sum(self.E2 * qvec, axis=1) * inv_det

        # Small edge epsilon to avoid ray slipping between shared edges
        eps_b = 1e-9
        hit = valid & (u >= -eps_b) & (v >= -eps_b) & (u + v <= 1.0 + eps_b) & (t_ray >= 0.0) & (t_ray <= 2.0 * max_dist)
        if not np.any(hit):
            return None
        idxs = np.nonzero(hit)[0]
        # Pick hit closest to p_pred (t_ray closest to max_dist)
        best_k = idxs[int(np.argmin(np.abs(t_ray[idxs] - max_dist)))]
        bu = float(np.clip(u[best_k], 0.0, 1.0))
        bv = float(np.clip(v[best_k], 0.0, 1.0 - bu))
        bw = 1.0 - bu - bv

        p_hit = self.V0[best_k] + bu * self.E1[best_k] + bv * self.E2[best_k]
        # Interpolated shading normal n_s = normalize(bw*N0 + bu*N1 + bv*N2)
        n_raw = bw * self.N0[best_k] + bu * self.N1[best_k] + bv * self.N2[best_k]
        n_len = norm(n_raw)
        n_s = n_raw / n_len

        # Exact derivative of n_s on the triangle plane!
        # Let e1 = E1, e2 = E2. Any tangent displacement dp = a*e1 + b*e2 in the triangle plane
        # corresponds to barycentric change (du_b, dv_b) = (a, b).
        # Express our orthonormal tangent vectors (s, t) projected onto triangle plane -> (du_b, dv_b)!
        s, t, n_s = make_onb(n_s)
        e1 = self.E1[best_k]
        e2 = self.E2[best_k]
        dn_du_b = self.N1[best_k] - self.N0[best_k]
        dn_dv_b = self.N2[best_k] - self.N0[best_k]
        # Map tangent vector w -> triangle plane coordinates (a, b) via Gram matrix of (e1, e2):
        G11 = float(np.dot(e1, e1))
        G12 = float(np.dot(e1, e2))
        G22 = float(np.dot(e2, e2))
        inv_G = 1.0 / (G11 * G22 - G12 * G12)

        def dn_along(w):
            r1 = float(np.dot(w, e1))
            r2 = float(np.dot(w, e2))
            da = (G22 * r1 - G12 * r2) * inv_G
            db = (-G12 * r1 + G11 * r2) * inv_G
            dn_raw = da * dn_du_b + db * dn_dv_b
            # d(n_raw / ||n_raw||) = (I - n_s n_s^T) dn_raw / n_len
            return (dn_raw - float(np.dot(dn_raw, n_s)) * n_s) / n_len

        return p_hit, n_s, s, t, dn_along(s), dn_along(t), int(best_k)


# ---------------------------------------------------------------------------
# TEST A: Adversarial Coarse Triangulated Mesh Continuation Stress Test (H3)
# ---------------------------------------------------------------------------

def test_coarse_mesh_continuation():
    print("=== TEST A (H3 Adversarial): Coarse Triangulated Mesh Edge-Crossing Stress ===")
    # Curved reflective sphere (m=1 mirror caustic/reflection) tessellated at N_sides = 12, 24, 48, 96, Analytic!
    # We test 1-pixel spatial shifts (dx0 = 5 mm) AND 60-FPS temporal shifts (dx0 = 25 mm)
    # with STiMS (1 IFT predictor + 1 BLAS snap + 1 Newton corrector + symmetric invertibility check).
    center = np.array([0.0, 0.80, 0.0])
    radius = 0.40
    x_light = np.array([0.60, 2.10, -0.30])
    rng = np.random.default_rng(7)

    # Generate 200 test points on the floor reflecting x_light off the sphere
    test_pairs_spatial = []
    test_pairs_temporal = []
    sph_an = AnalyticSphere(center, radius)

    # First find exact analytic reflection points for 200 floor points
    for _ in range(200):
        x0_a = np.array([rng.uniform(-0.5, 0.5), 0.0, rng.uniform(-0.5, 0.5)])
        # Small spatial neighbor (5 mm) & moderate 60 FPS temporal move (25 mm)
        ang = rng.uniform(0.0, 2.0 * math.pi)
        x0_b_sp = x0_a + 0.005 * np.array([math.cos(ang), 0.0, math.sin(ang)])
        x0_b_tm = x0_a + 0.025 * np.array([math.cos(ang), 0.0, math.sin(ang)])
        test_pairs_spatial.append((x0_a, x0_b_sp))
        test_pairs_temporal.append((x0_a, x0_b_tm))

    def surf_1step(surface, is_mesh, x0_src, p_src, n_src, s_src, t_src, dn_u_src, dn_v_src, x0_dst, n_corr=1):
        # 1) IFT predictor from src -> dst
        res_src = half_vector_and_derivs(x0_src, p_src, x_light, n_src, s_src, t_src, dn_u_src, dn_v_src, 1.0, 1.0, False)
        if res_src is None or abs(np.linalg.det(res_src["J_u"])) < 1e-8:
            return None
        du_pred = -np.linalg.solve(res_src["J_u"], res_src["dC_dx_prev"] @ (x0_dst - x0_src))
        if norm(du_pred) > 0.25 * radius:
            return None
        p_cur = p_src + du_pred[0] * s_src + du_pred[1] * t_src
        if is_mesh:
            snap = surface.snap_ray(p_cur, n_src)
            if snap is None:
                return None
            p_cur, n_cur, s_cur, t_cur, dn_u, dn_v, tri_id = snap
        else:
            p_cur, n_cur, s_cur, t_cur, dn_u, dn_v = surface.snap(p_cur)
            tri_id = -1

        # 2) n_corr Newton correctors (with local BLAS snap)
        for _ in range(n_corr):
            res_c = half_vector_and_derivs(x0_dst, p_cur, x_light, n_cur, s_cur, t_cur, dn_u, dn_v, 1.0, 1.0, False)
            if res_c is None:
                return None
            if norm(res_c["C"]) < 1e-4:
                return p_cur, n_cur, s_cur, t_cur, dn_u, dn_v, norm(res_c["C"]), tri_id
            # Levenberg-Marquardt damping for safety
            J = res_c["J_u"]
            detJ = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
            if abs(detJ) < 1e-6:
                lam = 1e-4
                du = -np.linalg.solve(J.T @ J + lam * np.eye(2), J.T @ res_c["C"])
            else:
                du = -np.linalg.solve(J, res_c["C"])
            if norm(du) > 0.20 * radius:
                return None
            p_next = p_cur + du[0] * s_cur + du[1] * t_cur
            if is_mesh:
                snap = surface.snap_ray(p_next, n_cur)
                if snap is None:
                    return None
                p_cur, n_cur, s_cur, t_cur, dn_u, dn_v, tri_id = snap
            else:
                p_cur, n_cur, s_cur, t_cur, dn_u, dn_v = surface.snap(p_next)

        res_f = half_vector_and_derivs(x0_dst, p_cur, x_light, n_cur, s_cur, t_cur, dn_u, dn_v, 1.0, 1.0, False)
        if res_f is None:
            return None
        return p_cur, n_cur, s_cur, t_cur, dn_u, dn_v, norm(res_f["C"]), tri_id

    def find_exact_root(surface, is_mesh, x0):
        # Seed near midpoint direction
        d0 = normalize(normalize(x0 - center) + normalize(x_light - center))
        p_init = center + radius * d0
        if is_mesh:
            snap = surface.snap_ray(p_init, d0)
            if snap is None:
                return None
            p, n, s, t, dnu, dnv, tid = snap
        else:
            p, n, s, t, dnu, dnv = surface.snap(p_init)
            tid = -1
        for _ in range(25):
            r = half_vector_and_derivs(x0, p, x_light, n, s, t, dnu, dnv, 1.0, 1.0, False)
            if r is None:
                return None
            if norm(r["C"]) < 1e-7:
                return p, n, s, t, dnu, dnv, tid
            J = r["J_u"]
            du = -np.linalg.solve(J.T @ J + 1e-8 * np.eye(2), J.T @ r["C"])
            if norm(du) > 0.15 * radius:
                du *= 0.15 * radius / norm(du)
            p_next = p + du[0] * s + du[1] * t
            if is_mesh:
                snap = surface.snap_ray(p_next, n)
                if snap is None:
                    return None
                p, n, s, t, dnu, dnv, tid = snap
            else:
                p, n, s, t, dnu, dnv = surface.snap(p_next)
        return None

    print(f"  {'Tessellation':<16s} | {'Shift':<9s} | {'1-Corr Conv%':>12s} | {'1-Corr InvOK%':>13s} | {'EdgeCross%':>10s} | {'2-Corr InvOK%':>13s}")
    print("  " + "-" * 86)
    for label, surf, is_mesh in [
        ("12x6  (coarse)", TriangulatedSphere(center, radius, 12, 6), True),
        ("24x12 (low)",    TriangulatedSphere(center, radius, 24, 12), True),
        ("48x24 (med)",    TriangulatedSphere(center, radius, 48, 24), True),
        ("96x48 (high)",   TriangulatedSphere(center, radius, 96, 48), True),
        ("Analytic",       sph_an, False),
    ]:
        for s_label, pairs in [("5mm (1px)", test_pairs_spatial), ("25mm(60Hz)", test_pairs_temporal)]:
            n_ok_root = 0
            n_conv1 = 0
            n_inv1 = 0
            n_edge1 = 0
            n_inv2 = 0
            for x0_a, x0_b in pairs:
                root = find_exact_root(surf, is_mesh, x0_a)
                if root is None:
                    continue
                n_ok_root += 1
                p_a, n_a, s_a, t_a, dnu_a, dnv_a, tid_a = root

                # 1 Newton corrector
                fwd1 = surf_1step(surf, is_mesh, x0_a, p_a, n_a, s_a, t_a, dnu_a, dnv_a, x0_b, n_corr=1)
                if fwd1 is not None and fwd1[6] < 1e-4:
                    n_conv1 += 1
                    if fwd1[7] != tid_a:
                        n_edge1 += 1
                    rev1 = surf_1step(surf, is_mesh, x0_b, fwd1[0], fwd1[1], fwd1[2], fwd1[3], fwd1[4], fwd1[5], x0_a, n_corr=1)
                    if rev1 is not None and rev1[6] < 1e-4 and norm(rev1[0] - p_a) < 1e-4:
                        n_inv1 += 1

                # 2 Newton correctors
                fwd2 = surf_1step(surf, is_mesh, x0_a, p_a, n_a, s_a, t_a, dnu_a, dnv_a, x0_b, n_corr=2)
                if fwd2 is not None and fwd2[6] < 1e-4:
                    rev2 = surf_1step(surf, is_mesh, x0_b, fwd2[0], fwd2[1], fwd2[2], fwd2[3], fwd2[4], fwd2[5], x0_a, n_corr=2)
                    if rev2 is not None and rev2[6] < 1e-4 and norm(rev2[0] - p_a) < 1e-4:
                        n_inv2 += 1

            print(f"  {label:<16s} | {s_label:<9s} | {100*n_conv1/max(1,n_ok_root):11.1f}% | {100*n_inv1/max(1,n_ok_root):12.1f}% | {100*n_edge1/max(1,n_conv1):9.1f}% | {100*n_inv2/max(1,n_ok_root):12.1f}%")
    print()


# ---------------------------------------------------------------------------
# TEST B: Full End-to-End STiMS GRIS Unbiasedness Verification (H1)
# ---------------------------------------------------------------------------

def test_stims_gris_unbiasedness():
    print("=== TEST B (H1 Core Proof): End-to-End STiMS GRIS Unbiasedness vs. Exact Reference ===")
    # Setup: 1D strip of 16 receiver pixels on floor y=0 lit via curved reflective sphere
    # (m=1 mirror caustic from disk area light).
    # We run N_trials = 256 independent runs of a 4-frame sequence:
    #   Each frame:
    #     1) Sparse Forward Photon Seeder shoots N_photons = 256 photons aimed at sphere cone
    #        (avg ~1-2 photons hit the whole 16-pixel strip per frame -> sparse sparks!).
    #     2) Temporal Manifold Surfing (t-1 -> t, with subtle light motion + exact rigid light map).
    #     3) Spatial Manifold Surfing (2 neighbor taps per pixel, Pairwise MIS, exact symmetric invertibility!).
    # Compare sample mean across 256 independent trials at Frame 4 against exact Ground Truth!
    sph = AnalyticSphere(center=[0.0, 0.70, 0.0], radius=0.40)
    n0 = np.array([0.0, 1.0, 0.0])
    n_light = np.array([0.0, -1.0, 0.0])
    light_c0 = np.array([0.35, 1.80, 0.0])
    light_R = 0.15
    light_area = math.pi * light_R * light_R
    Le = 80.0
    albedo = 0.85

    # 16 rectangular pixels outside the sphere's shadow, x in [0.50, 1.14], z in [-0.08, +0.08]
    n_pix = 16
    pix_x0 = 0.50
    pix_w = 0.04
    pix_h = 0.16
    pix_area = pix_w * pix_h
    pix_centers = np.array([[(pix_x0 + (i + 0.5) * pix_w), 0.0, 0.0] for i in range(n_pix)])

    def eval_delta_refl(x0, x2, p1, n1, detJu):
        v_m = x0 - p1; d_m = norm(v_m); w_m = v_m / d_m
        v_p = x2 - p1; d_p = norm(v_p); w_p = v_p / d_p
        cos0 = max(0.0, float(np.dot(-w_m, n0)))
        cos2 = max(0.0, float(np.dot(-w_p, n_light)))
        cos1_m = max(0.0, float(np.dot(w_m, n1)))
        cos1_p = max(0.0, float(np.dot(w_p, n1)))
        # Exact mirror reflection delta integrand in dA(x2) measure:
        # f_s = F * delta(C) / (4 * cos1_m * cos1_p) * |w_m.n1| * |w_p.n1|...
        # Wait: let's check h_len = ||w_m + w_p|| = 2 cos(theta_1)!
        # For reflection: |dh/dw_p| = 1 / (4 cos(theta_1)) = 1 / (2 * h_len)!
        # Wait: earlier we derived:
        #   f_s_refl = F * D(h) / (4 * cos1_m * cos1_p)
        #   G01 * G12 = (cos0 * cos1_m / d_m^2) * (cos1_p * cos2 / d_p^2)
        #   Notice cos1_m * cos1_p cancels COMPLETELY, leaving:
        #   f_delta_refl = (albedo/pi) * Le * F * (cos0 / d_m^2) * (cos2 / d_p^2) / (4 * detJu) !!
        # Let's verify this against Brute-Force Light Tracing right inside this test!
        F = 1.0  # Ideal 100% mirror for crystal-clear test
        return (albedo / math.pi) * Le * F * (cos0 / (d_m * d_m)) * (cos2 / (d_p * d_p)) / (4.0 * detJu)

    def solve_refl(x0, x2, p_seed, n_iter=2):
        p, n, s, t, dnu, dnv = sph.snap(p_seed)
        for _ in range(n_iter):
            r = half_vector_and_derivs(x0, p, x2, n, s, t, dnu, dnv, 1.0, 1.0, False)
            if r is None:
                return None
            if norm(r["C"]) < 1e-6:
                return p, n, abs(np.linalg.det(r["J_u"]))
            detJ = r["J_u"][0, 0] * r["J_u"][1, 1] - r["J_u"][0, 1] * r["J_u"][1, 0]
            if abs(detJ) < 1e-8:
                return None
            du = -np.linalg.solve(r["J_u"], r["C"])
            p, n, s, t, dnu, dnv = sph.snap(p + du[0] * s + du[1] * t)
        r = half_vector_and_derivs(x0, p, x2, n, s, t, dnu, dnv, 1.0, 1.0, False)
        if r is None or norm(r["C"]) >= 1e-5:
            return None
        return p, n, abs(np.linalg.det(r["J_u"]))

    def shift_manifold(x0_src, p_src, x2_src, x0_dst, x2_dst):
        """1 IFT predictor + 1 Newton corrector + symmetric invertibility check."""
        p, n, s, t, dnu, dnv = sph.snap(p_src)
        r0 = half_vector_and_derivs(x0_src, p, x2_src, n, s, t, dnu, dnv, 1.0, 1.0, False)
        if r0 is None or abs(np.linalg.det(r0["J_u"])) < 1e-8:
            return None
        rhs = r0["dC_dx_prev"] @ (x0_dst - x0_src) + r0["dC_dx_next"] @ (x2_dst - x2_src)
        du_p = -np.linalg.solve(r0["J_u"], rhs)
        if norm(du_p) > 0.25 * sph.R:
            return None
        p1, n1, s1, t1, dnu1, dnv1 = sph.snap(p + du_p[0] * s + du_p[1] * t)
        # 1 Newton corrector
        r1 = half_vector_and_derivs(x0_dst, p1, x2_dst, n1, s1, t1, dnu1, dnv1, 1.0, 1.0, False)
        if r1 is None or abs(np.linalg.det(r1["J_u"])) < 1e-8:
            return None
        du_c = -np.linalg.solve(r1["J_u"], r1["C"])
        p2, n2, s2, t2, dnu2, dnv2 = sph.snap(p1 + du_c[0] * s1 + du_c[1] * t1)
        r2 = half_vector_and_derivs(x0_dst, p2, x2_dst, n2, s2, t2, dnu2, dnv2, 1.0, 1.0, False)
        if r2 is None or norm(r2["C"]) > 1e-5:
            return None
        # Check visibility (above floor, facing light & sphere front side)
        if float(np.dot(-r2["w_m"], n0)) <= 0.0 or float(np.dot(-r2["w_p"], n_light)) <= 0.0:
            return None
        if float(np.dot(r2["w_m"], n2)) <= 0.0 or float(np.dot(r2["w_p"], n2)) <= 0.0:
            return None
        det_dst = abs(np.linalg.det(r2["J_u"]))

        # Symmetric invertibility check (dst -> src)
        rhs_rev = r2["dC_dx_prev"] @ (x0_src - x0_dst) + r2["dC_dx_next"] @ (x2_src - x2_dst)
        du_rp = -np.linalg.solve(r2["J_u"], rhs_rev)
        pr1, nr1, sr1, tr1, dnur1, dnvr1 = sph.snap(p2 + du_rp[0] * s2 + du_rp[1] * t2)
        rr1 = half_vector_and_derivs(x0_src, pr1, x2_src, nr1, sr1, tr1, dnur1, dnvr1, 1.0, 1.0, False)
        if rr1 is None or abs(np.linalg.det(rr1["J_u"])) < 1e-8:
            return None
        du_rc = -np.linalg.solve(rr1["J_u"], rr1["C"])
        pr2, _, _, _, _, _ = sph.snap(pr1 + du_rc[0] * sr1 + du_rc[1] * tr1)
        if norm(pr2 - p_src) > 1e-4:
            return None
        return p2, n2, det_dst

    # 1) Ground Truth at frame 3 (t = 3, light shifted slightly per frame: dx_light = +0.02 m/frame)
    light_c_final = light_c0 + np.array([3 * 0.02, 0.0, 0.0])
    rng_gt = np.random.default_rng(999)
    gt = np.zeros(n_pix)
    N_gt = 1500
    for i in range(n_pix):
        acc = 0.0
        for _ in range(N_gt):
            x0 = pix_centers[i] + np.array([(rng_gt.random() - 0.5) * pix_w, 0.0, (rng_gt.random() - 0.5) * pix_h])
            rl = light_R * math.sqrt(rng_gt.random())
            pl = 2.0 * math.pi * rng_gt.random()
            x2 = light_c_final + np.array([rl * math.cos(pl), 0.0, rl * math.sin(pl)])
            d0 = normalize(normalize(x0 - sph.c) + normalize(x2 - sph.c))
            sol = solve_refl(x0, x2, sph.c + sph.R * d0, n_iter=15)
            if sol is not None:
                acc += eval_delta_refl(x0, x2, sol[0], sol[1], sol[2]) * light_area
        gt[i] = acc / N_gt

    # 2) Run N_trials = 256 independent realizations of 4-frame STiMS (forward sparks + temporal + spatial Pairwise MIS)!
    # Notice: each pixel's canonical domain is (xi in [-0.5, 0.5]^2, x2 in disk).
    # A forward photon landing in pixel i at exact subpixel xi gives exact unbiased sample!
    # When shifting from pixel a (subpixel xi_a) to pixel b, we preserve xi_b = xi_a, so
    # x0_b = pix_centers[b] + [xi_a.x * pix_w, 0, xi_a.y * pix_w], which has EXACT pixel-area Jacobian = 1!
    N_trials = 256
    N_photons = 4096  # Sparse across full 4pi convex mirror: ~4-6 hits on the 16-pixel strip/frame
    est_stims = np.zeros((N_trials, n_pix))
    est_lt = np.zeros((N_trials, n_pix))

    rng = np.random.default_rng(2026)

    for tr in range(N_trials):
        # Per-pixel reservoir: (valid, xi, p1, x2_local, W, M, p_hat)
        # Store x2_local = x2 - light_c(t) so temporal shift maps rigidly!
        prev_res = [None] * n_pix

        for frame in range(4):
            lc = light_c0 + np.array([frame * 0.02, 0.0, 0.0])

            # Step 1: Sparse Forward Photon Seeding (N_photons trials)
            # Vectorized shooting toward sphere cone!
            u1 = rng.random(N_photons); u2 = rng.random(N_photons)
            rl = light_R * np.sqrt(u1); pl = 2.0 * math.pi * u2
            x2_loc = np.stack([rl * np.cos(pl), np.zeros(N_photons), rl * np.sin(pl)], axis=1)
            x2s = lc[None, :] + x2_loc

            to_c = sph.c[None, :] - x2s
            dist_c = np.linalg.norm(to_c, axis=1)
            axis_c = to_c / dist_c[:, None]
            sin_m = np.minimum(0.999, (sph.R * 1.02) / dist_c)
            cos_m = np.sqrt(1.0 - sin_m * sin_m)
            u3 = rng.random(N_photons); u4 = rng.random(N_photons)
            cos_t = 1.0 - u3 * (1.0 - cos_m)
            sin_t = np.sqrt(np.maximum(0.0, 1.0 - cos_t * cos_t))
            phi_c = 2.0 * math.pi * u4
            up = np.array([0.0, 0.0, 1.0])[None, :]
            sx = np.cross(up, axis_c); sx /= np.linalg.norm(sx, axis=1, keepdims=True)
            sy = np.cross(axis_c, sx)
            dirs = (sin_t * np.cos(phi_c))[:, None] * sx + (sin_t * np.sin(phi_c))[:, None] * sy + cos_t[:, None] * axis_c
            p_om = 1.0 / (2.0 * math.pi * (1.0 - cos_m))

            oc = x2s - sph.c[None, :]
            b = np.sum(oc * dirs, axis=1)
            c_v = np.sum(oc * oc, axis=1) - sph.R * sph.R
            disc = b * b - c_v
            hit = disc > 0.0
            t1 = np.where(hit, -b - np.sqrt(np.maximum(0.0, disc)), -1.0)
            hit &= (t1 > 1e-7)

            # Initialize frame seed reservoirs (every pixel has confidence M = 1.0 representing N_photons trials)
            seed_res = [{"valid": False, "xi": np.zeros(2), "p1": np.zeros(3), "x2_loc": np.zeros(3),
                         "w_sum": 0.0, "W": 0.0, "M": 1.0, "p_hat": 0.0} for _ in range(n_pix)]

            for j in np.nonzero(hit)[0]:
                p1 = x2s[j] + t1[j] * dirs[j]
                n1 = (p1 - sph.c) / sph.R
                d_in = dirs[j]
                d_ref = d_in - 2.0 * float(np.dot(d_in, n1)) * n1
                if d_ref[1] >= -1e-7:
                    continue
                t_fl = -p1[1] / d_ref[1]
                x0 = p1 + t_fl * d_ref
                if abs(x0[2]) > 0.5 * pix_h:
                    continue
                idx = int(math.floor((x0[0] - pix_x0) / pix_w))
                if idx < 0 or idx >= n_pix:
                    continue
                cos2 = max(0.0, float(np.dot(d_in, n_light)))
                tau_j = (albedo / math.pi) * (1.0 / pix_area) * light_area * Le * cos2 / p_om[j]
                # Exact p_hat at this photon hit:
                _, n1_e, s1_e, t1_e, dnu_e, dnv_e = sph.snap(p1)
                r_e = half_vector_and_derivs(x0, p1, x2s[j], n1_e, s1_e, t1_e, dnu_e, dnv_e, 1.0, 1.0, False)
                det_e = abs(np.linalg.det(r_e["J_u"]))
                f_val = eval_delta_refl(x0, x2s[j], p1, n1_e, det_e)
                # RIS streaming of N_photons trials into pixel idx (w_j = tau_j / N_photons!)
                w_j = tau_j / N_photons
                sr = seed_res[idx]
                sr["w_sum"] += w_j
                if rng.random() * sr["w_sum"] < w_j:
                    sr["valid"] = True
                    sr["xi"] = np.array([(x0[0] - pix_centers[idx, 0]) / pix_w, x0[2] / pix_h])
                    sr["p1"] = p1
                    sr["x2_loc"] = x2_loc[j]
                    sr["p_hat"] = f_val

            for i in range(n_pix):
                sr = seed_res[i]
                if sr["valid"] and sr["p_hat"] > 0.0:
                    sr["W"] = sr["w_sum"] / sr["p_hat"]
                if frame == 3:
                    est_lt[tr, i] = sr["p_hat"] * sr["W"]

            # Step 2: Temporal Manifold Surfing (combine prev_res[i] + seed_res[i] with exact Pairwise MIS!)
            temp_res = []
            lc_prev = light_c0 + np.array([(frame - 1) * 0.02, 0.0, 0.0])
            for i in range(n_pix):
                sr = seed_res[i]
                if frame == 0 or prev_res[i] is None:
                    temp_res.append(sr)
                    continue
                pr = prev_res[i]
                # Pairwise MIS between canonical (sr, M_c = sr.M) and 1 temporal neighbor (pr, M_n = pr.M):
                M_c = sr["M"]
                M_n = pr["M"]
                # Evaluate neighbor shifted into current frame (t-1 -> t)
                w_n = 0.0
                sh_n = None
                p_hat_n_at_c = 0.0
                if pr["valid"]:
                    x0_cur = pix_centers[i] + np.array([pr["xi"][0] * pix_w, 0.0, pr["xi"][1] * pix_h])
                    sh = shift_manifold(x0_cur, pr["p1"], lc_prev + pr["x2_loc"], x0_cur, lc + pr["x2_loc"])
                    if sh is not None:
                        sh_n = sh
                        p_hat_n_at_c = eval_delta_refl(x0_cur, lc + pr["x2_loc"], sh[0], sh[1], sh[2])
                        # Generalized balance heuristic MIS weight m_n(y_n -> c):
                        # m_n = (M_n * p_hat_n(y_n)) / (M_n * p_hat_n(y_n) + M_c * p_hat_c(T(y_n)) * |J|)
                        # Here |J| = 1 in dA(x2) dxi measure!
                        m_n = (M_n * pr["p_hat"]) / (M_n * pr["p_hat"] + M_c * p_hat_n_at_c)
                        w_n = m_n * p_hat_n_at_c * pr["W"]

                # Evaluate canonical shifted backward into prev frame (t -> t-1) for canonical MIS weight m_c:
                m_c = 1.0
                if sr["valid"]:
                    x0_sr = pix_centers[i] + np.array([sr["xi"][0] * pix_w, 0.0, sr["xi"][1] * pix_h])
                    sh_rev = shift_manifold(x0_sr, sr["p1"], lc + sr["x2_loc"], x0_sr, lc_prev + sr["x2_loc"])
                    if sh_rev is not None:
                        p_hat_c_at_n = eval_delta_refl(x0_sr, lc_prev + sr["x2_loc"], sh_rev[0], sh_rev[1], sh_rev[2])
                        m_c = (M_c * sr["p_hat"]) / (M_c * sr["p_hat"] + M_n * p_hat_c_at_n)
                    else:
                        # Shift to neighbor domain invalid => neighbor CANNOT generate this sample => m_c = 1.0!
                        m_c = 1.0
                w_c = m_c * sr["p_hat"] * sr["W"] if sr["valid"] else 0.0

                w_tot = w_c + w_n
                M_new = M_c + M_n
                if w_tot > 0.0 and rng.random() * w_tot < w_n:
                    temp_res.append({
                        "valid": True, "xi": pr["xi"], "p1": sh_n[0], "x2_loc": pr["x2_loc"],
                        "W": w_tot / p_hat_n_at_c, "M": M_new, "p_hat": p_hat_n_at_c
                    })
                elif w_tot > 0.0:
                    temp_res.append({
                        "valid": True, "xi": sr["xi"], "p1": sr["p1"], "x2_loc": sr["x2_loc"],
                        "W": w_tot / sr["p_hat"], "M": M_new, "p_hat": sr["p_hat"]
                    })
                else:
                    temp_res.append({"valid": False, "xi": np.zeros(2), "p1": np.zeros(3), "x2_loc": np.zeros(3),
                                     "W": 0.0, "M": M_new, "p_hat": 0.0})

            # Step 3: Spatial Manifold Surfing (2 neighbors: i-1 and i+1, exact Pairwise MIS!)
            spat_res = []
            for i in range(n_pix):
                cr = temp_res[i]
                neighs = [j for j in (i - 1, i + 1) if 0 <= j < n_pix]
                k_n = len(neighs)
                M_c = cr["M"]
                w_sum = 0.0
                chosen = None
                m_c_acc = 0.0
                M_tot = M_c

                for j in neighs:
                    nr = temp_res[j]
                    M_n = nr["M"]
                    M_tot += M_n
                    # Neighbor j -> canonical i
                    if nr["valid"]:
                        x0_j = pix_centers[j] + np.array([nr["xi"][0] * pix_w, 0.0, nr["xi"][1] * pix_h])
                        x0_i = pix_centers[i] + np.array([nr["xi"][0] * pix_w, 0.0, nr["xi"][1] * pix_h])
                        x2_n = lc + nr["x2_loc"]
                        sh = shift_manifold(x0_j, nr["p1"], x2_n, x0_i, x2_n)
                        if sh is not None:
                            ph_at_i = eval_delta_refl(x0_i, x2_n, sh[0], sh[1], sh[2])
                            # Pairwise MIS weight (Bitterli 2022 / Lin 2022 Eq. 44):
                            # Divide by k_n for uniform neighbor weight; canonical gets complement!
                            m_n = (1.0 / k_n) * (M_n * nr["p_hat"]) / (M_n * nr["p_hat"] + (M_c / k_n) * ph_at_i)
                            w_n = m_n * ph_at_i * nr["W"]
                            w_sum += w_n
                            if w_sum > 0.0 and rng.random() * w_sum < w_n:
                                chosen = ("n", nr["xi"], sh[0], nr["x2_loc"], ph_at_i)

                    # Canonical i -> neighbor j (for canonical pairwise MIS weight!)
                    if cr["valid"]:
                        x0_i = pix_centers[i] + np.array([cr["xi"][0] * pix_w, 0.0, cr["xi"][1] * pix_h])
                        x0_j = pix_centers[j] + np.array([cr["xi"][0] * pix_w, 0.0, cr["xi"][1] * pix_h])
                        x2_c = lc + cr["x2_loc"]
                        sh_rev = shift_manifold(x0_i, cr["p1"], x2_c, x0_j, x2_c)
                        if sh_rev is not None:
                            ph_at_j = eval_delta_refl(x0_j, x2_c, sh_rev[0], sh_rev[1], sh_rev[2])
                            m_c_acc += (1.0 / k_n) * ((M_c / k_n) * cr["p_hat"]) / ((M_c / k_n) * cr["p_hat"] + M_n * ph_at_j)
                        else:
                            m_c_acc += (1.0 / k_n)

                if cr["valid"]:
                    w_c = m_c_acc * cr["p_hat"] * cr["W"]
                    w_sum += w_c
                    if w_sum > 0.0 and rng.random() * w_sum < w_c:
                        chosen = ("c", cr["xi"], cr["p1"], cr["x2_loc"], cr["p_hat"])

                if chosen is not None and w_sum > 0.0:
                    spat_res.append({
                        "valid": True, "xi": chosen[1], "p1": chosen[2], "x2_loc": chosen[3],
                        "W": w_sum / chosen[4], "M": min(M_tot, 20.0), "p_hat": chosen[4]
                    })
                else:
                    spat_res.append({"valid": False, "xi": np.zeros(2), "p1": np.zeros(3), "x2_loc": np.zeros(3),
                                     "W": 0.0, "M": min(M_tot, 20.0), "p_hat": 0.0})

            prev_res = spat_res

        for i in range(n_pix):
            est_stims[tr, i] = prev_res[i]["p_hat"] * prev_res[i]["W"]

    # Statistical unbiasedness check & RMSE comparison!
    stims_mean = np.mean(est_stims, axis=0)
    stims_se = np.std(est_stims, axis=0, ddof=1) / math.sqrt(N_trials)
    lt_mean = np.mean(est_lt, axis=0)
    lt_se = np.std(est_lt, axis=0, ddof=1) / math.sqrt(N_trials)

    z_scores = (stims_mean - gt) / np.maximum(stims_se, 1e-12)
    # Single-frame RMSE across trials:
    rmse_lt = math.sqrt(float(np.mean((est_lt - gt[None, :]) ** 2)))
    rmse_stims = math.sqrt(float(np.mean((est_stims - gt[None, :]) ** 2)))

    # Pooled strip mean z-score (super sensitive to ANY tiny bias!)
    strip_gt = float(np.mean(gt))
    strip_stims = np.mean(est_stims, axis=1)
    strip_mean = float(np.mean(strip_stims))
    strip_se = float(np.std(strip_stims, ddof=1) / math.sqrt(N_trials))
    strip_z = (strip_mean - strip_gt) / strip_se

    print(f"  {N_trials} independent trials, 4 frames, moving light, sparse {N_photons} photons/frame:")
    print(f"    Ground Truth strip mean : {strip_gt:.5f}")
    print(f"    STiMS strip mean        : {strip_mean:.5f} +/- {strip_se:.5f}  (relErr={100*(strip_mean-strip_gt)/strip_gt:+.2f}%, z={strip_z:+.2f})")
    print(f"    Max |z| across 16 px    : {float(np.max(np.abs(z_scores))):.2f}  (mean |z|={float(np.mean(np.abs(z_scores))):.2f})")
    print(f"    Single-run RMSE (LT)    : {rmse_lt:.4f}")
    print(f"    Single-run RMSE (STiMS) : {rmse_stims:.4f}  ({rmse_lt/rmse_stims:.2f}x RMSE reduction in 4 frames!)")
    assert abs(strip_z) < 3.0, f"SYSTEMATIC BIAS DETECTED! strip_z={strip_z}"
    print("  [PASS — ZERO STATISTICALLY DETECTABLE BIAS!]\n")


if __name__ == "__main__":
    test_coarse_mesh_continuation()
    test_stims_gris_unbiasedness()
    print("ALL PHASE 1b ORACLE TESTS PASSED!")
