"""
Generates publication-quality conceptual and teaser figures for the paper:
  1. figures/fig_overview.svg  — Physically exact 2x2 Old-vs.-Ours schematic:
       Row 1: Caustic Path Reuse (a: Old Zeroth-Order Pin vs. b: Our First-Order Continuation)
       Row 2: Curved Reflection MVs (c: Old Primary-Surface MV vs. d: Our 2x2 IFT Virtual MV)
     All reflection normals, equal/unequal incidence angles, and reflected rays are computed
     analytically from the drawn curve geometry so the physical mistake and fix are visually exact.
  2. figures/fig_teaser.png    — Compact Page-1 visual teaser composited strictly from
     verified Experiment 2 (Brass Ring) and Experiment 6 (Curved Reflectors) outputs.
"""

import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"


def norm2(x, y):
    l = math.hypot(x, y)
    return (x / l, y / l) if l > 1e-12 else (0.0, 0.0)


def reflect2(d_in, n):
    """Reflect unit vector d_in (pointing AWAY from surface) across unit normal n."""
    dot = d_in[0] * n[0] + d_in[1] * n[1]
    return norm2(2.0 * dot * n[0] - d_in[0], 2.0 * dot * n[1] - d_in[1])


def arc_path(cx, cy, r, ang1_deg, ang2_deg):
    """SVG minor-arc between two angles in screen coordinates (+x right, +y down)."""
    diff = (ang2_deg - ang1_deg) % 360.0
    if diff > 180.0:
        ang1_deg, ang2_deg = ang2_deg, ang1_deg
    a1 = math.radians(ang1_deg)
    a2 = math.radians(ang2_deg)
    x1, y1 = cx + r * math.cos(a1), cy + r * math.sin(a1)
    x2, y2 = cx + r * math.cos(a2), cy + r * math.sin(a2)
    return f"M {x1:.1f} {y1:.1f} A {r:.1f} {r:.1f} 0 0 1 {x2:.1f} {y2:.1f}"


def angle_deg(v):
    return math.degrees(math.atan2(v[1], v[0]))


def make_overview_svg():
    # =========================================================================
    # ROW 1: Convex-down curved specular reflector (like curved brass/glass belly)
    # y_curve(u) = 118 - 0.0011 * (u - 210)^2
    # tangent = (1, -2*k*(u-210)), downward normal n = norm(2*k*(u-210), 1)
    # =========================================================================
    k1 = 0.0011
    u1_mid = 210.0
    y1_bot = 118.0
    y_ground = 224.0
    L_loc = (332.0, 204.0)

    def row1_curve_pt(ox, u):
        return (ox + u, y1_bot - k1 * (u - u1_mid) ** 2)

    def row1_normal(u):
        return norm2(2.0 * k1 * (u - u1_mid), 1.0)

    # Source specular vertex x1a at u=216 -> exact reflection to ground x0a
    u_a = 216.0
    pa_loc = (u_a, y1_bot - k1 * (u_a - u1_mid) ** 2)
    na = row1_normal(u_a)
    w_to_L_a = norm2(L_loc[0] - pa_loc[0], L_loc[1] - pa_loc[1])
    w_to_x0a = reflect2(w_to_L_a, na)
    t_a = (y_ground - pa_loc[1]) / w_to_x0a[1]
    x0a_loc = (pa_loc[0] + t_a * w_to_x0a[0], y_ground)

    # Target specular vertex x1b at u=264 -> exact reflection to ground x0b
    u_b = 264.0
    pb_loc = (u_b, y1_bot - k1 * (u_b - u1_mid) ** 2)
    nb = row1_normal(u_b)
    w_to_L_b = norm2(L_loc[0] - pb_loc[0], L_loc[1] - pb_loc[1])
    w_to_x0b = reflect2(w_to_L_b, nb)
    t_b = (y_ground - pb_loc[1]) / w_to_x0b[1]
    x0b_loc = (pb_loc[0] + t_b * w_to_x0b[0], y_ground)

    # Tangent predictor from pa_loc along local tangent (exaggerated slightly off-curve to show snap)
    tang_a = norm2(1.0, -2.0 * k1 * (u_a - u1_mid))
    pred_s = 44.0
    pred_loc = (pa_loc[0] + pred_s * tang_a[0], pa_loc[1] + pred_s * tang_a[1] + 10.0)

    # Discrete mesh polyline along Row 1 curve
    mesh_us = [66, 136, 210, 286, 358]

    def r1_poly(ox):
        pts = [row1_curve_pt(ox, u) for u in mesh_us]
        return " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)

    def r1_smooth(ox):
        pts = [row1_curve_pt(ox, u) for u in range(60, 364, 8)]
        return "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in pts)

    def r1_fill(ox):
        bot = [row1_curve_pt(ox, u) for u in range(60, 364, 8)]
        top = [(x, y - 12.0) for (x, y) in reversed(bot)]
        pts = bot + top
        return "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in pts) + " Z"

    w_x0b_from_pa = norm2(x0b_loc[0] - pa_loc[0], x0b_loc[1] - pa_loc[1])
    ang_na = angle_deg(na)
    ang_L_a = angle_deg(w_to_L_a)
    ang_x0b_a = angle_deg(w_x0b_from_pa)

    ang_nb = angle_deg(nb)
    ang_L_b = angle_deg(w_to_L_b)
    ang_x0b_b = angle_deg(w_to_x0b)

    # =========================================================================
    # ROW 2: Convex-up curved reflector at bottom (peak y=430), Cameras at top-left (y=336),
    # Reflected object x2 at upper-right (360, 322).
    # y_refl(u) = 430 + 0.0015 * (u - 220)^2
    # =========================================================================
    k2 = 0.0015
    u2_mid = 220.0
    y2_top = 430.0
    x2_loc = (360.0, 322.0)
    y_cam = 336.0

    def row2_pt(ox, u):
        return (ox + u, y2_top + k2 * (u - u2_mid) ** 2)

    def row2_normal(u):
        return norm2(2.0 * k2 * (u - u2_mid), -1.0)

    u1_t = 208.0
    p1t_loc = (u1_t, y2_top + k2 * (u1_t - u2_mid) ** 2)
    n1t = row2_normal(u1_t)
    w_p1t_to_x2 = norm2(x2_loc[0] - p1t_loc[0], x2_loc[1] - p1t_loc[1])
    w_p1t_to_camt = reflect2(w_p1t_to_x2, n1t)
    t_camt = (y_cam - p1t_loc[1]) / w_p1t_to_camt[1]
    camt_loc = (p1t_loc[0] + t_camt * w_p1t_to_camt[0], y_cam)

    u1_prev = 252.0
    p1p_loc = (u1_prev, y2_top + k2 * (u1_prev - u2_mid) ** 2)
    n1p = row2_normal(u1_prev)
    w_p1p_to_x2 = norm2(x2_loc[0] - p1p_loc[0], x2_loc[1] - p1p_loc[1])
    w_p1p_to_camp = reflect2(w_p1p_to_x2, n1p)
    t_camp = (y_cam - p1p_loc[1]) / w_p1p_to_camp[1]
    camp_loc = (p1p_loc[0] + t_camp * w_p1p_to_camp[0], y_cam)

    # Old Primary-Surface MV: ray from Cam(t-1) hits pinned x1(t) and reflects to wrong direction!
    w_p1t_to_camp = norm2(camp_loc[0] - p1t_loc[0], camp_loc[1] - p1t_loc[1])
    w_wrong = reflect2(w_p1t_to_camp, n1t)
    t_wrong = (330.0 - p1t_loc[1]) / w_wrong[1]
    wrong_end = (p1t_loc[0] + t_wrong * w_wrong[0], 330.0)

    print(f"Row1: x0a={x0a_loc[0]:.1f}, x0b={x0b_loc[0]:.1f}, pa=({pa_loc[0]:.1f},{pa_loc[1]:.1f}), pb=({pb_loc[0]:.1f},{pb_loc[1]:.1f})")
    print(f"Row2: camt={camt_loc[0]:.1f}, camp={camp_loc[0]:.1f}, wrong={wrong_end[0]:.1f}, x2={x2_loc[0]:.1f}")

    def r2_smooth(ox):
        pts = [row2_pt(ox, u) for u in range(74, 376, 8)]
        return "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in pts)

    def r2_fill(ox):
        top = [row2_pt(ox, u) for u in range(74, 376, 8)]
        bot = [(x, y + 13.0) for (x, y) in reversed(top)]
        pts = top + bot
        return "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in pts) + " Z"

    oxL = 10.0
    oxR = 468.0

    def sh(ox, pt):
        return (ox + pt[0], pt[1])

    L_a, pa_a, x0a_a, x0b_a = sh(oxL, L_loc), sh(oxL, pa_loc), sh(oxL, x0a_loc), sh(oxL, x0b_loc)
    na_tip_a = (pa_a[0] + 40 * na[0], pa_a[1] + 40 * na[1])

    L_b, pa_b, pb_b, pred_b = sh(oxR, L_loc), sh(oxR, pa_loc), sh(oxR, pb_loc), sh(oxR, pred_loc)
    snap_pt_b = row1_curve_pt(oxR, pred_loc[0])
    x0a_b, x0b_b = sh(oxR, x0a_loc), sh(oxR, x0b_loc)
    nb_tip_b = (pb_b[0] + 40 * nb[0], pb_b[1] + 40 * nb[1])

    x2_c, p1t_c, camt_c, camp_c, wrong_c = sh(oxL, x2_loc), sh(oxL, p1t_loc), sh(oxL, camt_loc), sh(oxL, camp_loc), sh(oxL, wrong_end)
    n1t_tip_c = (p1t_c[0] + 28 * n1t[0], p1t_c[1] + 28 * n1t[1])

    x2_d, p1t_d, p1p_d, camt_d, camp_d = sh(oxR, x2_loc), sh(oxR, p1t_loc), sh(oxR, p1p_loc), sh(oxR, camt_loc), sh(oxR, camp_loc)
    n1p_tip_d = (p1p_d[0] + 28 * n1p[0], p1p_d[1] + 28 * n1p[1])

    svg = f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 524" width="920" height="524">
  <defs>
    <marker id="arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#1d4ed8"/>
    </marker>
    <marker id="arr-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#047857"/>
    </marker>
    <marker id="arr-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#dc2626"/>
    </marker>
    <marker id="arr-slate" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b"/>
    </marker>
    <marker id="arr-amber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#b45309"/>
    </marker>
  </defs>

  <!-- ==================== COLUMN HEADERS ==================== -->
  <rect x="10" y="6" width="442" height="28" rx="6" fill="#fef2f2" stroke="#fca5a5" stroke-width="1.2"/>
  <text x="231" y="24" text-anchor="middle" font-family="sans-serif" font-size="11.5" font-weight="bold" fill="#991b1b">&#10007;  Existing Zeroth-Order Baselines (Why They Fail)</text>

  <rect x="468" y="6" width="442" height="28" rx="6" fill="#ecfdf5" stroke="#6ee7b7" stroke-width="1.2"/>
  <text x="689" y="24" text-anchor="middle" font-family="sans-serif" font-size="11.5" font-weight="bold" fill="#065f46">&#10003;  Our First-Order Manifold Continuation (The Fix)</text>

  <!-- ==================== ROW 1 CARDS (CAUSTIC SHIFT) ==================== -->
  <rect x="10" y="42" width="442" height="234" rx="7" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.1"/>
  <rect x="468" y="42" width="442" height="234" rx="7" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.1"/>

  <!-- === PANEL (a): OLD ZEROTH-ORDER RECONNECTION === -->
  <text x="24" y="61" font-family="sans-serif" font-size="11.2" font-weight="bold" fill="#0f172a">(a) Caustics — Zeroth-Order Reconnection Shift (Old)</text>

  <!-- Specular mesh surface -->
  <path d="{r1_fill(oxL)}" fill="#cbd5e1" opacity="0.5"/>
  <path d="{r1_smooth(oxL)}" fill="none" stroke="#94a3b8" stroke-width="1.4" stroke-dasharray="4,3"/>
  <polyline points="{r1_poly(oxL)}" fill="none" stroke="#1e293b" stroke-width="2.1"/>
  <text x="58" y="80" font-family="sans-serif" font-size="9.2" fill="#475569">Curved specular mesh</text>

  <!-- Light L -->
  <circle cx="{L_a[0]:.1f}" cy="{L_a[1]:.1f}" r="9" fill="#fef08a" stroke="#ca8a04" stroke-width="1.6"/>
  <text x="{L_a[0]+13:.1f}" y="{L_a[1]+4:.1f}" font-family="sans-serif" font-size="9.8" font-weight="bold" fill="#1e293b">Light</text>

  <!-- Ground receiver -->
  <line x1="28" y1="{y_ground:.1f}" x2="436" y2="{y_ground:.1f}" stroke="#475569" stroke-width="1.8"/>

  <!-- Source valid path (slate gray) -->
  <line x1="{x0a_a[0]:.1f}" y1="{x0a_a[1]:.1f}" x2="{pa_a[0]:.1f}" y2="{pa_a[1]:.1f}" stroke="#94a3b8" stroke-width="1.6"/>
  <line x1="{pa_a[0]:.1f}" y1="{pa_a[1]:.1f}" x2="{L_a[0]-8:.1f}" y2="{L_a[1]-4:.1f}" stroke="#94a3b8" stroke-width="1.6"/>
  <circle cx="{x0a_a[0]:.1f}" cy="{x0a_a[1]:.1f}" r="4.0" fill="#64748b"/>
  <text x="{x0a_a[0]-26:.1f}" y="{x0a_a[1]+14:.1f}" font-family="sans-serif" font-size="9.3" fill="#475569">Source x&#8320;,a</text>

  <!-- Normal at x1a -->
  <line x1="{pa_a[0]:.1f}" y1="{pa_a[1]:.1f}" x2="{na_tip_a[0]:.1f}" y2="{na_tip_a[1]:.1f}" stroke="#475569" stroke-width="1.3" stroke-dasharray="3,2"/>
  <text x="{na_tip_a[0]-10:.1f}" y="{na_tip_a[1]+10:.1f}" font-family="sans-serif" font-size="9" font-style="italic" fill="#475569">n</text>

  <!-- Shift arrow on ground -->
  <line x1="{x0a_a[0]+6:.1f}" y1="{y_ground:.1f}" x2="{x0b_a[0]-7:.1f}" y2="{y_ground:.1f}" stroke="#475569" stroke-width="1.8" marker-end="url(#arr-slate)"/>
  <text x="{0.5*(x0a_a[0]+x0b_a[0])-7:.1f}" y="{y_ground-6:.1f}" font-family="sans-serif" font-size="9.5" font-weight="bold" fill="#334155">&Delta;q</text>

  <!-- Target pixel x0b -->
  <circle cx="{x0b_a[0]:.1f}" cy="{x0b_a[1]:.1f}" r="4.4" fill="#dc2626"/>
  <text x="{x0b_a[0]-24:.1f}" y="{x0b_a[1]+14:.1f}" font-family="sans-serif" font-size="9.3" font-weight="bold" fill="#b91c1c">Target x&#8320;,b</text>

  <!-- BROKEN pinned path in RED (x0b -> pa -> L) -->
  <line x1="{x0b_a[0]:.1f}" y1="{x0b_a[1]:.1f}" x2="{pa_a[0]:.1f}" y2="{pa_a[1]:.1f}" stroke="#dc2626" stroke-width="2.1" stroke-dasharray="6,3.5"/>
  <line x1="{pa_a[0]:.1f}" y1="{pa_a[1]:.1f}" x2="{L_a[0]-8:.1f}" y2="{L_a[1]-4:.1f}" stroke="#dc2626" stroke-width="2.1" stroke-dasharray="6,3.5"/>

  <!-- Red unequal angle arcs at x1a (both rays are on the RIGHT side of normal n!) -->
  <path d="{arc_path(pa_a[0], pa_a[1], 24.0, ang_na, ang_x0b_a)}" fill="none" stroke="#dc2626" stroke-width="1.9"/>
  <path d="{arc_path(pa_a[0], pa_a[1], 34.0, ang_L_a, ang_na)}" fill="none" stroke="#dc2626" stroke-width="1.9"/>

  <!-- Pinned vertex marker -->
  <circle cx="{pa_a[0]:.1f}" cy="{pa_a[1]:.1f}" r="5.0" fill="#dc2626" stroke="#ffffff" stroke-width="1.2"/>
  <text x="{pa_a[0]-24:.1f}" y="{pa_a[1]-18:.1f}" font-family="sans-serif" font-size="9.6" font-weight="bold" fill="#b91c1c">x&#8321;,a pinned!</text>

  <!-- Explicit red angle mismatch callout in clear open space to the right -->
  <text x="{pa_a[0]+66:.1f}" y="{pa_a[1]+26:.1f}" font-family="sans-serif" font-size="9.8" font-weight="bold" fill="#b91c1c">&#952;&#7522; &ne; &#952;&#7523;</text>
  <text x="{pa_a[0]+66:.1f}" y="{pa_a[1]+38:.1f}" font-family="sans-serif" font-size="8.9" fill="#991b1b">(broken reflection)</text>

  <!-- Bottom red summary strip -->
  <rect x="22" y="248" width="418" height="20" rx="4" fill="#fee2e2" stroke="#fca5a5" stroke-width="0.9"/>
  <text x="32" y="261.5" font-family="sans-serif" font-size="9.2" fill="#7f1d1d"><tspan font-weight="bold">&#10007; Mistake:</tspan> Pinning x&#8321;,a violates reflection / Snell's law &rarr; BSDF drops to 0</text>


  <!-- === PANEL (b): OUR FIRST-ORDER MANIFOLD CONTINUATION === -->
  <text x="482" y="61" font-family="sans-serif" font-size="11.2" font-weight="bold" fill="#0f172a">(b) Caustics — First-Order Manifold Continuation (Ours)</text>

  <!-- Specular mesh surface -->
  <path d="{r1_fill(oxR)}" fill="#cbd5e1" opacity="0.5"/>
  <path d="{r1_smooth(oxR)}" fill="none" stroke="#94a3b8" stroke-width="1.4" stroke-dasharray="4,3"/>
  <polyline points="{r1_poly(oxR)}" fill="none" stroke="#1e293b" stroke-width="2.1"/>

  <!-- Light L -->
  <circle cx="{L_b[0]:.1f}" cy="{L_b[1]:.1f}" r="9" fill="#fef08a" stroke="#ca8a04" stroke-width="1.6"/>
  <text x="{L_b[0]+13:.1f}" y="{L_b[1]+4:.1f}" font-family="sans-serif" font-size="9.8" font-weight="bold" fill="#1e293b">Light</text>

  <!-- Ground receiver -->
  <line x1="486" y1="{y_ground:.1f}" x2="894" y2="{y_ground:.1f}" stroke="#475569" stroke-width="1.8"/>

  <!-- Source valid path (faint slate) -->
  <line x1="{x0a_b[0]:.1f}" y1="{x0a_b[1]:.1f}" x2="{pa_b[0]:.1f}" y2="{pa_b[1]:.1f}" stroke="#cbd5e1" stroke-width="1.4"/>
  <line x1="{pa_b[0]:.1f}" y1="{pa_b[1]:.1f}" x2="{L_b[0]-8:.1f}" y2="{L_b[1]-4:.1f}" stroke="#cbd5e1" stroke-width="1.4"/>
  <circle cx="{x0a_b[0]:.1f}" cy="{x0a_b[1]:.1f}" r="3.8" fill="#94a3b8"/>
  <text x="{x0a_b[0]-26:.1f}" y="{x0a_b[1]+14:.1f}" font-family="sans-serif" font-size="9.3" fill="#64748b">Source x&#8320;,a</text>
  <circle cx="{pa_b[0]:.1f}" cy="{pa_b[1]:.1f}" r="3.8" fill="#64748b"/>
  <text x="{pa_b[0]-24:.1f}" y="{pa_b[1]-17:.1f}" font-family="sans-serif" font-size="9.2" fill="#475569">x&#8321;,a</text>

  <!-- Shift arrow on ground -->
  <line x1="{x0a_b[0]+6:.1f}" y1="{y_ground:.1f}" x2="{x0b_b[0]-7:.1f}" y2="{y_ground:.1f}" stroke="#047857" stroke-width="1.8" marker-end="url(#arr-green)"/>
  <text x="{0.5*(x0a_b[0]+x0b_b[0])-7:.1f}" y="{y_ground-6:.1f}" font-family="sans-serif" font-size="9.5" font-weight="bold" fill="#047857">&Delta;q</text>

  <!-- Step 1: Blue IFT tangent predictor -->
  <line x1="{pa_b[0]+4:.1f}" y1="{pa_b[1]+2:.1f}" x2="{pred_b[0]-4:.1f}" y2="{pred_b[1]-1:.1f}" stroke="#1d4ed8" stroke-width="2.2" marker-end="url(#arr-blue)"/>
  <circle cx="{pred_b[0]:.1f}" cy="{pred_b[1]:.1f}" r="3.1" fill="#1d4ed8"/>
  <text x="{pa_b[0]-88:.1f}" y="{pred_b[1]+16:.1f}" font-family="sans-serif" font-size="9.3" font-weight="bold" fill="#1d4ed8">1. IFT tangent &Delta;u</text>

  <!-- Step 2: Amber masked ray snap up onto mesh -->
  <line x1="{pred_b[0]:.1f}" y1="{pred_b[1]-3:.1f}" x2="{snap_pt_b[0]:.1f}" y2="{snap_pt_b[1]+3:.1f}" stroke="#b45309" stroke-width="2.0" marker-end="url(#arr-amber)"/>
  <text x="{pb_b[0]+14:.1f}" y="{pb_b[1]-28:.1f}" font-family="sans-serif" font-size="9.1" font-weight="bold" fill="#b45309">2. Masked ray snap</text>

  <!-- Normal at converged x1b -->
  <line x1="{pb_b[0]:.1f}" y1="{pb_b[1]:.1f}" x2="{nb_tip_b[0]:.1f}" y2="{nb_tip_b[1]:.1f}" stroke="#047857" stroke-width="1.3" stroke-dasharray="3,2"/>
  <text x="{nb_tip_b[0]-2:.1f}" y="{nb_tip_b[1]+10:.1f}" font-family="sans-serif" font-size="9" font-style="italic" fill="#047857">n</text>

  <!-- Green equal angle arcs at x1b -->
  <path d="{arc_path(pb_b[0], pb_b[1], 24.0, ang_nb, ang_x0b_b)}" fill="none" stroke="#047857" stroke-width="1.9"/>
  <path d="{arc_path(pb_b[0], pb_b[1], 24.0, ang_L_b, ang_nb)}" fill="none" stroke="#047857" stroke-width="1.9"/>

  <!-- VALID shifted path in GREEN -->
  <line x1="{x0b_b[0]:.1f}" y1="{x0b_b[1]:.1f}" x2="{pb_b[0]:.1f}" y2="{pb_b[1]:.1f}" stroke="#047857" stroke-width="2.2"/>
  <line x1="{pb_b[0]:.1f}" y1="{pb_b[1]:.1f}" x2="{L_b[0]-8:.1f}" y2="{L_b[1]-4:.1f}" stroke="#047857" stroke-width="2.2"/>
  <circle cx="{x0b_b[0]:.1f}" cy="{x0b_b[1]:.1f}" r="4.4" fill="#047857"/>
  <text x="{x0b_b[0]-24:.1f}" y="{x0b_b[1]+14:.1f}" font-family="sans-serif" font-size="9.3" font-weight="bold" fill="#047857">Target x&#8320;,b</text>

  <!-- Step 3: Green converged vertex -->
  <circle cx="{pb_b[0]:.1f}" cy="{pb_b[1]:.1f}" r="5.0" fill="#047857" stroke="#ffffff" stroke-width="1.2"/>
  <text x="{pb_b[0]+54:.1f}" y="{pb_b[1]+16:.1f}" font-family="sans-serif" font-size="9.3" font-weight="bold" fill="#047857">3. Newton &rarr; x&#8321;,b</text>
  <text x="{pb_b[0]+54:.1f}" y="{pb_b[1]+28:.1f}" font-family="sans-serif" font-size="9.4" font-weight="bold" fill="#047857">&#952;&#7522; = &#952;&#7523; (valid!)</text>

  <!-- Bottom green summary strip -->
  <rect x="480" y="248" width="418" height="20" rx="4" fill="#d1fae5" stroke="#6ee7b7" stroke-width="0.9"/>
  <text x="490" y="261.5" font-family="sans-serif" font-size="9.2" fill="#064e3b"><tspan font-weight="bold">&#10003; Fix:</tspan> Slides x&#8321; onto valid branch; reverse check T(b&rarr;a) guards caustic folds</text>


  <!-- ==================== ROW 2 CARDS (CURVED MOTION VECTORS) ==================== -->
  <rect x="10" y="284" width="442" height="234" rx="7" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.1"/>
  <rect x="468" y="284" width="442" height="234" rx="7" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.1"/>

  <!-- === PANEL (c): OLD PRIMARY-SURFACE MOTION VECTOR === -->
  <text x="24" y="303" font-family="sans-serif" font-size="11.2" font-weight="bold" fill="#0f172a">(c) Curved Reflections — Primary-Surface MV (Old)</text>

  <!-- Curved reflector body -->
  <path d="{r2_fill(oxL)}" fill="#cbd5e1" opacity="0.55"/>
  <path d="{r2_smooth(oxL)}" fill="none" stroke="#1e293b" stroke-width="2.4"/>
  <text x="308" y="476" font-family="sans-serif" font-size="9.1" fill="#475569">Curved reflector</text>

  <!-- Reflected target object x2 -->
  <circle cx="{x2_c[0]:.1f}" cy="{x2_c[1]:.1f}" r="6.5" fill="#fde047" stroke="#a16207" stroke-width="1.6"/>
  <text x="{x2_c[0]-42:.1f}" y="{x2_c[1]-11:.1f}" font-family="sans-serif" font-size="9.5" font-weight="bold" fill="#1e293b">Reflected x&#8322;</text>

  <!-- Current frame ray Cam(t) -> x1(t) -> x2 (slate gray) -->
  <line x1="{camt_c[0]:.1f}" y1="{camt_c[1]+6:.1f}" x2="{p1t_c[0]:.1f}" y2="{p1t_c[1]:.1f}" stroke="#94a3b8" stroke-width="1.6"/>
  <line x1="{p1t_c[0]:.1f}" y1="{p1t_c[1]:.1f}" x2="{x2_c[0]-6:.1f}" y2="{x2_c[1]+3:.1f}" stroke="#94a3b8" stroke-width="1.6"/>

  <!-- Normal at x1(t) -->
  <line x1="{p1t_c[0]:.1f}" y1="{p1t_c[1]:.1f}" x2="{n1t_tip_c[0]:.1f}" y2="{n1t_tip_c[1]:.1f}" stroke="#64748b" stroke-width="1.1" stroke-dasharray="3,2"/>

  <!-- OLD primary MV: Cam(t-1) looks at PINNED x1(t) and bounces to WRONG direction! -->
  <line x1="{camp_c[0]:.1f}" y1="{camp_c[1]+6:.1f}" x2="{p1t_c[0]:.1f}" y2="{p1t_c[1]:.1f}" stroke="#dc2626" stroke-width="2.0" stroke-dasharray="6,3.5"/>
  <line x1="{p1t_c[0]:.1f}" y1="{p1t_c[1]:.1f}" x2="{wrong_c[0]:.1f}" y2="{wrong_c[1]:.1f}" stroke="#dc2626" stroke-width="2.0" stroke-dasharray="6,3.5" marker-end="url(#arr-red)"/>

  <!-- Red X at wrong reflection landing -->
  <text x="{wrong_c[0]+8:.1f}" y="{wrong_c[1]+10:.1f}" font-family="sans-serif" font-size="9.5" font-weight="bold" fill="#b91c1c">&#10007; Misses x&#8322;!</text>
  <text x="{wrong_c[0]+8:.1f}" y="{wrong_c[1]+22:.1f}" font-family="sans-serif" font-size="8.7" fill="#991b1b">(wrong direction)</text>

  <!-- Pinned surface point x1(t) -->
  <circle cx="{p1t_c[0]:.1f}" cy="{p1t_c[1]:.1f}" r="5.0" fill="#dc2626" stroke="#ffffff" stroke-width="1.2"/>
  <text x="{p1t_c[0]-30:.1f}" y="{p1t_c[1]+25:.1f}" font-family="sans-serif" font-size="9.3" font-weight="bold" fill="#b91c1c">x&#8321;(t) pinned!</text>

  <!-- Cameras at top -->
  <rect x="{camt_c[0]-10:.1f}" y="{camt_c[1]-6:.1f}" width="20" height="12" rx="2" fill="#475569"/>
  <text x="{camt_c[0]-16:.1f}" y="{camt_c[1]-10:.1f}" font-family="sans-serif" font-size="9.2" font-weight="bold" fill="#334155">Cam(t)</text>

  <rect x="{camp_c[0]-10:.1f}" y="{camp_c[1]-6:.1f}" width="20" height="12" rx="2" fill="#dc2626"/>
  <text x="{camp_c[0]-22:.1f}" y="{camp_c[1]-10:.1f}" font-family="sans-serif" font-size="9.2" font-weight="bold" fill="#b91c1c">Cam(t&minus;1)</text>
  <line x1="{camt_c[0]+13:.1f}" y1="{camt_c[1]:.1f}" x2="{camp_c[0]-13:.1f}" y2="{camp_c[1]:.1f}" stroke="#64748b" stroke-width="1.4" marker-end="url(#arr-slate)"/>
  <text x="{0.5*(camt_c[0]+camp_c[0])-7:.1f}" y="{camt_c[1]-6:.1f}" font-family="sans-serif" font-size="9" fill="#475569">&Delta;x&#8320;</text>

  <!-- Bottom red summary strip -->
  <rect x="22" y="488" width="418" height="20" rx="4" fill="#fee2e2" stroke="#fca5a5" stroke-width="0.9"/>
  <text x="32" y="501.5" font-family="sans-serif" font-size="9.2" fill="#7f1d1d"><tspan font-weight="bold">&#10007; Mistake:</tspan> Reprojecting fixed point x&#8321;(t) misses x&#8322; &rarr; smears reflection</text>


  <!-- === PANEL (d): OUR 2x2 IFT CURVED VIRTUAL-IMAGE MV === -->
  <text x="482" y="303" font-family="sans-serif" font-size="11.2" font-weight="bold" fill="#0f172a">(d) Curved Reflections — 2&times;2 IFT Virtual MV (Ours)</text>

  <!-- Curved reflector body -->
  <path d="{r2_fill(oxR)}" fill="#cbd5e1" opacity="0.55"/>
  <path d="{r2_smooth(oxR)}" fill="none" stroke="#1e293b" stroke-width="2.4"/>
  <text x="766" y="476" font-family="sans-serif" font-size="9.1" fill="#475569">Curved reflector</text>

  <!-- Reflected target object x2 -->
  <circle cx="{x2_d[0]:.1f}" cy="{x2_d[1]:.1f}" r="6.5" fill="#fde047" stroke="#047857" stroke-width="2.0"/>
  <text x="{x2_d[0]-58:.1f}" y="{x2_d[1]-11:.1f}" font-family="sans-serif" font-size="9.5" font-weight="bold" fill="#047857">&#10003; Hits x&#8322; accurately</text>

  <!-- Current frame ray (faint slate) -->
  <line x1="{camt_d[0]:.1f}" y1="{camt_d[1]+6:.1f}" x2="{p1t_d[0]:.1f}" y2="{p1t_d[1]:.1f}" stroke="#cbd5e1" stroke-width="1.4"/>
  <line x1="{p1t_d[0]:.1f}" y1="{p1t_d[1]:.1f}" x2="{x2_d[0]-6:.1f}" y2="{x2_d[1]+3:.1f}" stroke="#cbd5e1" stroke-width="1.4"/>
  <circle cx="{p1t_d[0]:.1f}" cy="{p1t_d[1]:.1f}" r="3.8" fill="#64748b"/>
  <text x="{p1t_d[0]-36:.1f}" y="{p1t_d[1]+25:.1f}" font-family="sans-serif" font-size="9.1" fill="#475569">x&#8321;(t)</text>

  <!-- Normal at x1'(t-1) -->
  <line x1="{p1p_d[0]:.1f}" y1="{p1p_d[1]:.1f}" x2="{n1p_tip_d[0]:.1f}" y2="{n1p_tip_d[1]:.1f}" stroke="#047857" stroke-width="1.1" stroke-dasharray="3,2"/>

  <!-- Blue 2x2 IFT slide arrow x1(t) -> x1'(t-1) -->
  <line x1="{p1t_d[0]+5:.1f}" y1="{p1t_d[1]-2:.1f}" x2="{p1p_d[0]-6:.1f}" y2="{p1p_d[1]-2:.1f}" stroke="#1d4ed8" stroke-width="2.4" marker-end="url(#arr-blue)"/>
  <text x="{0.5*(p1t_d[0]+p1p_d[0])-22:.1f}" y="{p1p_d[1]+27:.1f}" font-family="sans-serif" font-size="9.3" font-weight="bold" fill="#1d4ed8">2&times;2 IFT &Delta;u</text>
  <text x="{0.5*(p1t_d[0]+p1p_d[0])-22:.1f}" y="{p1p_d[1]+38:.1f}" font-family="sans-serif" font-size="8.5" fill="#1e40af">(0 extra rays)</text>

  <!-- VALID previous-frame ray Cam(t-1) -> x1'(t-1) -> x2 in GREEN -->
  <line x1="{camp_d[0]:.1f}" y1="{camp_d[1]+6:.1f}" x2="{p1p_d[0]:.1f}" y2="{p1p_d[1]:.1f}" stroke="#047857" stroke-width="2.2"/>
  <line x1="{p1p_d[0]:.1f}" y1="{p1p_d[1]:.1f}" x2="{x2_d[0]-7:.1f}" y2="{x2_d[1]+5:.1f}" stroke="#047857" stroke-width="2.2" marker-end="url(#arr-green)"/>
  <circle cx="{p1p_d[0]:.1f}" cy="{p1p_d[1]:.1f}" r="5.0" fill="#047857" stroke="#ffffff" stroke-width="1.2"/>
  <text x="{p1p_d[0]+14:.1f}" y="{p1p_d[1]+16:.1f}" font-family="sans-serif" font-size="9.3" font-weight="bold" fill="#047857">x&#8321;'(t&minus;1)</text>

  <!-- Cameras at top -->
  <rect x="{camt_d[0]-10:.1f}" y="{camt_d[1]-6:.1f}" width="20" height="12" rx="2" fill="#94a3b8"/>
  <text x="{camt_d[0]-16:.1f}" y="{camt_d[1]-10:.1f}" font-family="sans-serif" font-size="9.2" fill="#64748b">Cam(t)</text>

  <rect x="{camp_d[0]-10:.1f}" y="{camp_d[1]-6:.1f}" width="20" height="12" rx="2" fill="#047857"/>
  <text x="{camp_d[0]-22:.1f}" y="{camp_d[1]-10:.1f}" font-family="sans-serif" font-size="9.2" font-weight="bold" fill="#047857">Cam(t&minus;1)</text>
  <line x1="{camt_d[0]+13:.1f}" y1="{camt_d[1]:.1f}" x2="{camp_d[0]-13:.1f}" y2="{camp_d[1]:.1f}" stroke="#047857" stroke-width="1.4" marker-end="url(#arr-green)"/>
  <text x="{0.5*(camt_d[0]+camp_d[0])-7:.1f}" y="{camt_d[1]-6:.1f}" font-family="sans-serif" font-size="9" fill="#047857">&Delta;x&#8320;</text>

  <!-- Bottom green summary strip -->
  <rect x="480" y="488" width="418" height="20" rx="4" fill="#d1fae5" stroke="#6ee7b7" stroke-width="0.9"/>
  <text x="490" y="501.5" font-family="sans-serif" font-size="9.2" fill="#064e3b"><tspan font-weight="bold">&#10003; Fix:</tspan> Single 2&times;2 IFT solve in rigid SE(3) frame tracks sliding reflection accurately</text>
</svg>
"""
    # Ensure strict XML validity (replace any HTML named entities with numeric references)
    for ent, num in [
        ("&Delta;", "&#x0394;"),
        ("&rarr;", "&#x2192;"),
        ("&minus;", "&#x2212;"),
        ("&ne;", "&#x2260;"),
        ("&times;", "&#x00D7;"),
    ]:
        svg = svg.replace(ent, num)
    out = FIG_DIR / "fig_overview.svg"
    out.write_text(svg.strip(), encoding="utf-8")
    import xml.etree.ElementTree as ET
    ET.parse(out)
    print(f"Wrote {out} ({out.stat().st_size} bytes, strict XML verified)")


def make_teaser_png():
    """Compose a crisp Page-1 teaser banner strictly from existing verified Experiment 2 & 6 figures."""
    mv = Image.open(FIG_DIR / "fig6_mv_visual.png").convert("RGB")
    ring = Image.open(FIG_DIR / "fig1_strip_curved_ring.png").convert("RGB")

    W = 1600
    pad = 16
    hdr_h = 34
    w_inner = W - 2 * pad

    h_ring = int(ring.height * (w_inner / ring.width))
    ring_rs = ring.resize((w_inner, h_ring), Image.Resampling.LANCZOS)

    h_mv = int(mv.height * (w_inner / mv.width))
    mv_rs = mv.resize((w_inner, h_mv), Image.Resampling.LANCZOS)

    H = pad + hdr_h + h_ring + 16 + hdr_h + h_mv + pad
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    try:
        font_b = ImageFont.truetype(r"C:\Windows\Fonts\arialbd.ttf", 21)
        font_s = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 18)
    except Exception:
        font_b = ImageFont.load_default()
        font_s = ImageFont.load_default()

    y = pad
    draw.text((pad, y + 4), "(a) Animated Brass Ring Caustic (1024x1024, 1:1 crop & 4x sRGB error): ", fill=(15, 23, 42), font=font_b)
    draw.text((pad + 735, y + 6), "STiMS resolves the sharp cusp without SPPM blur while conserving flux", fill=(51, 65, 85), font=font_s)
    y += hdr_h
    canvas.paste(ring_rs, (pad, y))
    y += h_ring + 16

    draw.text((pad, y + 4), "(b) Curved Specular Motion Vectors (1280x720, 0-4 px error, 0 extra rays): ", fill=(15, 23, 42), font=font_b)
    draw.text((pad + 748, y + 6), "STiMS 2x2 IFT achieves 0.034 px median vs. 0.953 px for Zeng et al. (28.0x lower)", fill=(51, 65, 85), font=font_s)
    y += hdr_h
    canvas.paste(mv_rs, (pad, y))

    out = FIG_DIR / "fig_teaser.png"
    canvas.save(out, optimize=True)
    print(f"Wrote {out} ({out.stat().st_size / 1024:.1f} KB, {W}x{H})")


if __name__ == "__main__":
    make_overview_svg()
    make_teaser_png()
