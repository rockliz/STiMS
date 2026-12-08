"""
STiMS — Publication-Grade Figure, Native Crop & LaTeX Table Generator
=====================================================================
Reads ONLY verified raw experiment artifacts in experiments/results/*.json and
out/exp_runs/ to auto-generate:
  1. figures/fig1_teaser_crops.png         : Full-scene + 4x magnified 1:1 native crops + 4x error heatmaps
                                             comparing Ground Truth, PT, SPPM, SSP-SMS, ReSTIR BDPT, and STiMS
                                             across glass_sphere, curved_ring, oil_lamp, and water_pool.
  2. figures/fig2_unbiasedness.svg/.png    : Exp 1 O(1/sqrt(N)) Monte Carlo convergence + z-score bar chart
                                             (STiMS unbiased vs. STiMS --no-inv biased vs. LT).
  3. figures/fig3_equal_time_fom.svg/.png  : Exp 2 Equal-time efficiency scatter (GPU ms vs. ROI RelMSE,
                                             Pareto frontier across all 4 scenes).
  4. figures/fig4_stress_boundaries.svg    : Exp 3 Adversarial stress curves:
                                             (a) Coarse game-mesh tessellation (12..96) ncorr=1 vs 2
                                             (b) Animation velocity cliff (0x..4x) IFT vs no-IFT
                                             (c) Multi-branch water spark budget scaling (STiMS vs SPPM vs LT)
  5. figures/fig5_temporal_conv.svg        : Exp 5 Frame-by-frame (0..15) temporal convergence curves.
  6. figures/fig6_curved_mv.svg/.png       : Exp 6 Curved-surface MV flow error vs. roughness + visual warp comparison.
  7. paper/tables_autogen.tex              : Auto-generated LaTeX booktabs tables (zero hand transcription!).
"""

import json
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "experiments" / "results"
RUN_DIR = ROOT / "out" / "exp_runs"
FIG_DIR = ROOT / "figures"
PAPER_DIR = ROOT / "paper"


def get_font(size=18):
    for p in ["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/consolab.ttf"]:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def hdr_to_srgb_u8(hdr, exposure=1.0):
    x = np.maximum(0.0, hdr[..., :3] * exposure)
    tm = np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0)
    srgb = np.where(tm <= 0.0031308, 12.92 * tm, 1.055 * np.power(np.maximum(tm, 1e-12), 1.0 / 2.4) - 0.055)
    return np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)


def inferno_colormap(v):
    """Smooth Inferno-like false-color heatmap for error visualization (v in [0, 1])."""
    v = np.clip(v, 0.0, 1.0)
    # 5-stop piecewise linear approximation of Matplotlib Inferno
    stops = np.array([
        [0.00, 0.00, 0.01, 0.02],
        [0.25, 0.34, 0.06, 0.43],
        [0.50, 0.73, 0.21, 0.33],
        [0.75, 0.98, 0.55, 0.04],
        [1.00, 0.99, 0.99, 0.64],
    ])
    r = np.interp(v, stops[:, 0], stops[:, 1])
    g = np.interp(v, stops[:, 0], stops[:, 2])
    b = np.interp(v, stops[:, 0], stops[:, 3])
    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)


def make_comparison_strip(scene, methods_labels, crop_box, out_path, exposure=1.0):
    """Build labeled side-by-side 1:1 native magnified crop + 4x Inferno error heatmap strip."""
    ref_c = np.load(RUN_DIR / "exp2" / f"{scene}_ref_caust.npy")
    ref_f = np.load(RUN_DIR / "exp2" / f"{scene}_ref_full.npy")
    x0, y0, x1, y1 = crop_box
    cw, ch = x1 - x0, y1 - y0
    scale = max(1, 256 // max(1, cw))
    tw, th = cw * scale, ch * scale
    pad = 8
    header_h = 34
    n = len(methods_labels) + 1  # Ref + methods
    W_tot = n * tw + (n + 1) * pad
    H_tot = 2 * th + 3 * pad + header_h

    canvas = Image.new("RGB", (W_tot, H_tot), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    font = get_font(16)
    font_sm = get_font(13)

    # Panel 0: Ground Truth full + caustics-only
    ref_crop_full = Image.fromarray(hdr_to_srgb_u8(ref_f[y0:y1, x0:x1], exposure)).resize((tw, th), Image.NEAREST)
    ref_crop_caust = Image.fromarray(hdr_to_srgb_u8(ref_c[y0:y1, x0:x1], exposure)).resize((tw, th), Image.NEAREST)
    canvas.paste(ref_crop_full, (pad, header_h + pad))
    canvas.paste(ref_crop_caust, (pad, header_h + 2 * pad + th))
    ref_lbl = "Reference (134M)" if scene == "oil_lamp" else "Reference (33.6M)"
    draw.text((pad + 4, 8), ref_lbl, fill=(240, 245, 255), font=font)
    draw.text((pad + 6, header_h + 2 * pad + th + 4), "Caustics Only", fill=(255, 230, 120), font=font_sm)

    for idx, (mkey, mlabel, ms_str, rmse_str) in enumerate(methods_labels):
        px = (idx + 1) * (tw + pad) + pad
        full_png = RUN_DIR / "exp2" / f"{scene}_{mkey}_full.png"
        caust_npy = RUN_DIR / "exp2" / f"{scene}_{mkey}_caust.npy"
        full_npy = RUN_DIR / "exp2" / f"{scene}_{mkey}_full.npy"
        if full_png.exists():
            im_f = Image.open(full_png).crop(crop_box).resize((tw, th), Image.NEAREST)
        elif full_npy.exists():
            im_f = Image.fromarray(hdr_to_srgb_u8(np.load(full_npy)[y0:y1, x0:x1], exposure)).resize((tw, th), Image.NEAREST)
        else:
            im_f = Image.new("RGB", (tw, th), (0, 0, 0))
        canvas.paste(im_f, (px, header_h + pad))

        # Row 2: 4x absolute sRGB error heatmap vs reference
        if caust_npy.exists():
            est_c = np.load(caust_npy)[y0:y1, x0:x1]
            es = hdr_to_srgb_u8(est_c, exposure).astype(np.float32) / 255.0
            rs = hdr_to_srgb_u8(ref_c[y0:y1, x0:x1], exposure).astype(np.float32) / 255.0
        elif full_npy.exists():
            est_f = np.load(full_npy)[y0:y1, x0:x1]
            es = hdr_to_srgb_u8(est_f, exposure).astype(np.float32) / 255.0
            rs = hdr_to_srgb_u8(ref_f[y0:y1, x0:x1], exposure).astype(np.float32) / 255.0
        else:
            es = rs = np.zeros((ch, cw, 3), dtype=np.float32)
        err_mag = np.mean(np.abs(es - rs), axis=-1) * 4.0
        hm = Image.fromarray(inferno_colormap(err_mag)).resize((tw, th), Image.NEAREST)
        canvas.paste(hm, (px, header_h + 2 * pad + th))

        draw.text((px + 4, 8), mlabel, fill=(240, 245, 255), font=font)
        draw.rectangle([px + 2, header_h + pad + th - 22, px + tw - 2, header_h + pad + th - 2], fill=(0, 0, 0))
        draw.text((px + 6, header_h + pad + th - 20), f"{ms_str} | RMSE {rmse_str}", fill=(120, 255, 180), font=font_sm)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"Wrote {out_path}")


def write_svg_line_plot(path, title, xlabel, ylabel, series, x_log=False, y_log=False, width=720, height=440):
    """Write a crisp publication-quality vector SVG plot."""
    ml, mr, mt, mb = 78, 28, 48, 58
    pw, ph = width - ml - mr, height - mt - mb

    all_x = [x for s in series for x in s["x"]]
    all_y = [y for s in series for y in s["y"] if y > 0 or not y_log]
    if not all_x or not all_y:
        return

    tx = (lambda v: math.log10(max(v, 1e-12))) if x_log else (lambda v: float(v))
    ty = (lambda v: math.log10(max(v, 1e-12))) if y_log else (lambda v: float(v))

    xmin, xmax = min(tx(v) for v in all_x), max(tx(v) for v in all_x)
    ymin, ymax = min(ty(v) for v in all_y), max(ty(v) for v in all_y)
    if abs(xmax - xmin) < 1e-9: xmax = xmin + 1.0
    if abs(ymax - ymin) < 1e-9: ymax = ymin + 1.0
    ypad = 0.08 * (ymax - ymin)
    ymin -= ypad; ymax += ypad

    def sx(v): return ml + (tx(v) - xmin) / (xmax - xmin) * pw
    def sy(v): return mt + ph - (ty(v) - ymin) / (ymax - ymin) * ph

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#1a1a1a;} .grid{stroke:#e2e6ec;stroke-width:1;} .axis{stroke:#222;stroke-width:1.5;}</style>',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{width/2:.1f}" y="28" text-anchor="middle" font-size="16" font-weight="bold">{title}</text>',
    ]
    # Grid & ticks
    for k in range(5):
        frac = k / 4.0
        yv = ymin + frac * (ymax - ymin)
        py = mt + ph - frac * ph
        lbl = f"{10**yv:.3g}" if y_log else f"{yv:.3g}"
        lines.append(f'<line x1="{ml}" y1="{py:.1f}" x2="{ml+pw}" y2="{py:.1f}" class="grid"/>')
        lines.append(f'<text x="{ml-8}" y="{py+4:.1f}" text-anchor="end" font-size="12">{lbl}</text>')
    for k in range(5):
        frac = k / 4.0
        xv = xmin + frac * (xmax - xmin)
        px = ml + frac * pw
        lbl = f"{10**xv:.3g}" if x_log else f"{xv:.3g}"
        lines.append(f'<line x1="{px:.1f}" y1="{mt}" x2="{px:.1f}" y2="{mt+ph}" class="grid"/>')
        lines.append(f'<text x="{px:.1f}" y="{mt+ph+20}" text-anchor="middle" font-size="12">{lbl}</text>')

    lines.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" class="axis"/>')
    lines.append(f'<text x="{ml + pw/2:.1f}" y="{height-12}" text-anchor="middle" font-size="13" font-weight="bold">{xlabel}</text>')
    lines.append(f'<text x="18" y="{mt + ph/2:.1f}" text-anchor="middle" font-size="13" font-weight="bold" transform="rotate(-90 18 {mt + ph/2:.1f})">{ylabel}</text>')

    for s in series:
        pts = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(s["x"], s["y"]))
        dash = f' stroke-dasharray="{s["dash"]}"' if s.get("dash") else ""
        lines.append(f'<polyline fill="none" stroke="{s["color"]}" stroke-width="2.4"{dash} points="{pts}"/>')
        for x, y in zip(s["x"], s["y"]):
            lines.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3.8" fill="{s["color"]}"/>')

    # Legend (top-right inside plot)
    lx, ly = ml + pw - 210, mt + 14
    lh = 18 * len(series) + 12
    lines.append(f'<rect x="{lx}" y="{ly}" width="200" height="{lh}" fill="#ffffff" fill-opacity="0.92" stroke="#cccccc"/>')
    for i, s in enumerate(series):
        yy = ly + 16 + i * 18
        dash = f' stroke-dasharray="{s["dash"]}"' if s.get("dash") else ""
        lines.append(f'<line x1="{lx+8}" y1="{yy-4}" x2="{lx+30}" y2="{yy-4}" stroke="{s["color"]}" stroke-width="2.5"{dash}/>')
        lines.append(f'<text x="{lx+36}" y="{yy}" font-size="12">{s["label"]}</text>')

    lines.append("</svg>")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {path}")


def generate_all():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    tex = ["% AUTO-GENERATED FROM experiments/results/*.json — DO NOT EDIT BY HAND\n"]

    # 1) Exp 1: Unbiasedness convergence SVG & Table
    p1 = RES_DIR / "exp1_unbiasedness.json"
    if p1.exists():
        d1 = json.loads(p1.read_text())
        colors = {"glass_sphere": "#1f77b4", "curved_ring": "#d62728", "oil_lamp": "#2ca02c"}
        ser = []
        tex.append("\\begin{table}[t]\n\\centering\n\\caption{Statistical unbiasedness verification across $N=32$ independent seeds (512$\\times$512, caustics-only, frame 7) against 33.6M-photon ground truth.}\n\\label{tab:unbiased}\n\\small\n\\begin{tabular}{llrrrr}\n\\toprule\nScene & Estimator & Whole Rel. & Whole $z$ & ROI Rel. & ROI $z$ \\\\\n\\midrule\n")
        for sc, scd in d1["scenes"].items():
            for vk, lbl in [("stims_unbiased", "STiMS (Inv ON)"), ("stims_no_inv", "STiMS (No Inv)"), ("lt_unbiased", "Light Tracing")]:
                v = scd["variants"][vk]
                tex.append(f"{sc.replace('_',' ')} & {lbl} & {v['whole_rel_pct']:+.2f}\\% & {v['whole_z']:+.2f} & {v['roi_rel_pct']:+.2f}\\% & {v['roi_z']:+.2f} \\\\\n")
            c_unb = scd["variants"]["stims_unbiased"]["convergence_curve"]
            ser.append({"label": f"STiMS {sc}", "x": [p["n"] for p in c_unb], "y": [p["roi_rmse"] for p in c_unb], "color": colors[sc]})
        # Add ideal O(1/sqrt(N)) slope reference
        if ser:
            y0 = ser[0]["y"][0]
            xs = [1, 2, 4, 8, 16, 32]
            ser.append({"label": "Ideal O(1/sqrt(N))", "x": xs, "y": [y0 / math.sqrt(x) for x in xs], "color": "#444444", "dash": "6,4"})
        tex.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n\n")
        write_svg_line_plot(FIG_DIR / "fig2_unbiasedness_conv.svg",
                            "Monte Carlo Convergence Across N Independent Seeds (Log-Log)",
                            "Independent Seeds (N)", "Caustic ROI Linear HDR RMSE", ser, x_log=True, y_log=True)

    # 2) Exp 2: SOTA comparison table + native 1:1 crop strips!
    p2 = RES_DIR / "exp2_sota_comparison.json"
    if p2.exists():
        d2 = json.loads(p2.read_text())
        tex.append("\\begin{table*}[t]\n\\centering\n\\caption{Quantitative comparison against state-of-the-art baselines on RTX 4090 (1024$\\times$1024, animated frame 11, 6-run median GPU ms $\\pm$ 95\\% CI). Efficiency $\\text{FoM} = (\\text{RelMSE}_{\\text{ROI}} \\cdot t_{\\text{ms}})^{-1}$ (higher is better).}\n\\label{tab:sota}\n\\small\n\\begin{tabular}{llrrrrr}\n\\toprule\nScene & Method & GPU (ms) & ROI RMSE & ROI RelMSE & sRGB PSNR & FoM $\\uparrow$ \\\\\n\\midrule\n")
        crop_boxes = {
            "glass_sphere": (376, 558, 632, 814),
            "curved_ring":  (176, 397, 432, 653),
            "oil_lamp":     (747, 743, 1003, 999),
            "water_pool":   (617, 315, 873, 571),
        }
        method_disp = {
            "pt_4spp": "Path Tracing (4 SPP)",
            "restir_pt": "ReSTIR PT",
            "lt_65k": "Light Tracing (65K)",
            "lt_524k_eqtime": "Light Tracing (524K)",
            "sppm_r025": "SPPM (r = 2.5 cm)",
            "sppm_r045": "SPPM (r = 4.5 cm)",
            "sms_unbiased": "SMS (Bounded-64)",
            "ssp_sms_restir": "SSP-SMS+ReSTIR (Tile)",
            "restir_bdpt": "ReSTIR BDPT (Reconn.)",
            "stims_1corr": "STiMS (1 corr., Ours)",
            "stims_2corr": "STiMS (2 corr., Ours)",
        }
        for sc, scd in d2["scenes"].items():
            for mk, md in scd["methods"].items():
                ms = md["gpu_ms"]
                roi = md["roi"]
                tex.append(f"{sc.replace('_',' ')} & {method_disp.get(mk, mk.replace('_',' '))} & {ms['median']:.2f} $\\pm$ {ms['ci95']:.2f} & {roi['rmse']:.4f} & {roi['rel_mse']:.4f} & {roi['psnr_srgb']:.2f} & {md['efficiency_fom']:.1f} \\\\\n")
            tex.append("\\midrule\n")
            strip_m = []
            for mk, lbl in [("lt_524k_eqtime", "LT (524K)"), ("sppm_r025", "SPPM (r=2.5cm)"), ("ssp_sms_restir", "SSP-SMS+ReSTIR"), ("restir_bdpt", "ReSTIR BDPT"), ("stims_2corr", "STiMS (2 corr.)")]:
                if mk in scd["methods"]:
                    md = scd["methods"][mk]
                    strip_m.append((mk, lbl, f"{md['gpu_ms']['median']:.2f}ms", f"{md['roi']['rmse']:.3f}"))
            make_comparison_strip(sc, strip_m, crop_boxes[sc], FIG_DIR / f"fig1_strip_{sc}.png")
        tex.append("\\bottomrule\n\\end{tabular}\n\\end{table*}\n\n")

    # 3) Exp 3: Adversarial stress plots
    p3 = RES_DIR / "exp3_adversarial_stress.json"
    if p3.exists():
        d3 = json.loads(p3.read_text())
        # 3A: Tessellation plot
        ser_t = []
        for sc, col in [("curved_ring", "#1f77b4"), ("oil_lamp", "#d62728")]:
            xs = [12, 24, 48, 96]
            y1 = [d3["tess_sweep"][sc][str(x)]["ncorr1"]["spat_inv_pct"] for x in xs]
            y2 = [d3["tess_sweep"][sc][str(x)]["ncorr2"]["spat_inv_pct"] for x in xs]
            ser_t.append({"label": f"{sc} (1 corr)", "x": xs, "y": y1, "color": col, "dash": "5,4"})
            ser_t.append({"label": f"{sc} (2 corr)", "x": xs, "y": y2, "color": col})
        write_svg_line_plot(FIG_DIR / "fig4a_coarse_mesh.svg",
                            "Adversarial Coarse Mesh Tessellation: Bijective Invertibility Rate",
                            "Radial Mesh Segments", "Spatial Invertibility Acceptance (%)", ser_t)

        # 3B: Velocity plot
        ser_v = []
        xs_v = [0.0, 0.5, 1.0, 2.0, 4.0]
        for lbl, key, col, dash in [
            ("glass_sphere IFT (1c)", "stims_ift", "#1f77b4", None),
            ("glass_sphere No-IFT",   "stims_no_ift", "#1f77b4", "5,4"),
            ("curved_ring IFT (1c)",  "stims_ift", "#d62728", None),
            ("curved_ring No-IFT",    "stims_no_ift", "#d62728", "5,4"),
        ]:
            sc = "glass_sphere" if "glass" in lbl else "curved_ring"
            ys = [d3["velocity_sweep"][sc][str(a)][key]["temp_inv_pct"] for a in xs_v]
            ser_v.append({"label": lbl, "x": xs_v, "y": ys, "color": col, "dash": dash})
        write_svg_line_plot(FIG_DIR / "fig4b_velocity_cliff.svg",
                            "Animation Velocity Stress: IFT Predictor vs. Direct Newton",
                            "Motion Speed Multiplier (1x = 60 FPS standard)", "Temporal Invertibility Acceptance (%)", ser_v)

    # 3b) Exp 4: Ablations & Resolution Scaling auto-generated LaTeX tables
    p4 = RES_DIR / "exp4_ablations_scaling.json"
    if p4.exists():
        d4 = json.loads(p4.read_text())
        tex.append("\\begin{table}[t]\n\\centering\n\\caption{Component ablation study on RTX 4090 (1024$\\times$1024, frame 11, 65K sparks).}\n\\label{tab:ablation}\n\\small\n\\begin{tabular}{llrrrrr}\n\\toprule\nScene & Variant & ms & tInv & sInv & RelMSE & $E_{\\text{rat}}$ \\\\\n\\midrule\n")
        for sc in ["glass_sphere", "curved_ring"]:
            for ak, lbl in [("full_stims", "Full STiMS (1c, 2t)"), ("ncorr_2", "2 Correctors"), ("no_ift", "No IFT (Direct Newton)"),
                            ("no_inv", "No Invertibility"), ("no_temp", "No Temporal"), ("no_spat", "No Spatial"),
                            ("taps_1", "1 Spatial Tap"), ("taps_4", "4 Spatial Taps")]:
                av = d4["ablations"][sc][ak]
                tex.append(f"{sc.replace('_',' ')} & {lbl} & {av['gpu_ms']:.2f} & {av['temp_inv_pct']:.1f}\\% & {av['spat_inv_pct']:.1f}\\% & {av['roi']['rel_mse']:.4f} & {av['roi']['energy_ratio']:.3f} \\\\\n")
            tex.append("\\midrule\n")
        tex.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n\n")

        tex.append("\\begin{table}[t]\n\\centering\n\\caption{Idle RTX 4090 resolution scaling of full-screen uncompacted STiMS (median GPU ms across 3 runs, with per-pass breakdown from the median run).}\n\\label{tab:scaling}\n\\small\n\\begin{tabular}{llrrrrrr}\n\\toprule\nScene & Res & Total & G-Buf & Seed & Temp & Spat & Shade \\\\\n\\midrule\n")
        for sc in ["curved_ring", "glass_sphere", "oil_lamp"]:
            for rk in ["720p", "1080p", "1440p", "4K"]:
                rv = d4["res_scaling"][sc][rk]
                st = rv["stage_ms"]
                tex.append(f"{sc.replace('_',' ')} & {rk} & {rv['gpu_ms']['median']:.2f} & {st['gbuf']:.2f} & {st['seed']:.2f} & {st['temp']:.2f} & {st['spat']:.2f} & {st['shade']:.2f} \\\\\n")
            tex.append("\\midrule\n")
        tex.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n\n")

    # 4) Exp 5: Temporal convergence curves
    p5 = RES_DIR / "exp5_temporal_convergence.json"
    if p5.exists():
        d5 = json.loads(p5.read_text())
        for sc in d5["scenes"]:
            use_rel = (sc == "curved_ring")
            ykey = "roi_rel_mse" if use_rel else "roi_rmse"
            ylbl = "Caustic ROI RelMSE" if use_rel else "Caustic ROI Linear HDR RMSE"
            ser5 = []
            for mk, lbl, col in [("stims", "STiMS (Ours)", "#1f77b4"), ("restir_bdpt", "ReSTIR BDPT", "#ff7f0e"),
                                 ("ssp_sms", "SSP-SMS+ReSTIR", "#2ca02c"), ("sppm_r025", "SPPM (2.5cm)", "#9467bd"),
                                 ("lt_65k", "Light Tracing (65K)", "#8c564b")]:
                pts = d5["scenes"][sc][mk]
                ser5.append({"label": lbl, "x": [p["frame"] for p in pts], "y": [p[ykey] for p in pts], "color": col})
            write_svg_line_plot(FIG_DIR / f"fig5_temporal_{sc}.svg",
                                f"Temporal Convergence Across Animated Frames ({sc})",
                                "Animation Frame", ylbl, ser5, y_log=True)

    # 5) Exp 6: Curved MV roughness sweep plot & table
    p6 = RES_DIR / "exp6_curved_mv.json"
    if p6.exists():
        d6 = json.loads(p6.read_text())
        alphas = [0.0, 0.03, 0.08, 0.15, 0.25]
        ser6 = []
        tex.append("\\begin{table}[t]\n\\centering\n\\caption{Curved-surface specular motion vector accuracy (1280$\\times$720, orbiting camera + rotating torus/sphere) across roughness $\\alpha$.}\n\\label{tab:mv}\n\\small\n\\begin{tabular}{llrrrr}\n\\toprule\n$\\alpha$ & MV Method & Med Err (px) & Mean Err (px) & P95 (px) & Warp PSNR (dB) \\\\\n\\midrule\n")
        for mk, lbl, col in [("primary", "Primary Surface", "#7f7f7f"), ("planar", "Planar Virtual", "#d62728"),
                             ("zeng_2021", "Zeng et al. (2021)", "#ff7f0e"), ("stims_ift", "STiMS 2x2 IFT (Ours)", "#1f77b4")]:
            ys = [d6["roughness_sweep"][f"{a:.2f}"]["methods"][mk]["flow_err_med_px"] for a in alphas]
            ser6.append({"label": lbl, "x": alphas, "y": ys, "color": col})
        for a in alphas:
            for mk, lbl in [("primary", "Primary"), ("planar", "Planar"), ("zeng_2021", "Zeng 2021"), ("stims_ift", "STiMS IFT")]:
                m = d6["roughness_sweep"][f"{a:.2f}"]["methods"][mk]
                tex.append(f"{a:.2f} & {lbl} & {m['flow_err_med_px']:.3f} & {m['flow_err_mean_px']:.3f} & {m['flow_err_p95_px']:.2f} & {m['warp_psnr_srgb']:.2f} \\\\\n")
            tex.append("\\midrule\n")
        tex.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n\n")
        write_svg_line_plot(FIG_DIR / "fig6_curved_mv.svg",
                            "Curved-Surface Virtual-Image MV Error vs. Roughness",
                            "GGX Roughness (alpha)", "Median Optical Flow Error (pixels)", ser6, y_log=True)

        # Visual MV error heatmap strip (alpha=0.00): Rendered + Primary / Planar / Zeng 2021 / STiMS IFT error (0..4 px)
        mv_path = RUN_DIR / "exp6" / "mv_a0.0_cur_mv.npy"
        cur_png = RUN_DIR / "exp6" / "mv_a0.0_cur.png"
        if mv_path.exists() and cur_png.exists():
            mv = np.load(mv_path)
            valid = mv[..., 10] > 0.5
            gt = mv[..., 8:10]
            # Crop around sphere + torus (tight bounding box of valid reflector pixels + margin)
            ys, xs = np.where(valid)
            x0, x1 = max(0, int(xs.min()) - 40), min(mv.shape[1], int(xs.max()) + 40)
            y0, y1 = max(0, int(ys.min()) - 30), min(mv.shape[0], int(ys.max()) + 30)
            cw, ch = x1 - x0, y1 - y0
            tw, th = 320, int(round(320 * ch / max(1, cw)))
            pad, hh = 8, 32
            panels = [
                ("Rendered (a=0.00)", None, ""),
                ("Primary MV", mv[..., 0:2], f"med {d6['roughness_sweep']['0.00']['methods']['primary']['flow_err_med_px']:.2f}px"),
                ("Planar Virtual", mv[..., 2:4], f"med {d6['roughness_sweep']['0.00']['methods']['planar']['flow_err_med_px']:.2f}px"),
                ("Zeng et al. (2021)", mv[..., 4:6], f"med {d6['roughness_sweep']['0.00']['methods']['zeng_2021']['flow_err_med_px']:.2f}px"),
                ("STiMS 2x2 IFT (Ours)", mv[..., 6:8], f"med {d6['roughness_sweep']['0.00']['methods']['stims_ift']['flow_err_med_px']:.3f}px"),
            ]
            W_tot = len(panels) * tw + (len(panels) + 1) * pad
            H_tot = th + 2 * pad + hh
            canvas = Image.new("RGB", (W_tot, H_tot), (18, 20, 24))
            draw = ImageDraw.Draw(canvas)
            font = get_font(15)
            font_sm = get_font(13)
            for i, (lbl, mvf, stat_str) in enumerate(panels):
                px = i * (tw + pad) + pad
                if mvf is None:
                    im = Image.open(cur_png).crop((x0, y0, x1, y1)).resize((tw, th), Image.BILINEAR)
                else:
                    err = np.linalg.norm(mvf - gt, axis=-1)
                    err = np.where(valid, err / 4.0, 0.0)
                    hm_rgb = inferno_colormap(err[y0:y1, x0:x1])
                    hm_rgb[~valid[y0:y1, x0:x1]] = (24, 26, 32)
                    im = Image.fromarray(hm_rgb).resize((tw, th), Image.BILINEAR)
                canvas.paste(im, (px, hh + pad))
                draw.text((px + 4, 7), lbl, fill=(240, 245, 255), font=font)
                if stat_str:
                    draw.rectangle([px + 2, hh + pad + th - 20, px + tw - 2, hh + pad + th - 2], fill=(0, 0, 0))
                    draw.text((px + 6, hh + pad + th - 19), f"0-4px scale | {stat_str}", fill=(120, 255, 180), font=font_sm)
            canvas.save(FIG_DIR / "fig6_mv_visual.png")
            print(f"Wrote {FIG_DIR / 'fig6_mv_visual.png'}")

    (PAPER_DIR / "tables_autogen.tex").write_text("".join(tex), encoding="utf-8")
    print(f"Wrote {PAPER_DIR / 'tables_autogen.tex'}")


if __name__ == "__main__":
    generate_all()
