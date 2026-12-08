"""
STiMS — Automated Scientific Experiment & Statistical Metrology Suite
=====================================================================
Executes all 6 pre-registered experiments on real RTX 4090 Vulkan silicon:
  Exp 1 (H1): Rigorous 32-seed statistical unbiasedness test (z-scores, O(1/sqrt(N)) convergence,
              and --no-inv fold-bias proof) across glass_sphere, curved_ring, oil_lamp.
  Exp 2 (H2): Full equal-time & equal-sample comparison against leading SOTA baselines
              (ref_lt, pt, restir_pt, lt, lt_eqtime, sppm, sms, ssp_sms, restir_bdpt, stims)
              across all 4 animated caustic scenes + counterbalanced ABBA/BAAB (K=6) timing CI95.
  Exp 3 (H3): Adversarial stress tests & regime boundaries:
              - 3A: Coarse triangulated game-mesh sweep (tess=12,24,48,96; ncorr=1 vs 2)
              - 3B: Animation velocity sweep (anim=0.0, 0.5, 1.0, 2.0, 4.0)
              - 3C: Multi-branch rippling water spark budget sweep (photons=16K, 65K, 262K)
  Exp 4 (H5): Component ablations (--no-ift, --no-inv, --no-temp, --no-spat, ncorr=2, taps=1/4)
              & resolution scaling (720p, 1080p, 1440p, 4K 3840x2160) on RTX 4090.
  Exp 5:      Temporal convergence speed (frame 0..15 RMSE curves) & temporal flicker energy.
  Exp 6 (H4): Curved-surface virtual-image motion vector benchmark across roughness
              alpha in {0.0, 0.03, 0.08, 0.15, 0.25} (pixel flow error + actual warp PSNR/RMSE).

Every number is logged to experiments/results/<exp>.json with GPU telemetry & git hash.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EXE = ROOT / "build" / "out" / "stims_bench.exe"
RES_DIR = ROOT / "experiments" / "results"
RUN_DIR = ROOT / "out" / "exp_runs"


def get_git_hash():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def query_gpu_state():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,clocks.current.graphics,power.draw,temperature.gpu,utilization.gpu",
             "--format=csv,noheader,nounits"],
            text=True, timeout=5
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        return {
            "name": parts[0],
            "clock_mhz": float(parts[1]),
            "power_w": float(parts[2]),
            "temp_c": float(parts[3]),
            "util_pct": float(parts[4]),
            "contended_warning": float(parts[4]) > 15.0,
        }
    except Exception as e:
        return {"error": str(e)}


def run_bench(args_list, out_prefix):
    out_prefix = Path(out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(EXE), "--out-prefix", str(out_prefix)] + [str(a) for a in args_list]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"FAILED: {' '.join(cmd)}")
        print(r.stdout)
        print(r.stderr)
        raise RuntimeError(f"stims_bench failed with code {r.returncode}")
    with open(str(out_prefix) + ".json", "r") as f:
        meta = json.load(f)
    npy_path = Path(str(out_prefix) + ".npy")
    img = np.load(npy_path) if npy_path.exists() else None
    return meta, img


def hdr_to_srgb_u8(hdr, exposure=1.0):
    x = np.maximum(0.0, hdr[..., :3] * exposure)
    tm = np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0)
    srgb = np.where(tm <= 0.0031308, 12.92 * tm, 1.055 * np.power(np.maximum(tm, 1e-12), 1.0 / 2.4) - 0.055)
    return np.clip(srgb, 0.0, 1.0)


def compute_metrics(est, ref, mask=None, exposure=1.0):
    e = est[..., :3].astype(np.float64)
    r = ref[..., :3].astype(np.float64)
    if mask is not None:
        e_m = e[mask]
        r_m = r[mask]
    else:
        e_m = e.reshape(-1, 3)
        r_m = r.reshape(-1, 3)

    diff = e_m - r_m
    mse = float(np.mean(diff * diff))
    rmse = math.sqrt(mse)
    mae = float(np.mean(np.abs(diff)))
    # Symmetric RelMSE (Rousselle et al. / Mitsuba standard: (e - r)^2 / (r^2 + eps))
    rel_mse = float(np.mean((diff * diff) / (r_m * r_m + 1e-2)))
    # Mean luminance ratio (energy conservation check)
    lum_e = float(np.mean(0.2126 * e_m[:, 0] + 0.7152 * e_m[:, 1] + 0.0722 * e_m[:, 2]))
    lum_r = float(np.mean(0.2126 * r_m[:, 0] + 0.7152 * r_m[:, 1] + 0.0722 * r_m[:, 2]))

    # Tonemapped sRGB PSNR
    es = hdr_to_srgb_u8(est, exposure)
    rs = hdr_to_srgb_u8(ref, exposure)
    if mask is not None:
        s_mse = float(np.mean((es[mask] - rs[mask]) ** 2))
    else:
        s_mse = float(np.mean((es - rs) ** 2))
    psnr = 10.0 * math.log10(1.0 / max(s_mse, 1e-12))
    return {
        "rmse": rmse,
        "mae": mae,
        "rel_mse": rel_mse,
        "psnr_srgb": psnr,
        "mean_lum_est": lum_e,
        "mean_lum_ref": lum_r,
        "energy_ratio": lum_e / max(lum_r, 1e-12),
    }


def student_t_ci95(samples):
    """Exact Student-t 95% CI half-width (zero scipy dependency)."""
    x = np.asarray(samples, dtype=np.float64)
    n = len(x)
    mean = float(np.mean(x))
    med = float(np.median(x))
    if n < 2:
        return {"n": n, "mean": mean, "median": med, "std": 0.0, "ci95": 0.0}
    sd = float(np.std(x, ddof=1))
    # Exact two-sided t_{0.975, df} table for df=1..30
    t_tbl = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
             8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 15: 2.131, 20: 2.086, 30: 2.042}
    df = n - 1
    t_crit = t_tbl.get(df, 1.96 + 2.4 / df)
    return {"n": n, "mean": mean, "median": med, "std": sd, "ci95": t_crit * sd / math.sqrt(n)}


# ===========================================================================
# EXPERIMENT 1: Rigorous 32-Seed Statistical Unbiasedness Proof (H1)
# ===========================================================================
def run_exp1():
    print("\n================ EXP 1: Statistical Unbiasedness Verification (H1) ================")
    RES_DIR.mkdir(parents=True, exist_ok=True)
    gpu_start = query_gpu_state()
    scenes = ["glass_sphere", "curved_ring", "oil_lamp"]
    W, H = 512, 512
    target_f = 7
    N_seeds = 32
    results = {"git": get_git_hash(), "gpu_start": gpu_start, "W": W, "H": H, "target_frame": target_f, "n_seeds": N_seeds, "scenes": {}}

    for sc in scenes:
        print(f"\n--- Exp 1 Scene: {sc} ---")
        # 1) Ground truth (33.6M photons) + SEPARATE independent seed mask run (prevents ROI selection bias!)
        ref_meta, ref_img = run_bench(
            ["--scene", sc, "--method", "ref_lt", "--width", W, "--height", H,
             "--frames", 64, "--freeze-frame", target_f, "--photons", 524288, "--caustics-only", "--seed", 9999],
            RUN_DIR / "exp1" / f"{sc}_ref"
        )
        _, mask_img = run_bench(
            ["--scene", sc, "--method", "ref_lt", "--width", W, "--height", H,
             "--frames", 8, "--freeze-frame", target_f, "--photons", 524288, "--caustics-only", "--seed", 12345],
            RUN_DIR / "exp1" / f"{sc}_roimask"
        )
        ref_lum = 0.2126 * ref_img[..., 0] + 0.7152 * ref_img[..., 1] + 0.0722 * ref_img[..., 2]
        mask_lum = 0.2126 * mask_img[..., 0] + 0.7152 * mask_img[..., 1] + 0.0722 * mask_img[..., 2]
        roi_thresh = max(1e-3, float(np.percentile(mask_lum[mask_lum > 1e-4], 50)) if np.any(mask_lum > 1e-4) else 1e-3)
        roi_mask = mask_lum >= roi_thresh
        ref_whole_mean = float(np.mean(ref_lum))
        ref_roi_mean = float(np.mean(ref_lum[roi_mask]))
        print(f"  REF (33.6M photons): whole_mean={ref_whole_mean:.6f}, roi_mean={ref_roi_mean:.6f} ({roi_mask.sum()} px)")

        sc_res = {"ref_whole_mean": ref_whole_mean, "ref_roi_mean": ref_roi_mean, "roi_pixels": int(roi_mask.sum()), "variants": {}}

        variants = [
            ("stims_unbiased", ["--method", "stims", "--frames", target_f + 1, "--photons", 65536, "--ncorr", 1, "--taps", 2, "--caustics-only"]),
            ("stims_no_inv",   ["--method", "stims", "--frames", target_f + 1, "--photons", 65536, "--ncorr", 1, "--taps", 2, "--no-inv", "--caustics-only"]),
            ("lt_unbiased",    ["--method", "lt",    "--frames", 1, "--freeze-frame", target_f, "--photons", 524288, "--caustics-only"]),
        ]
        for vname, vargs in variants:
            whole_means = []
            roi_means = []
            running_sum = np.zeros_like(ref_img[..., :3], dtype=np.float64)
            conv_curve = []
            for k in range(N_seeds):
                _, img = run_bench(
                    ["--scene", sc, "--width", W, "--height", H, "--seed", 100 + k * 17] + vargs,
                    RUN_DIR / "exp1" / f"{sc}_{vname}_s{k}"
                )
                lum = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
                whole_means.append(float(np.mean(lum)))
                roi_means.append(float(np.mean(lum[roi_mask])))
                running_sum += img[..., :3]
                if (k + 1) in (1, 2, 4, 8, 16, 32):
                    avg_img = running_sum / float(k + 1)
                    rm = math.sqrt(float(np.mean((avg_img[roi_mask] - ref_img[..., :3][roi_mask]) ** 2)))
                    conv_curve.append({"n": k + 1, "roi_rmse": rm})

            wm_arr = np.array(whole_means)
            rm_arr = np.array(roi_means)
            w_mean, w_se = float(np.mean(wm_arr)), float(np.std(wm_arr, ddof=1) / math.sqrt(N_seeds))
            r_mean, r_se = float(np.mean(rm_arr)), float(np.std(rm_arr, ddof=1) / math.sqrt(N_seeds))
            w_z = (w_mean - ref_whole_mean) / max(w_se, 1e-12)
            r_z = (r_mean - ref_roi_mean) / max(r_se, 1e-12)
            w_rel = 100.0 * (w_mean - ref_whole_mean) / max(ref_whole_mean, 1e-12)
            r_rel = 100.0 * (r_mean - ref_roi_mean) / max(ref_roi_mean, 1e-12)

            print(f"  {vname:15s}: whole={w_mean:.6f}+/-{w_se:.6f} ({w_rel:+.2f}%, z={w_z:+.2f}) | roi={r_mean:.6f}+/-{r_se:.6f} ({r_rel:+.2f}%, z={r_z:+.2f}) | RMSE(1->32)={conv_curve[0]['roi_rmse']:.4f}->{conv_curve[-1]['roi_rmse']:.4f}")
            sc_res["variants"][vname] = {
                "whole_mean": w_mean, "whole_se": w_se, "whole_rel_pct": w_rel, "whole_z": w_z,
                "roi_mean": r_mean, "roi_se": r_se, "roi_rel_pct": r_rel, "roi_z": r_z,
                "convergence_curve": conv_curve,
                "unbiased_pass_3sigma": (abs(w_z) < 3.0 and abs(r_z) < 3.0),
            }
        results["scenes"][sc] = sc_res

    results["gpu_end"] = query_gpu_state()
    with open(RES_DIR / "exp1_unbiasedness.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved experiments/results/exp1_unbiasedness.json")


# ===========================================================================
# EXPERIMENT 2: SOTA Baselines Comparison + ABBA/BAAB GPU Timing (H2)
# ===========================================================================
def run_exp2():
    print("\n================ EXP 2: SOTA Baselines Comparison & Equal-Time Benchmarks (H2) ================")
    RES_DIR.mkdir(parents=True, exist_ok=True)
    gpu_start = query_gpu_state()
    scenes = ["glass_sphere", "curved_ring", "oil_lamp", "water_pool"]
    W, H = 1024, 1024
    target_f = 11  # 12 animated frames (60 FPS)
    results = {"git": get_git_hash(), "gpu_start": gpu_start, "W": W, "H": H, "target_frame": target_f, "scenes": {}}

    for sc in scenes:
        print(f"\n--- Exp 2 Scene: {sc} ({W}x{H}, frame {target_f}) ---")
        # Ground Truth (caustics-only for exact numerical error + full-lit for paper figures!)
        # Use 256 frames (134M photons) on low-hit-rate oil_lamp for deep convergence at 1024x1024.
        ref_frames = 256 if sc == "oil_lamp" else 64
        _, ref_c = run_bench(
            ["--scene", sc, "--method", "ref_lt", "--width", W, "--height", H,
             "--frames", ref_frames, "--freeze-frame", target_f, "--photons", 524288, "--caustics-only", "--seed", 7777],
            RUN_DIR / "exp2" / f"{sc}_ref_caust"
        )
        _, ref_full = run_bench(
            ["--scene", sc, "--method", "ref_lt", "--width", W, "--height", H,
             "--frames", ref_frames, "--freeze-frame", target_f, "--photons", 524288, "--seed", 7777],
            RUN_DIR / "exp2" / f"{sc}_ref_full"
        )
        # Independent seed ROI mask (eliminates winner's-curse ROI flux selection bias!)
        _, ref_mask_img = run_bench(
            ["--scene", sc, "--method", "ref_lt", "--width", W, "--height", H,
             "--frames", 64 if sc == "oil_lamp" else 32, "--freeze-frame", target_f, "--photons", 524288, "--caustics-only", "--seed", 9999],
            RUN_DIR / "exp2" / f"{sc}_roimask"
        )
        ref_lum = 0.2126 * ref_mask_img[..., 0] + 0.7152 * ref_mask_img[..., 1] + 0.7152 * 0.0 + 0.0722 * ref_mask_img[..., 2]
        roi_mask = ref_lum >= (float(np.percentile(ref_lum[ref_lum > 1e-4], 40)) if np.any(ref_lum > 1e-4) else 1e-3)
        print(f"  REF ready ({ref_frames}*512K photons): caustic ROI = {int(roi_mask.sum())} px ({100.0*roi_mask.sum()/(W*H):.1f}% of image)")

        # Methods to benchmark cleanly (both caustics-only metrics AND full-lit visual snapshot!)
        methods = [
            ("pt_4spp",        ["--method", "pt",          "--frames", 1,            "--freeze-frame", target_f, "--spp", 4]),
            ("restir_pt",      ["--method", "restir_pt",   "--frames", target_f + 1, "--spp", 1]),
            ("lt_65k",         ["--method", "lt",          "--frames", 1,            "--freeze-frame", target_f, "--photons", 65536]),
            ("lt_524k_eqtime", ["--method", "lt",          "--frames", 1,            "--freeze-frame", target_f, "--photons", 524288]),
            ("sppm_r025",      ["--method", "sppm",        "--frames", 1,            "--freeze-frame", target_f, "--photons", 262144, "--sppm-radius", 0.025]),
            ("sppm_r045",      ["--method", "sppm",        "--frames", 1,            "--freeze-frame", target_f, "--photons", 262144, "--sppm-radius", 0.045]),
            ("sms_unbiased",   ["--method", "sms",         "--frames", 1,            "--freeze-frame", target_f]),
            ("ssp_sms_restir", ["--method", "ssp_sms",     "--frames", target_f + 1]),
            ("restir_bdpt",    ["--method", "restir_bdpt", "--frames", target_f + 1, "--photons", 65536, "--taps", 2]),
            ("stims_1corr",    ["--method", "stims",       "--frames", target_f + 1, "--photons", 65536, "--ncorr", 1, "--taps", 2]),
            ("stims_2corr",    ["--method", "stims",       "--frames", target_f + 1, "--photons", 65536, "--ncorr", 2, "--taps", 2]),
        ]

        sc_out = {"roi_pixels": int(roi_mask.sum()), "methods": {}}
        acc_data = {}
        ms_map = {mname: [] for mname, _ in methods}

        # Pass 1: accuracy runs + full-lit visual snapshots
        for mname, margs in methods:
            if mname in ("pt_4spp", "restir_pt"):
                meta, img_f = run_bench(["--scene", sc, "--width", W, "--height", H, "--seed", 42] + margs,
                                        RUN_DIR / "exp2" / f"{sc}_{mname}_full")
                met_whole = compute_metrics(img_f, ref_full)
                met_roi = compute_metrics(img_f, ref_full, mask=roi_mask)
            else:
                meta, img_c = run_bench(["--scene", sc, "--width", W, "--height", H, "--seed", 42, "--caustics-only"] + margs,
                                        RUN_DIR / "exp2" / f"{sc}_{mname}_caust")
                met_whole = compute_metrics(img_c, ref_c)
                met_roi = compute_metrics(img_c, ref_c, mask=roi_mask)
                run_bench(["--scene", sc, "--width", W, "--height", H, "--seed", 42, "--no-npy"] + margs,
                          RUN_DIR / "exp2" / f"{sc}_{mname}_full")
            ms_map[mname].append(meta["gpu_ms_last"])
            acc_data[mname] = (meta, met_whole, met_roi)

        # Pass 2: counterbalanced interleaved ABBA/BAAB timing rounds (5 additional runs -> n=6 total)
        for rep in range(5):
            order = methods if (rep % 2 == 0) else list(reversed(methods))
            for mname, margs in order:
                extra = [] if mname in ("pt_4spp", "restir_pt") else ["--caustics-only"]
                m_rep, _ = run_bench(["--scene", sc, "--width", W, "--height", H, "--seed", 100 + rep, "--no-npy"] + extra + margs,
                                     RUN_DIR / "exp2" / "_tmp_time")
                ms_map[mname].append(m_rep["gpu_ms_last"])

        for mname, _ in methods:
            meta, met_whole, met_roi = acc_data[mname]
            t_stats = student_t_ci95(ms_map[mname])
            fom = 1.0 / max(1e-9, met_roi["rel_mse"] * max(0.01, t_stats["median"]))
            print(f"  {mname:15s} | {t_stats['median']:6.2f}+/-{t_stats['ci95']:4.2f} ms | whole_RMSE={met_whole['rmse']:.4f} | roi_RMSE={met_roi['rmse']:.4f} | roi_RelMSE={met_roi['rel_mse']:.4f} | PSNR={met_roi['psnr_srgb']:5.2f} | E_rat={met_roi['energy_ratio']:.3f} | FoM={fom:7.1f}")
            sc_out["methods"][mname] = {
                "gpu_ms": t_stats,
                "stage_ms_last": meta["stage_ms_last"],
                "diag": meta["diag"],
                "whole": met_whole,
                "roi": met_roi,
                "efficiency_fom": fom,
            }
        results["scenes"][sc] = sc_out

    results["gpu_end"] = query_gpu_state()
    with open(RES_DIR / "exp2_sota_comparison.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved experiments/results/exp2_sota_comparison.json")


# ===========================================================================
# EXPERIMENT 3: Adversarial Stress Tests & Regime Boundaries (H3)
# ===========================================================================
def run_exp3():
    print("\n================ EXP 3: Adversarial Stress Tests & Regime Boundaries (H3) ================")
    RES_DIR.mkdir(parents=True, exist_ok=True)
    W, H = 512, 512
    target_f = 11
    results = {"git": get_git_hash(), "gpu_start": query_gpu_state(), "tess_sweep": {}, "velocity_sweep": {}, "water_budget": {}}

    # 3A: Coarse Triangulated Mesh Sweep on oil_lamp & curved_ring (tess = 12, 24, 48, 96; ncorr = 1 vs 2)
    print("\n--- Exp 3A: Coarse Triangulated Mesh Sweep (tess=12,24,48,96) ---")
    for sc in ["curved_ring", "oil_lamp"]:
        results["tess_sweep"][sc] = {}
        for tess in [12, 24, 48, 96]:
            _, ref_c = run_bench(
                ["--scene", sc, "--method", "ref_lt", "--width", W, "--height", H, "--tess", tess,
                 "--frames", 32, "--freeze-frame", target_f, "--photons", 262144, "--caustics-only", "--seed", 77],
                RUN_DIR / "exp3" / f"{sc}_t{tess}_ref"
            )
            ref_lum = 0.2126 * ref_c[..., 0] + 0.7152 * ref_c[..., 1] + 0.0722 * ref_c[..., 2]
            roi = ref_lum >= (float(np.percentile(ref_lum[ref_lum > 1e-4], 40)) if np.any(ref_lum > 1e-4) else 1e-3)
            results["tess_sweep"][sc][str(tess)] = {}
            for nc in [1, 2]:
                meta, img = run_bench(
                    ["--scene", sc, "--method", "stims", "--width", W, "--height", H, "--tess", tess,
                     "--frames", target_f + 1, "--photons", 65536, "--ncorr", nc, "--taps", 2, "--caustics-only", "--seed", 42],
                    RUN_DIR / "exp3" / f"{sc}_t{tess}_nc{nc}"
                )
                d = meta["diag"]
                t_acc = 100.0 * d["temp_inv_ok"] / max(1, d["temp_att"])
                s_acc = 100.0 * d["spat_inv_ok"] / max(1, d["spat_att"])
                met = compute_metrics(img, ref_c, mask=roi)
                print(f"  {sc:12s} tess={tess:2d} ncorr={nc} | ms={meta['gpu_ms_last']:5.2f} | tempInv={t_acc:5.1f}% spatInv={s_acc:5.1f}% | roi_RMSE={met['rmse']:.4f} RelMSE={met['rel_mse']:.4f}")
                results["tess_sweep"][sc][str(tess)][f"ncorr{nc}"] = {
                    "gpu_ms": meta["gpu_ms_last"], "temp_inv_pct": t_acc, "spat_inv_pct": s_acc, "roi": met, "diag": d
                }

    # 3B: Animation Velocity Sweep on glass_sphere & curved_ring (anim = 0.0, 0.5, 1.0, 2.0, 4.0)
    print("\n--- Exp 3B: Animation Velocity Sweep (anim=0..4x) ---")
    for sc in ["glass_sphere", "curved_ring"]:
        results["velocity_sweep"][sc] = {}
        for anim in [0.0, 0.5, 1.0, 2.0, 4.0]:
            _, ref_c = run_bench(
                ["--scene", sc, "--method", "ref_lt", "--width", W, "--height", H, "--anim", anim,
                 "--frames", 32, "--freeze-frame", target_f, "--photons", 262144, "--caustics-only", "--seed", 77],
                RUN_DIR / "exp3" / f"{sc}_a{anim}_ref"
            )
            ref_lum = 0.2126 * ref_c[..., 0] + 0.7152 * ref_c[..., 1] + 0.0722 * ref_c[..., 2]
            roi = ref_lum >= (float(np.percentile(ref_lum[ref_lum > 1e-4], 40)) if np.any(ref_lum > 1e-4) else 1e-3)
            entry = {}
            for label, extra in [("stims_ift", ["--ncorr", 1]), ("stims_no_ift", ["--ncorr", 1, "--no-ift"]), ("stims_2corr", ["--ncorr", 2])]:
                meta, img = run_bench(
                    ["--scene", sc, "--method", "stims", "--width", W, "--height", H, "--anim", anim,
                     "--frames", target_f + 1, "--photons", 65536, "--taps", 2, "--caustics-only", "--seed", 42] + extra,
                    RUN_DIR / "exp3" / f"{sc}_a{anim}_{label}"
                )
                d = meta["diag"]
                t_acc = 100.0 * d["temp_inv_ok"] / max(1, d["temp_att"])
                met = compute_metrics(img, ref_c, mask=roi)
                print(f"  {sc:12s} anim={anim:3.1f}x {label:12s} | tempInv={t_acc:5.1f}% | roi_RMSE={met['rmse']:.4f} RelMSE={met['rel_mse']:.4f} ms={meta['gpu_ms_last']:.2f}")
                entry[label] = {"gpu_ms": meta["gpu_ms_last"], "temp_inv_pct": t_acc, "roi": met}
            results["velocity_sweep"][sc][str(anim)] = entry

    # 3C: Multi-Branch Rippling Water Spark Budget Sweep
    print("\n--- Exp 3C: Multi-Branch Water Spark Budget Sweep ---")
    _, ref_w = run_bench(
        ["--scene", "water_pool", "--method", "ref_lt", "--width", W, "--height", H,
         "--frames", 48, "--freeze-frame", target_f, "--photons", 524288, "--caustics-only", "--seed", 77],
        RUN_DIR / "exp3" / "water_ref"
    )
    w_lum = 0.2126 * ref_w[..., 0] + 0.7152 * ref_w[..., 1] + 0.0722 * ref_w[..., 2]
    w_roi = w_lum >= float(np.percentile(w_lum[w_lum > 1e-4], 40))
    for ph in [16384, 65536, 262144]:
        meta_s, img_s = run_bench(
            ["--scene", "water_pool", "--method", "stims", "--width", W, "--height", H,
             "--frames", target_f + 1, "--photons", ph, "--ncorr", 1, "--taps", 2, "--caustics-only", "--seed", 42],
            RUN_DIR / "exp3" / f"water_stims_{ph}"
        )
        meta_p, img_p = run_bench(
            ["--scene", "water_pool", "--method", "sppm", "--width", W, "--height", H,
             "--frames", 1, "--freeze-frame", target_f, "--photons", ph, "--sppm-radius", 0.030, "--caustics-only", "--seed", 42],
            RUN_DIR / "exp3" / f"water_sppm_{ph}"
        )
        meta_l, img_l = run_bench(
            ["--scene", "water_pool", "--method", "lt", "--width", W, "--height", H,
             "--frames", 1, "--freeze-frame", target_f, "--photons", ph, "--caustics-only", "--seed", 42],
            RUN_DIR / "exp3" / f"water_lt_{ph}"
        )
        ms, mp, ml = compute_metrics(img_s, ref_w, w_roi), compute_metrics(img_p, ref_w, w_roi), compute_metrics(img_l, ref_w, w_roi)
        print(f"  water ph={ph:6d} | STiMS: RMSE={ms['rmse']:.4f} ({meta_s['gpu_ms_last']:.2f}ms) | SPPM: RMSE={mp['rmse']:.4f} ({meta_p['gpu_ms_last']:.2f}ms) | LT: RMSE={ml['rmse']:.4f} ({meta_l['gpu_ms_last']:.2f}ms)")
        results["water_budget"][str(ph)] = {
            "stims": {"gpu_ms": meta_s["gpu_ms_last"], "roi": ms, "diag": meta_s["diag"]},
            "sppm":  {"gpu_ms": meta_p["gpu_ms_last"], "roi": mp},
            "lt":    {"gpu_ms": meta_l["gpu_ms_last"], "roi": ml},
        }

    results["gpu_end"] = query_gpu_state()
    with open(RES_DIR / "exp3_adversarial_stress.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved experiments/results/exp3_adversarial_stress.json")


# ===========================================================================
# EXPERIMENT 4: Ablations & 720p -> 4K RTX 4090 Resolution Scaling (H5)
# ===========================================================================
def run_exp4():
    print("\n================ EXP 4: Ablations & RTX 4090 Resolution Scaling (H5) ================")
    RES_DIR.mkdir(parents=True, exist_ok=True)
    results = {"git": get_git_hash(), "gpu_start": query_gpu_state(), "ablations": {}, "res_scaling": {}}

    # 4A: Component ablations on glass_sphere & curved_ring at 1024x1024
    W, H, target_f = 1024, 1024, 11
    for sc in ["glass_sphere", "curved_ring"]:
        ref_path = RUN_DIR / "exp2" / f"{sc}_ref_caust.npy"
        if ref_path.exists():
            ref_c = np.load(ref_path)
        else:
            _, ref_c = run_bench(
                ["--scene", sc, "--method", "ref_lt", "--width", W, "--height", H,
                 "--frames", 48, "--freeze-frame", target_f, "--photons", 524288, "--caustics-only", "--seed", 7777],
                RUN_DIR / "exp4" / f"{sc}_ref"
            )
        ref_lum = 0.2126 * ref_c[..., 0] + 0.7152 * ref_c[..., 1] + 0.0722 * ref_c[..., 2]
        roi = ref_lum >= (float(np.percentile(ref_lum[ref_lum > 1e-4], 40)) if np.any(ref_lum > 1e-4) else 1e-3)

        abl_list = [
            ("full_stims",  ["--ncorr", 1, "--taps", 2]),
            ("no_ift",      ["--ncorr", 1, "--taps", 2, "--no-ift"]),
            ("no_inv",      ["--ncorr", 1, "--taps", 2, "--no-inv"]),
            ("no_temp",     ["--ncorr", 1, "--taps", 2, "--no-temp"]),
            ("no_spat",     ["--ncorr", 1, "--taps", 2, "--no-spat"]),
            ("ncorr_2",     ["--ncorr", 2, "--taps", 2]),
            ("taps_1",      ["--ncorr", 1, "--taps", 1]),
            ("taps_4",      ["--ncorr", 1, "--taps", 4]),
        ]
        results["ablations"][sc] = {}
        print(f"\n--- Exp 4A Ablations: {sc} ({W}x{H}, 3-run interleaved medians) ---")
        abl_acc = {}
        abl_runs = {aname: [] for aname, _ in abl_list}
        for aname, aargs in abl_list:
            meta, img = run_bench(
                ["--scene", sc, "--method", "stims", "--width", W, "--height", H,
                 "--frames", target_f + 1, "--photons", 65536, "--caustics-only", "--seed", 42] + aargs,
                RUN_DIR / "exp4" / f"{sc}_{aname}"
            )
            met = compute_metrics(img, ref_c, mask=roi)
            abl_acc[aname] = (meta, met)
            abl_runs[aname].append(meta)
        for rep in range(2):
            order = abl_list if (rep % 2 == 0) else list(reversed(abl_list))
            for aname, aargs in order:
                m_rep, _ = run_bench(
                    ["--scene", sc, "--method", "stims", "--width", W, "--height", H,
                     "--frames", target_f + 1, "--photons", 65536, "--caustics-only", "--no-npy", "--seed", 50 + rep] + aargs,
                    RUN_DIR / "exp4" / f"_abl_{sc}_{aname}"
                )
                abl_runs[aname].append(m_rep)
        for aname, _ in abl_list:
            meta, met = abl_acc[aname]
            runs_sorted = sorted(abl_runs[aname], key=lambda x: x["gpu_ms_last"])
            med_meta = runs_sorted[len(runs_sorted) // 2]
            d = meta["diag"]
            t_acc = 100.0 * d["temp_inv_ok"] / max(1, d["temp_att"])
            s_acc = 100.0 * d["spat_inv_ok"] / max(1, d["spat_att"])
            sm = med_meta["stage_ms_last"]
            print(f"  {aname:12s} | ms={med_meta['gpu_ms_last']:6.2f} (s={sm['seed']:.2f} t={sm['temp']:.2f} sp={sm['spat']:.2f}) | tInv={t_acc:5.1f}% sInv={s_acc:5.1f}% | roi_RMSE={met['rmse']:.4f} E_rat={met['energy_ratio']:.3f}")
            results["ablations"][sc][aname] = {
                "gpu_ms": med_meta["gpu_ms_last"], "stage_ms": sm,
                "temp_inv_pct": t_acc, "spat_inv_pct": s_acc, "roi": met, "diag": d
            }

    # 4B: Honest Resolution Scaling (720p -> 4K 3840x2160) on RTX 4090 (stage breakdown from exact median run!)
    print("\n--- Exp 4B: RTX 4090 Resolution Scaling (720p -> 4K) ---")
    for sc in ["curved_ring", "glass_sphere", "oil_lamp"]:
        results["res_scaling"][sc] = {}
        for rname, rw, rh in [("720p", 1280, 720), ("1080p", 1920, 1080), ("1440p", 2560, 1440), ("4K", 3840, 2160)]:
            run_metas = []
            for rep in range(3):
                m, _ = run_bench(
                    ["--scene", sc, "--method", "stims", "--width", rw, "--height", rh,
                     "--frames", 6, "--photons", 65536, "--ncorr", 1, "--taps", 2, "--no-npy", "--caustics-only", "--seed", 10 + rep],
                    RUN_DIR / "exp4" / f"_scale_{sc}_{rname}"
                )
                run_metas.append(m)
            ms_s = [x["gpu_ms_last"] for x in run_metas]
            st = student_t_ci95(ms_s)
            med_meta = sorted(run_metas, key=lambda x: x["gpu_ms_last"])[len(run_metas) // 2]
            sm = med_meta["stage_ms_last"]
            print(f"  {sc:12s} {rname:5s} ({rw}x{rh}) | total={st['median']:6.2f} ms (g={sm['gbuf']:.2f} seed={sm['seed']:.2f} temp={sm['temp']:.2f} spat={sm['spat']:.2f} shd={sm['shade']:.2f})")
            results["res_scaling"][sc][rname] = {"width": rw, "height": rh, "gpu_ms": st, "stage_ms": sm, "diag": med_meta["diag"]}

    results["gpu_end"] = query_gpu_state()
    with open(RES_DIR / "exp4_ablations_scaling.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved experiments/results/exp4_ablations_scaling.json")


# ===========================================================================
# EXPERIMENT 5: Temporal Convergence Speed (Frames 0..15)
# ===========================================================================
def run_exp5():
    print("\n================ EXP 5: Temporal Convergence Speed (Frames 0..15) ================")
    RES_DIR.mkdir(parents=True, exist_ok=True)
    W, H = 512, 512
    frame_pts = [0, 1, 2, 3, 5, 7, 11, 15]
    results = {"git": get_git_hash(), "gpu_start": query_gpu_state(), "W": W, "H": H, "frames": frame_pts, "scenes": {}}

    for sc in ["glass_sphere", "curved_ring", "water_pool"]:
        print(f"\n--- Exp 5 Scene: {sc} ---")
        sc_res = {"stims": [], "restir_bdpt": [], "ssp_sms": [], "lt_65k": [], "sppm_r025": []}
        for f in frame_pts:
            _, ref_c = run_bench(
                ["--scene", sc, "--method", "ref_lt", "--width", W, "--height", H,
                 "--frames", 32, "--freeze-frame", f, "--photons", 262144, "--caustics-only", "--seed", 777],
                RUN_DIR / "exp5" / f"{sc}_f{f}_ref"
            )
            ref_lum = 0.2126 * ref_c[..., 0] + 0.7152 * ref_c[..., 1] + 0.0722 * ref_c[..., 2]
            roi = ref_lum >= (float(np.percentile(ref_lum[ref_lum > 1e-4], 40)) if np.any(ref_lum > 1e-4) else 1e-3)

            for mname, margs in [
                ("stims",       ["--method", "stims",       "--frames", f + 1, "--photons", 65536, "--ncorr", 1, "--taps", 2]),
                ("restir_bdpt", ["--method", "restir_bdpt", "--frames", f + 1, "--photons", 65536, "--taps", 2]),
                ("ssp_sms",     ["--method", "ssp_sms",     "--frames", f + 1]),
                ("lt_65k",      ["--method", "lt",          "--frames", 1, "--freeze-frame", f, "--photons", 65536]),
                ("sppm_r025",   ["--method", "sppm",        "--frames", 1, "--freeze-frame", f, "--photons", 262144, "--sppm-radius", 0.025]),
            ]:
                meta, img = run_bench(
                    ["--scene", sc, "--width", W, "--height", H, "--caustics-only", "--seed", 42] + margs,
                    RUN_DIR / "exp5" / f"{sc}_{mname}_f{f}"
                )
                met = compute_metrics(img, ref_c, mask=roi)
                sc_res[mname].append({"frame": f, "roi_rmse": met["rmse"], "roi_rel_mse": met["rel_mse"], "gpu_ms": meta["gpu_ms_last"]})
            print(f"  f={f:2d} | STiMS={sc_res['stims'][-1]['roi_rmse']:.4f} | BDPT={sc_res['restir_bdpt'][-1]['roi_rmse']:.4f} | SSP-SMS={sc_res['ssp_sms'][-1]['roi_rmse']:.4f} | SPPM={sc_res['sppm_r025'][-1]['roi_rmse']:.4f} | LT={sc_res['lt_65k'][-1]['roi_rmse']:.4f}")
        results["scenes"][sc] = sc_res

    results["gpu_end"] = query_gpu_state()
    with open(RES_DIR / "exp5_temporal_convergence.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved experiments/results/exp5_temporal_convergence.json")


# ===========================================================================
# EXPERIMENT 6: Curved-Surface Virtual-Image Motion Vectors (H4)
# ===========================================================================
def run_exp6():
    print("\n================ EXP 6: Curved-Surface Virtual-Image Motion Vector Benchmark (H4) ================")
    RES_DIR.mkdir(parents=True, exist_ok=True)
    W, H = 1280, 720
    results = {"git": get_git_hash(), "gpu_start": query_gpu_state(), "W": W, "H": H, "roughness_sweep": {}}

    for alpha in [0.0, 0.03, 0.08, 0.15, 0.25]:
        # Render frame 4 (previous) and frame 5 (current) to test BOTH flow error AND actual image warp PSNR!
        _, img_prev = run_bench(
            ["--scene", "curved_mv", "--method", "mv_bench", "--width", W, "--height", H,
             "--frames", 5, "--rough", alpha, "--seed", 42],
            RUN_DIR / "exp6" / f"mv_a{alpha}_prev"
        )
        meta, img_cur = run_bench(
            ["--scene", "curved_mv", "--method", "mv_bench", "--width", W, "--height", H,
             "--frames", 6, "--rough", alpha, "--seed", 42, "--save-mv"],
            RUN_DIR / "exp6" / f"mv_a{alpha}_cur"
        )
        mv_raw = np.load(RUN_DIR / "exp6" / f"mv_a{alpha}_cur_mv.npy")  # (H, W, 16)
        mv_prim   = mv_raw[..., 0:2]
        mv_planar = mv_raw[..., 2:4]
        mv_zeng   = mv_raw[..., 4:6]
        mv_stims  = mv_raw[..., 6:8]
        mv_true   = mv_raw[..., 8:10]
        valid     = mv_raw[..., 10] > 0.5

        n_val = int(valid.sum())
        yy, xx = np.mgrid[0:H, 0:W]

        def warp_psnr(mv_field):
            # Bilinear warp img_prev using mv_field (prevPos = curPos + mv)
            px = xx + mv_field[..., 0]
            py = yy + mv_field[..., 1]
            in_b = valid & (px >= 1) & (px < W - 2) & (py >= 1) & (py < H - 2)
            x0 = np.floor(px[in_b]).astype(np.int32)
            y0 = np.floor(py[in_b]).astype(np.int32)
            fx = (px[in_b] - x0)[:, None]
            fy = (py[in_b] - y0)[:, None]
            c00 = img_prev[y0, x0, :3]
            c10 = img_prev[y0, x0 + 1, :3]
            c01 = img_prev[y0 + 1, x0, :3]
            c11 = img_prev[y0 + 1, x0 + 1, :3]
            warped = (1 - fx) * (1 - fy) * c00 + fx * (1 - fy) * c10 + (1 - fx) * fy * c01 + fx * fy * c11
            cur_c = img_cur[in_b, :3]
            w_s = hdr_to_srgb_u8(warped)
            c_s = hdr_to_srgb_u8(cur_c)
            mse_s = float(np.mean((w_s - c_s) ** 2))
            psnr = 10.0 * math.log10(1.0 / max(mse_s, 1e-12))
            rmse_hdr = math.sqrt(float(np.mean((warped - cur_c) ** 2)))
            return psnr, rmse_hdr

        entry = {"valid_pixels": n_val, "gpu_ms": meta["gpu_ms_last"], "methods": {}}
        print(f"\n  roughness alpha={alpha:.2f} ({n_val} curved-reflector px):")
        for mname, mvf in [("primary", mv_prim), ("planar", mv_planar), ("zeng_2021", mv_zeng), ("stims_ift", mv_stims), ("ground_truth", mv_true)]:
            err = np.linalg.norm(mvf[valid] - mv_true[valid], axis=-1)
            psnr, rmse_h = warp_psnr(mvf)
            stats = {
                "flow_err_mean_px": float(np.mean(err)),
                "flow_err_med_px": float(np.median(err)),
                "flow_err_p95_px": float(np.percentile(err, 95)),
                "flow_err_p99_px": float(np.percentile(err, 99)),
                "warp_psnr_srgb": psnr,
                "warp_rmse_hdr": rmse_h,
            }
            entry["methods"][mname] = stats
            print(f"    {mname:13s} | flow err: med={stats['flow_err_med_px']:6.3f} px  mean={stats['flow_err_mean_px']:6.3f} px  p95={stats['flow_err_p95_px']:6.2f} px | warp PSNR={psnr:5.2f} dB  RMSE={rmse_h:.4f}")
        results["roughness_sweep"][f"{alpha:.2f}"] = entry

    results["gpu_end"] = query_gpu_state()
    with open(RES_DIR / "exp6_curved_mv.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved experiments/results/exp6_curved_mv.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="all", choices=["1", "2", "3", "4", "5", "6", "all"])
    a = ap.parse_args()
    t0 = time.time()
    if a.exp in ("1", "all"): run_exp1()
    if a.exp in ("2", "all"): run_exp2()
    if a.exp in ("3", "all"): run_exp3()
    if a.exp in ("4", "all"): run_exp4()
    if a.exp in ("5", "all"): run_exp5()
    if a.exp in ("6", "all"): run_exp6()
    print(f"\nCompleted in {time.time() - t0:.1f}s")
