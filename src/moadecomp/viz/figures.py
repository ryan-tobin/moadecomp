"""Generate publication-grade Figures 1-6 and Tables 1-2 dynamically from hardened results/."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from moadecomp.config import ExperimentConfig
from moadecomp.data.inspect_pie import _as_dataframe, _as_series
from moadecomp.eval.plate_control_audit import _sanitize_json

# Okabe-Ito colorblind-safe palette
OI_BLUE = "#0072B2"
OI_ORANGE = "#E69F00"
OI_GREEN = "#009E73"
OI_VERMILION = "#D55E00"
OI_SKY = "#56B4E9"
OI_PURPLE = "#CC79A7"
OI_GREY = "#7F7F7F"
OI_DARK = "#222222"


def _set_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 8.5,
            "axes.titlesize": 9.3,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.3,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.6,
            "legend.fontsize": 7.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _save_fig(fig: Figure, fig_dir: Path, stem: str) -> list[str]:
    paths: list[str] = []
    for ext in ("png", "pdf"):
        out = fig_dir / f"{stem}.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight")
        paths.append(str(out))
    plt.close(fig)
    return paths


def _panel_label(ax: Axes, label: str) -> None:
    ax.text(
        -0.14,
        1.08,
        label,
        transform=ax.transAxes,
        fontsize=11.5,
        fontweight="bold",
        va="top",
        ha="left",
        color=OI_DARK,
    )


def _fmt_p(p: float | None) -> str:
    if p is None or not np.isfinite(p):
        return "n.a."
    if p < 0.0005:
        return "p < 5e-4"
    if p < 0.001:
        return f"p = {p:.1e}"
    return f"p = {p:.3f}"


def _build_fig1_target_null_mirage(res_dir: Path, fig_dir: Path) -> list[str]:
    """Figure 1: Artifact cleanup, cross-plate control, strata energy, & subspace geometry."""
    tn_audit = _load_json(res_dir / "discovery/target_null_audit_summary.json")
    art = _load_json(res_dir / "discovery/artifact_audit_summary.json")
    plate = _load_json(res_dir / "discovery/plate_control_summary.json")
    prism = _load_json(res_dir / "benchmarks/prism_deconv_summary.json")
    rig = _load_json(res_dir / "rigor/rigor_audit_summary.json")
    plate_csv = pd.read_csv(res_dir / "discovery/plate_control_audit.csv")
    pan_csv = pd.read_csv(res_dir / "benchmarks/pan_atlas_moa_decomposition.csv")

    _ = bool(tn_audit["audit_passed"])
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.4), constrained_layout=True)
    ax_a: Axes = axes[0, 0]
    ax_b: Axes = axes[0, 1]
    ax_c: Axes = axes[1, 0]
    ax_d: Axes = axes[1, 1]

    # Panel A: Artifact cleanup (random unrelated drug cosine & median DEGs)
    stages = [
        "Raw PIE\n(18,151 genes)",
        "Expressed +\nDrug-Centered\n(5,793 genes)",
        "Expressed +\nPlate-Centered\n(5,793 genes)",
    ]
    ec_audit = art["expressed_centered_audit"]
    rand_cos = [
        float(tn_audit["overall_target_null_audit"]["random_unrelated_drug_cosine_median"]),
        float(ec_audit["random_unrelated_centered_cosine_median"]),
        float(plate["strict_cross_plate_dose_pairs"]["random_unrelated_plate_centered_cos_median"]),
    ]
    x_pos = np.arange(len(stages))
    bars = ax_a.bar(x_pos, rand_cos, width=0.56, color=[OI_VERMILION, OI_ORANGE, OI_BLUE])
    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels(stages)
    ax_a.set_ylabel("Median cosine (random unrelated drugs)")
    ax_a.set_ylim(0.0, max(rand_cos) * 1.28)
    ax_a.set_title("Pseudocount & plate baseline inflation removed")
    for b, val in zip(bars, rand_cos, strict=True):
        ax_a.text(
            b.get_x() + b.get_width() / 2.0,
            val + 0.012,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
        )
    ax_a.annotate(
        f"{rand_cos[0] / max(rand_cos[2], 1e-6):.0f}x drop\n(DEGs: "
        f"{int(art['median_degs_drop_all_to_expr01_to_expr05']['all_18151_genes'])}"
        f" -> {int(art['median_degs_drop_all_to_expr01_to_expr05']['expressed_ge_01'])})",
        xy=(2.0, rand_cos[2] + 0.045),
        xytext=(1.12, 0.27),
        arrowprops={"arrowstyle": "->", "color": OI_DARK, "lw": 1.0},
        fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.3", "fc": "#F7F7F7", "ec": OI_GREY, "lw": 0.6},
    )
    _panel_label(ax_a, "a")

    # Panel B: Paired plate-triplet persistence vs cross-triplet salt-replicate collapse
    cp_df = _as_dataframe(plate_csv[_as_series(plate_csv, "cross_plate_doses")])
    cos_vals = _as_series(cp_df, "plate_centered_cross_dose_cos").dropna().to_numpy(dtype=float)
    pers_mask = _as_series(cp_df, "persistent_plate_centered").to_numpy(dtype=bool)
    bins = [float(x) for x in np.linspace(-0.35, 0.85, 25)]
    ax_b.hist(cos_vals[~pers_mask], bins=bins, color=OI_GREY, alpha=0.62, label="Non-persistent")
    ax_b.hist(
        cos_vals[pers_mask],
        bins=bins,
        color=OI_VERMILION,
        alpha=0.84,
        label=f"Persistent ({int(pers_mask.sum())}/{len(cos_vals)} = {pers_mask.mean():.1%})",
    )
    r_med = float(
        plate["strict_cross_plate_dose_pairs"]["random_unrelated_plate_centered_cos_median"]
    )
    salt_med = float(plate["cross_triplet_salt_replicate_summary"]["median"])
    rt_ctrl = plate.get("unpaired_cross_triplet_rt_well_barcode_control", {})
    if "matched_n10_lines" in rt_ctrl:
        well_same = float(
            rt_ctrl["matched_n10_lines"]["cross_triplet_diff_drug_same_well"]["median"]
        )
        well_lbl = f"Unpaired same-well (RT barcode, {well_same:.3f})"
    else:
        well_same = float(
            plate["well_position_cross_triplet_control"]["cross_triplet_diff_drug_same_well"][
                "median"
            ]
        )
        well_lbl = f"Unpaired same-well (RT barcode, {well_same:.3f})"
    sz = plate["strict_zero_union_target_survivors"]
    ax_b.axvline(r_med, color=OI_DARK, ls="--", lw=1.1, label=f"Random median ({r_med:.3f})")
    ax_b.axvline(
        salt_med, color=OI_PURPLE, ls="-.", lw=1.3, label=f"Cross-triplet salts ({salt_med:.3f})"
    )
    ax_b.axvline(well_same, color=OI_BLUE, ls=":", lw=1.3, label=well_lbl)
    ax_b.set_xlabel("Plate-centered cross-dose cosine in target-null lines")
    ax_b.set_ylabel("Number of target-null drugs")
    ax_b.set_title("Paired plate-triplet persistence vs. cross-triplet controls")
    ax_b.text(
        0.97,
        0.48,
        f"Strict-zero (<=0.05) +\nunion-target survivors:\n"
        f"{sz['n_surviving_strict_zero_union_nondiscordant']} / "
        f"{sz['n_orig_cross_plate_persistent']}",
        transform=ax_b.transAxes,
        ha="right",
        va="top",
        fontsize=7.1,
        bbox={"boxstyle": "round,pad=0.3", "fc": "#F7F7F7", "ec": OI_GREY, "lw": 0.6},
    )
    ax_b.legend(frameon=False, loc="upper right", fontsize=6.9)
    _panel_label(ax_b, "b")

    # Panel C: Pan-atlas nuisance energy across strata + QC/RMS-adjusted A/B/C vs D/E p-value
    strata_order = [
        ("A_contrastive_single", "Stratum A\nContrastive"),
        ("B_globally_null_single", "Stratum B\nGlobally null"),
        ("C_multi_target_all_null", "Stratum C\nMulti-null"),
        ("D_ubiquitous_or_mid_single", "Stratum D\nExpr. single"),
        ("E_multi_target_expressed", "Stratum E\nExpr. multi"),
        ("F_unannotated", "Stratum F\nUnannotated"),
    ]
    box_data: list[np.ndarray] = []
    box_labels: list[str] = []
    box_colors = [OI_VERMILION, OI_VERMILION, OI_ORANGE, OI_BLUE, OI_SKY, OI_GREY]
    for s_key, s_lbl in strata_order:
        sub = _as_dataframe(pan_csv[_as_series(pan_csv, "stratum") == s_key])
        vals = _as_series(sub, "mean_nuisance_energy_frac").dropna().to_numpy(dtype=float) * 100.0
        box_data.append(vals)
        box_labels.append(f"{s_lbl}\n(n={len(vals)})")

    bp = ax_c.boxplot(
        box_data,
        patch_artist=True,
        showfliers=False,
        widths=0.55,
        medianprops={"color": OI_DARK, "lw": 1.5},
    )
    for patch, col in zip(bp["boxes"], box_colors, strict=True):
        patch.set_facecolor(col)
        patch.set_alpha(0.72)
    rng = np.random.default_rng(42)
    for i, vals in enumerate(box_data, start=1):
        jitter = rng.uniform(-0.15, 0.15, size=len(vals))
        ax_c.scatter(np.full(len(vals), i) + jitter, vals, s=7, color=OI_DARK, alpha=0.28, lw=0)
    pan_med = float(prism["pan_atlas_median_energy_fractions"]["nuisance_energy_frac"]) * 100.0
    ax_c.axhline(pan_med, color=OI_DARK, ls="--", lw=0.9, alpha=0.7)
    cov_reg = rig["qc_and_well_layout_confounders"]["covariate_adjusted_regression"]
    ax_c.text(
        0.98,
        0.96,
        f"A/B/C vs D/E:\nRaw: {_fmt_p(float(cov_reg['ABC_vs_DE_raw_p']))}\n"
        f"QC+RMS adj: {_fmt_p(float(cov_reg['ABC_vs_DE_after_QC_RMS_p']))}",
        transform=ax_c.transAxes,
        ha="right",
        va="top",
        fontsize=7.0,
        bbox={"boxstyle": "round,pad=0.3", "fc": "#F7F7F7", "ec": OI_GREY, "lw": 0.6},
    )
    ax_c.set_xticks(np.arange(1, len(box_labels) + 1))
    ax_c.set_xticklabels(box_labels, fontsize=7.0)
    ax_c.set_ylabel("5-D target-null nuisance energy (%)")
    ax_c.set_title("Pan-atlas nuisance energy across target strata (379 drugs)")
    _panel_label(ax_c, "c")

    # Panel D: Principal cosines between U_null5 and U_all5 / U_exprDE5 / UMI slope / global mean
    geom = rig["subspace_geometry"]
    # subspace_angles returns angles descending (cosines ascending); reverse for top-1..5 order
    c_all = sorted([float(v) for v in geom["principal_cos_U_null5_vs_U_all5"]], reverse=True)
    c_de = sorted([float(v) for v in geom["principal_cos_U_null5_vs_U_exprDE5"]], reverse=True)
    c_umi = float(geom["principal_cos_U_null5_vs_umi_slope"][0])
    c_gm = float(geom["cos_u_null1_vs_global_mean"])

    xd = np.arange(1, 6)
    wd = 0.34
    ax_d.bar(xd - wd / 2, c_all, width=wd, color=OI_BLUE, label="U_null5 vs U_all5 (all drugs)")
    ax_d.bar(xd + wd / 2, c_de, width=wd, color=OI_SKY, label="U_null5 vs U_exprDE5 (Strata D/E)")
    ax_d.axhline(
        c_gm, color=OI_ORANGE, ls="--", lw=1.3, label=f"u_null1 vs GlobalMean ({c_gm:.3f})"
    )
    ax_d.axhline(
        c_umi, color=OI_VERMILION, ls=":", lw=1.5, label=f"U_null5 vs UMI slope ({c_umi:.3f})"
    )
    for xi, va in zip(xd, c_all, strict=True):
        ax_d.text(
            xi - wd / 2,
            va + 0.02,
            f"{va:.3f}",
            ha="center",
            va="bottom",
            fontsize=6.9,
            fontweight="bold",
        )
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([f"Angle {i}" for i in xd])
    ax_d.set_ylim(0.0, 1.16)
    ax_d.set_ylabel("Principal cosine (1.0 = identical direction)")
    ax_d.set_title("Top atlas PCs are target-independent nuisance")
    ax_d.legend(frameon=False, loc="center right", fontsize=6.9)
    _panel_label(ax_d, "d")

    return _save_fig(fig, fig_dir, "fig1_target_null_mirage")


def _build_fig2_prism_validation(res_dir: Path, fig_dir: Path) -> list[str]:
    """Figure 2: PRISM OOF viability (with within-drug rho) & strict union-target killer audit."""
    prism = _load_json(res_dir / "benchmarks/prism_deconv_summary.json")
    clin = _load_json(res_dir / "validation/clinical_translation_summary.json")

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5), constrained_layout=True)
    ax_a: Axes = axes[0]
    ax_b: Axes = axes[1]

    split_specs = [
        ("cell_line", "Cell line"),
        ("organ", "Organ"),
        ("murcko_scaffold", "Murcko\nscaffold"),
        ("plate_batch", "Plate\nbatch"),
        ("target_family", "Target\nfamily"),
        ("naive_random_audit_only", "Naive\nrandom"),
    ]
    oof = prism["oof_prism_viability_by_split"]
    x = np.arange(len(split_specs))
    w = 0.27

    r_vals = [float(oof[k]["pearson_r"]) for k, _ in split_specs]
    r_lo = [float(oof[k]["pearson_r"]) - float(oof[k]["pearson_r_ci95"][0]) for k, _ in split_specs]
    r_hi = [float(oof[k]["pearson_r_ci95"][1]) - float(oof[k]["pearson_r"]) for k, _ in split_specs]

    auc_vals = [float(oof[k]["cytotoxic_auroc"]) for k, _ in split_specs]
    auc_lo = [
        float(oof[k]["cytotoxic_auroc"]) - float(oof[k]["cytotoxic_auroc_ci95"][0])
        for k, _ in split_specs
    ]
    auc_hi = [
        float(oof[k]["cytotoxic_auroc_ci95"][1]) - float(oof[k]["cytotoxic_auroc"])
        for k, _ in split_specs
    ]
    wd_rhos = [float(oof[k]["within_cytotoxic_drug_median_rho"] or 0.0) for k, _ in split_specs]

    ax_a.bar(
        x - w,
        r_vals,
        width=w,
        color=OI_BLUE,
        yerr=[r_lo, r_hi],
        capsize=2.5,
        error_kw={"lw": 0.8},
        label="Pearson r (95% cluster CI)",
    )
    ax_a.bar(
        x,
        auc_vals,
        width=w,
        color=OI_ORANGE,
        yerr=[auc_lo, auc_hi],
        capsize=2.5,
        error_kw={"lw": 0.8},
        label="Cytotoxic AUROC (LFC <= -1)",
    )
    bars_wd = ax_a.bar(
        x + w,
        wd_rhos,
        width=w,
        color=OI_VERMILION,
        label="Within-cytotoxic-drug median rho",
    )
    for b, val in zip(bars_wd, wd_rhos, strict=True):
        y_txt = val + 0.015 if val >= 0.0 else val - 0.012
        va_txt = "bottom" if val >= 0.0 else "top"
        ax_a.text(
            b.get_x() + b.get_width() / 2.0,
            y_txt,
            f"{val:.3f}",
            ha="center",
            va=va_txt,
            fontsize=6.5,
            color=OI_VERMILION,
            fontweight="bold",
        )
    ax_a.axhline(0.0, color=OI_DARK, lw=0.7)
    ax_a.axhline(0.5, color=OI_GREY, ls="--", lw=0.8, alpha=0.8)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([lbl for _, lbl in split_specs])
    ax_a.set_ylim(-0.08, 0.99)
    ax_a.set_ylabel("Out-of-fold PRISM viability performance")
    ax_a.set_title("PRISM OOF viability: drug-potency vs. within-drug cell rho")
    ax_a.legend(frameon=False, loc="upper right", fontsize=6.9)
    _panel_label(ax_a, "a")

    # Panel B: Strict multi-DB union-target PRISM audit (raw Tahoe-only vs strict union survivors)
    spot = clin["tests_target_null_prism_killers"]["spotlight_target_null_killers_ge3"]
    spot_sorted = sorted(spot, key=lambda d: int(d["max_null_prism_cytotoxic_lines"]))
    names: list[str] = []
    kills: list[int] = []
    colors: list[str] = []
    for d in spot_sorted:
        short = str(d["drug"]).split(" (")[0]
        names.append(
            f"{short} ({d['max_null_prism_cytotoxic_lines']}/{d['max_null_prism_measured']})"
        )
        kills.append(int(d["max_null_prism_cytotoxic_lines"]))
        is_strict = bool(d.get("is_strict_union_null_killer_1_0", False))
        colors.append(OI_VERMILION if is_strict else OI_GREY)

    y = np.arange(len(names))
    bars = ax_b.barh(y, kills, color=colors, height=0.62, alpha=0.88)
    ax_b.set_yticks(y)
    ax_b.set_yticklabels(names, fontsize=8.0)
    ax_b.set_xlabel("Target-null cell lines killed in PRISM (LFC <= -1, >=5 measured)")
    ax_b.set_xlim(0, max(kills, default=5) * 1.48)
    su = prism["strict_union_target_null_audit"]
    ax_b.set_title(
        f"Strict union-target survivors: {su['threshold_1_0']['n_survivors']} (<=1.0) / "
        f"{su['threshold_0_05']['n_survivors']} (<=0.05)"
    )
    for b, d_obj in zip(bars, spot_sorted, strict=True):
        is_strict = bool(d_obj.get("is_strict_union_null_killer_1_0", False))
        bbw = " | BBW" if bool(d_obj["has_bbox"]) else ""
        conc = str(d_obj.get("target_concordance", ""))
        mean_lfc = d_obj.get("mean_null_obs_prism_lfc")
        if is_strict:
            tag = f"Strict union{bbw}"
        elif conc == "discordant":
            tag = f"Discordant target{bbw}"
        elif mean_lfc is not None and float(mean_lfc) > 0.0:
            tag = f"Net growth (mean LFC > 0){bbw}"
        else:
            tag = f"Union-target expressed{bbw}"
        ax_b.text(
            b.get_width() + 0.25,
            b.get_y() + b.get_height() / 2.0,
            tag,
            va="center",
            ha="left",
            fontsize=6.9,
            color=OI_VERMILION if is_strict else OI_DARK,
            fontweight="bold" if is_strict else "normal",
        )
    _panel_label(ax_b, "b")

    return _save_fig(fig, fig_dir, "fig2_prism_viability_validation")


def _lookup_gpu(agg: list[dict[str, Any]], task: str, split: str, loss: str) -> dict[str, Any]:
    for row in agg:
        if row["task"] == task and row["split"] == split and row["loss"] == loss:
            return row
    raise KeyError(f"Missing GPU sweep entry: ({task}, {split}, {loss})")


def _build_fig3_universal_shortcut(res_dir: Path, fig_dir: Path) -> list[str]:
    """Figure 3: Apples-to-apples centered r, energy concentration, & within-fold PDS."""
    sc = _load_json(res_dir / "benchmarks/shortcut_audit_summary.json")
    rig = _load_json(res_dir / "rigor/rigor_audit_summary.json")
    gpu = _load_json(res_dir / "rigor/modal_gpu_sweep_summary.json")
    agg: list[dict[str, Any]] = gpu["aggregated_results"]

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.8), constrained_layout=True)
    ax_a: Axes = axes[0]
    ax_b: Axes = axes[1]
    ax_c: Axes = axes[2]

    r_ridge = sc["drug_shortcut_audit_by_split"]["murcko_scaffold"]
    r_ridge_mb = r_ridge["matched_rank_baselines"]
    r_ridge_shuf = rig["negative_control_label_shuffles"]["by_split"]["murcko_scaffold"]
    cb_ft = _lookup_gpu(agg, "chemberta_finetune", "murcko_scaffold", "finetune_mse")
    cb_mlp = _lookup_gpu(agg, "chemberta_mlp_strict", "murcko_scaffold", "mse")
    cb_shuf = _lookup_gpu(agg, "chemberta_mlp_strict", "murcko_SHUFFLE", "mse")
    mg_mlp = _lookup_gpu(agg, "morgan_mlp_strict", "murcko_scaffold", "mse")
    mg_shuf = _lookup_gpu(agg, "morgan_mlp_strict", "murcko_SHUFFLE", "mse")

    # Panel A: Strictly centered r (Raw vs TargetNull_k5 vs AllDrugs_SVD_k5)
    model_rows = [
        (
            "Ridge",
            float(r_ridge_mb["raw"]["centered_r"]),
            float(r_ridge_mb["TargetNull_k5"]["centered_r"]),
            float(r_ridge_mb["AllDrugs_SVD_k5"]["centered_r"]),
        ),
        (
            "Ridge\n(shuf)",
            float(r_ridge_shuf["raw"]["mean_centered_r"]),
            float(r_ridge_shuf["TargetNull_k5"]["mean_centered_r"]),
            float(r_ridge_shuf["AllDrugs_SVD_k5"]["mean_centered_r"]),
        ),
        (
            "ChemB.\nFT",
            float(cb_ft["r_full_mean"]),
            float(cb_ft["r_residual_centered_mean"]),
            float(cb_ft["r_all_drugs_svd_k5_mean"]),
        ),
        (
            "ChemB.\nMLP",
            float(cb_mlp["r_full_mean"]),
            float(cb_mlp["r_residual_centered_mean"]),
            float(cb_mlp["r_all_drugs_svd_k5_mean"]),
        ),
        (
            "ChemB.\n(shuf)",
            float(cb_shuf["r_full_mean"]),
            float(cb_shuf["r_residual_centered_mean"]),
            float(cb_shuf["r_all_drugs_svd_k5_mean"]),
        ),
        (
            "Morgan\nMLP",
            float(mg_mlp["r_full_mean"]),
            float(mg_mlp["r_residual_centered_mean"]),
            float(mg_mlp["r_all_drugs_svd_k5_mean"]),
        ),
        (
            "Morgan\n(shuf)",
            float(mg_shuf["r_full_mean"]),
            float(mg_shuf["r_residual_centered_mean"]),
            float(mg_shuf["r_all_drugs_svd_k5_mean"]),
        ),
    ]
    x = np.arange(len(model_rows))
    w = 0.27
    ax_a.bar(x - w, [m[1] for m in model_rows], width=w, color=OI_VERMILION, label="Raw r_full")
    ax_a.bar(x, [m[2] for m in model_rows], width=w, color=OI_BLUE, label="TargetNull_k5 r")
    ax_a.bar(x + w, [m[3] for m in model_rows], width=w, color=OI_GREEN, label="AllDrugs_SVD_k5 r")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([m[0] for m in model_rows], fontsize=6.9)
    ax_a.set_ylim(-0.02, 0.56)
    ax_a.axhline(0.0, color=OI_DARK, lw=0.6)
    ax_a.set_ylabel("Centered profile Pearson r (Murcko split)")
    ax_a.set_title("Raw r is 93-95% matched by shuffled labels")
    ax_a.legend(frameon=False, loc="upper right", fontsize=6.9)
    _panel_label(ax_a, "a")

    # Panel B: Predicted vs true 5-D target-null energy concentration
    conc_rows = [
        (
            "Ridge\n(Murcko)",
            float(r_ridge["median_true_nuisance_energy_frac"]),
            float(r_ridge["median_pred_nuisance_energy_frac"]),
        ),
        (
            "Ridge\n(Plate)",
            float(
                sc["drug_shortcut_audit_by_split"]["plate_batch"][
                    "median_true_nuisance_energy_frac"
                ]
            ),
            float(
                sc["drug_shortcut_audit_by_split"]["plate_batch"][
                    "median_pred_nuisance_energy_frac"
                ]
            ),
        ),
        (
            "ChemBERTa\nFT",
            float(cb_ft["true_nuis_E_mean"]),
            float(cb_ft["pred_nuis_E_mean"]),
        ),
        (
            "ChemBERTa\nMLP",
            float(cb_mlp["true_nuis_E_mean"]),
            float(cb_mlp["pred_nuis_E_mean"]),
        ),
        (
            "Morgan\nMLP",
            float(mg_mlp["true_nuis_E_mean"]),
            float(mg_mlp["pred_nuis_E_mean"]),
        ),
    ]
    xb = np.arange(len(conc_rows))
    wb = 0.36
    ax_b.bar(
        xb - wb / 2,
        [c[1] * 100.0 for c in conc_rows],
        width=wb,
        color=OI_GREY,
        label="True 5-D nuisance energy (%)",
    )
    bars_p = ax_b.bar(
        xb + wb / 2,
        [c[2] * 100.0 for c in conc_rows],
        width=wb,
        color=OI_ORANGE,
        label="Predicted 5-D nuisance energy (%)",
    )
    for b, c in zip(bars_p, conc_rows, strict=True):
        ratio = c[2] / max(c[1], 1e-6)
        ax_b.text(
            b.get_x() + b.get_width() / 2.0,
            c[2] * 100.0 + 1.8,
            f"{ratio:.2f}x",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
        )
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([c[0] for c in conc_rows], fontsize=7.0)
    ax_b.set_ylim(0, 120)
    ax_b.set_ylabel("Median energy in 5-D target-null subspace (%)")
    ax_b.set_title("Models over-concentrate energy into nuisance")
    ax_b.legend(frameon=False, loc="upper center", fontsize=7.0)
    _panel_label(ax_b, "b")

    # Panel C: Strictly apples-to-apples within-fold PDS (matched objectives, NO direct swap!)
    cb_tf = _lookup_gpu(agg, "chemberta_mlp_strict", "target_family", "mse")
    cb_pl = _lookup_gpu(agg, "chemberta_mlp_strict", "plate_batch", "mse")
    pds_groups = [
        (
            "Ridge\nMurcko",
            float(r_ridge_mb["raw"]["within_fold_pds"]),
            float(r_ridge_mb["GlobalMeanSub"]["within_fold_pds"]),
            float(r_ridge_mb["GlobalMeanProj_k1"]["within_fold_pds"]),
            float(r_ridge_mb["TargetNull_k5"]["within_fold_pds"]),
            float(r_ridge_mb["AllDrugs_SVD_k5"]["within_fold_pds"]),
        ),
        (
            "ChemB. FT\nMurcko",
            float(cb_ft["pds_full_within_fold_mean"]),
            float(cb_ft["pds_global_mean_sub_within_fold_mean"]),
            float(cb_ft["pds_global_mean_proj_k1_within_fold_mean"]),
            float(cb_ft["pds_residual_within_fold_mean"]),
            float(cb_ft["pds_all_drugs_svd_k5_within_fold_mean"]),
        ),
        (
            "ChemB. MLP\nMurcko",
            float(cb_mlp["pds_full_within_fold_mean"]),
            float(cb_mlp["pds_global_mean_sub_within_fold_mean"]),
            float(cb_mlp["pds_global_mean_proj_k1_within_fold_mean"]),
            float(cb_mlp["pds_residual_within_fold_mean"]),
            float(cb_mlp["pds_all_drugs_svd_k5_within_fold_mean"]),
        ),
        (
            "ChemB. MLP\nTFam",
            float(cb_tf["pds_full_within_fold_mean"]),
            float(cb_tf["pds_global_mean_sub_within_fold_mean"]),
            float(cb_tf["pds_global_mean_proj_k1_within_fold_mean"]),
            float(cb_tf["pds_residual_within_fold_mean"]),
            float(cb_tf["pds_all_drugs_svd_k5_within_fold_mean"]),
        ),
        (
            "ChemB. MLP\nPlate",
            float(cb_pl["pds_full_within_fold_mean"]),
            float(cb_pl["pds_global_mean_sub_within_fold_mean"]),
            float(cb_pl["pds_global_mean_proj_k1_within_fold_mean"]),
            float(cb_pl["pds_residual_within_fold_mean"]),
            float(cb_pl["pds_all_drugs_svd_k5_within_fold_mean"]),
        ),
        (
            "Morgan MLP\nMurcko",
            float(mg_mlp["pds_full_within_fold_mean"]),
            float(mg_mlp["pds_global_mean_sub_within_fold_mean"]),
            float(mg_mlp["pds_global_mean_proj_k1_within_fold_mean"]),
            float(mg_mlp["pds_residual_within_fold_mean"]),
            float(mg_mlp["pds_all_drugs_svd_k5_within_fold_mean"]),
        ),
        (
            "Shuffled\nControls",
            float(cb_shuf["pds_full_within_fold_mean"]),
            float(cb_shuf["pds_global_mean_sub_within_fold_mean"]),
            float(cb_shuf["pds_global_mean_proj_k1_within_fold_mean"]),
            float(cb_shuf["pds_residual_within_fold_mean"]),
            float(cb_shuf["pds_all_drugs_svd_k5_within_fold_mean"]),
        ),
    ]
    xc = np.arange(len(pds_groups))
    wc = 0.16
    specs_c = [
        (-2 * wc, 1, OI_GREY, "Raw"),
        (-wc, 2, OI_ORANGE, "GlobalMeanSub"),
        (0.0, 3, OI_SKY, "GlobalMeanProj_k1"),
        (wc, 4, OI_BLUE, "TargetNull_k5"),
        (2 * wc, 5, OI_GREEN, "AllDrugs_SVD_k5"),
    ]
    for dx, idx_c, col, lbl in specs_c:
        ax_c.bar(xc + dx, [g[idx_c] for g in pds_groups], width=wc, color=col, label=lbl)
    ax_c.axhline(0.50, color=OI_DARK, ls="--", lw=0.9)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([g[0] for g in pds_groups], rotation=22, ha="right", fontsize=6.8)
    ax_c.set_ylim(0.45, 0.64)
    ax_c.set_ylabel("Strict within-fold PDS (matched MSE)")
    ax_c.set_title("Orthogonal projection rescues within-fold PDS")
    ax_c.legend(frameon=False, loc="upper right", ncol=2, fontsize=6.4)
    _panel_label(ax_c, "c")

    return _save_fig(fig, fig_dir, "fig3_universal_shortcut")


def _build_fig4_dose_and_dual_encoder(res_dir: Path, fig_dir: Path) -> list[str]:
    """Figure 4: Dose-response paradox & leak-free dual-encoder split hierarchy."""
    gpu = _load_json(res_dir / "rigor/modal_gpu_sweep_summary.json")
    agg: list[dict[str, Any]] = gpu["aggregated_results"]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6), constrained_layout=True)
    ax_a: Axes = axes[0]
    ax_b: Axes = axes[1]

    doses = ["0.05uM", "0.5uM", "5.0uM"]
    dose_lbls = ["0.05 uM", "0.5 uM", "5.0 uM"]
    rows_d = [
        _lookup_gpu(agg, "multidose_neural_scaling", f"{d}_murcko_scaffold", "chemberta_mse")
        for d in doses
    ]
    r_full_d = [float(r["r_full_mean"]) for r in rows_d]
    pds_raw_d = [float(r["pds_full_within_fold_mean"]) for r in rows_d]
    pds_gm_d = [float(r["pds_global_mean_sub_within_fold_mean"]) for r in rows_d]
    pds_tn_d = [float(r["pds_residual_within_fold_mean"]) for r in rows_d]
    pds_all_d = [float(r["pds_all_drugs_svd_k5_within_fold_mean"]) for r in rows_d]

    xd = np.arange(len(doses))
    ax_a2 = ax_a.twinx()
    ax_a2.spines["top"].set_visible(False)
    l1 = ax_a.plot(
        xd, r_full_d, "-s", color=OI_VERMILION, lw=2.0, ms=6.2, label="Raw Pearson r (falls!)"
    )
    l2 = ax_a2.plot(xd, pds_raw_d, "--o", color=OI_GREY, lw=1.4, ms=5.0, label="Raw PDS")
    l3 = ax_a2.plot(xd, pds_gm_d, ":^", color=OI_ORANGE, lw=1.6, ms=5.5, label="GlobalMeanSub PDS")
    l4 = ax_a2.plot(xd, pds_tn_d, "-D", color=OI_BLUE, lw=2.0, ms=6.0, label="TargetNull_k5 PDS")
    l5 = ax_a2.plot(
        xd, pds_all_d, "-P", color=OI_GREEN, lw=2.0, ms=6.2, label="AllDrugs_SVD_k5 PDS"
    )
    ax_a.set_xticks(xd)
    ax_a.set_xticklabels(dose_lbls)
    ax_a.set_xlabel("Perturbation concentration (ChemBERTa MLP, Murcko split)")
    ax_a.set_ylabel("Raw profile Pearson r", color=OI_VERMILION)
    ax_a2.set_ylabel("Strict within-fold PDS", color=OI_GREEN)
    ax_a.set_ylim(0.34, 0.44)
    ax_a2.set_ylim(0.49, 0.61)
    ax_a.set_title("Dose-response paradox: raw r falls while PDS rises")
    lines = l1 + l2 + l3 + l4 + l5
    ax_a.legend(
        lines, [str(ln.get_label()) for ln in lines], frameon=False, loc="upper center", ncol=2
    )
    _panel_label(ax_a, "a")

    # Panel B: Dual-encoder split hierarchy (zero HVG leakage + within_drug_across_cell_median_r)
    dual_specs = [
        ("dual_encoder_cell_splits", "naive_random_pair", "Naive\nrandom pair"),
        ("dual_encoder_cell_splits", "organ", "Unseen\norgan"),
        ("dual_encoder_cell_splits", "cell_line", "Unseen\ncell line"),
        ("dual_encoder_drug_splits", "murcko_scaffold", "Unseen\nMurcko"),
        ("dual_encoder_drug_splits", "target_family", "Unseen\ntarget fam."),
        ("dual_encoder_drug_splits", "plate_batch", "Unseen\nplate batch"),
        ("dual_encoder_cell_splits", "cell_line_SHUFFLE", "Shuffled\ncontrol"),
    ]
    xb = np.arange(len(dual_specs))
    wb = 0.20
    rows_b = [_lookup_gpu(agg, t, s, "dual_mse") for t, s, _ in dual_specs]
    pds_f = [float(r["pds_full_within_fold_mean"]) for r in rows_b]
    pds_gm = [float(r["pds_global_mean_sub_within_fold_mean"]) for r in rows_b]
    pds_tn = [float(r["pds_residual_within_fold_mean"]) for r in rows_b]
    pds_all = [float(r["pds_all_drugs_svd_k5_within_fold_mean"]) for r in rows_b]
    wd_cell_r = [float(r["within_drug_across_cell_median_r_mean"]) for r in rows_b]
    wd_inter_r = [r.get("within_drug_cell_interaction_r_mean") for r in rows_b]

    ax_b.bar(xb - 1.5 * wb, pds_f, width=wb, color=OI_GREY, label="Raw PDS")
    ax_b.bar(xb - 0.5 * wb, pds_gm, width=wb, color=OI_ORANGE, label="GlobalMeanSub")
    ax_b.bar(xb + 0.5 * wb, pds_tn, width=wb, color=OI_BLUE, label="TargetNull_k5")
    bars_a5 = ax_b.bar(xb + 1.5 * wb, pds_all, width=wb, color=OI_GREEN, label="AllDrugs_SVD_k5")
    ax_b.axhline(0.50, color=OI_DARK, ls="--", lw=0.8)
    ax_b.axvline(2.5, color=OI_VERMILION, ls=":", lw=1.1, alpha=0.8)
    ax_b.text(1.25, 0.955, "Drugs seen in train", ha="center", fontsize=7.2, color=OI_GREY)
    ax_b.text(4.5, 0.74, "Novel drugs held out", ha="center", fontsize=7.2, color=OI_VERMILION)
    for b, wdr, wdi in zip(bars_a5, wd_cell_r, wd_inter_r, strict=True):
        lbl_txt = f"r_c={wdr:.2f}\nint={float(wdi):.2f}" if wdi is not None else f"r_c={wdr:.2f}"
        ax_b.text(
            b.get_x() + b.get_width() / 2.0,
            max(b.get_height(), 0.52) + 0.010,
            lbl_txt,
            ha="center",
            va="bottom",
            fontsize=5.9,
            color=OI_DARK,
        )
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([lbl for _, _, lbl in dual_specs], fontsize=6.9)
    ax_b.set_ylim(0.45, 1.00)
    ax_b.set_ylabel("Strict within-fold PDS (within-drug cell r_c above)")
    ax_b.set_title("Leak-free dual-encoder split hierarchy (in-fold HVGs)")
    ax_b.legend(frameon=False, loc="upper right", ncol=2, fontsize=6.5)
    _panel_label(ax_b, "b")

    return _save_fig(fig, fig_dir, "fig4_dose_paradox_and_dual_encoder")


def _build_fig5_genetic_phenocopy(res_dir: Path, fig_dir: Path) -> list[str]:
    """Figure 5: Salt-collapsed, target-cluster-bootstrapped K562 & RPE1 retrieval + all 17."""
    k562 = _load_json(res_dir / "benchmarks/replogle_k562_ablation_summary.json")
    rpe1 = _load_json(res_dir / "validation/replogle_rpe1_external_summary.json")
    rpe1_dedup = pd.read_csv(res_dir / "validation/replogle_rpe1_dedup_parents.csv")

    fig, axes = plt.subplots(1, 3, figsize=(14.6, 5.6), constrained_layout=True)
    ax_a: Axes = axes[0]
    ax_b: Axes = axes[1]
    ax_c: Axes = axes[2]

    # Panel A: Salt-collapsed, target-cluster-bootstrapped K562 (target_expressing_dedup_parents)
    k_block = k562["oof_target_family_5fold"]["target_expressing_dedup_parents"]
    k_conds = k_block["conditions"]
    k_specs = [
        ("M1 Expr.", "M1_expressed", OI_GREY),
        ("GlobalMeanSub", "GlobalMeanSub", OI_VERMILION),
        ("GM Proj k=1", "GlobalMeanProj_k1", OI_SKY),
        ("TargetNull k=1", "M4_null_proj_k1", OI_ORANGE),
        ("TargetNull k=5", "M4_null_proj_k5", OI_BLUE),
        ("AllDrugs k=1", "AllDrugs_SVD_k1", OI_PURPLE),
        ("AllDrugs k=5", "AllDrugs_SVD_k5", OI_GREEN),
        ("TargetExprDE k=5", "TargetExprDE_k5", "#8C564B"),
    ]
    xa = np.arange(len(k_specs))
    top5_a = [float(k_conds[k]["top5pct_recall"]) * 100.0 for _, k, _ in k_specs]
    mrr_a = [float(k_conds[k]["mrr"]) for _, k, _ in k_specs]
    pct_a = [float(k_conds[k]["mean_pct_rank"]) * 100.0 for _, k, _ in k_specs]
    bars_a = ax_a.bar(xa, top5_a, color=[c for _, _, c in k_specs], width=0.62)
    for b, mv, pv in zip(bars_a, mrr_a, pct_a, strict=True):
        ax_a.text(
            b.get_x() + b.get_width() / 2.0,
            b.get_height() + 0.5,
            f"pct {pv:.0f}%\nMRR\n{mv:.3f}",
            ha="center",
            va="bottom",
            fontsize=6.2,
            color=OI_DARK,
        )
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([lbl for lbl, _, _ in k_specs], rotation=28, ha="right", fontsize=7.0)
    ax_a.set_ylim(0, max(top5_a, default=20.0) * 1.38)
    ax_a.set_ylabel("Top-5% CRISPRi target recall (%)")
    ax_a.set_title(
        f"Replogle K562 OOF (n={k_block['n_unique_parents']} parents, "
        f"{k_block['n_unique_targets']} targets)"
    )
    _panel_label(ax_a, "a")

    # Panel B: Untouched external Replogle RPE1 (active_dedup_parents, 11 target clusters)
    r_block = rpe1["oof_target_family_5fold"]["active_dedup_parents"]
    r_conds = r_block["conditions"]
    r_boot = r_block["cluster_boot_contrasts"]
    r_specs = [
        ("M1 Expr.", "M1_expressed", OI_GREY),
        ("GlobalMeanSub", "GlobalMeanSub", OI_VERMILION),
        ("GM Proj k=1", "GlobalMeanProj_k1", OI_SKY),
        ("TargetNull k=1", "M4_null_proj_k1", OI_ORANGE),
        ("TargetNull k=5", "M4_null_proj_k5", OI_BLUE),
        ("AllDrugs k=5", "AllDrugs_SVD_k5", OI_GREEN),
        ("TargetExprDE k=5", "TargetExprDE_k5", "#8C564B"),
        ("GM+AllC4", "GMSub_plus_AllC4", OI_PURPLE),
    ]
    xb = np.arange(len(r_specs))
    means = [float(r_conds[k]["mean_pct_rank"]) * 100.0 for _, k, _ in r_specs]
    lo = [
        max(0.0, (float(r_conds[k]["mean_pct_rank"]) - float(r_conds[k]["mean_pct_ci95"][0])))
        * 100.0
        for _, k, _ in r_specs
    ]
    hi = [
        max(0.0, (float(r_conds[k]["mean_pct_ci95"][1]) - float(r_conds[k]["mean_pct_rank"])))
        * 100.0
        for _, k, _ in r_specs
    ]
    ax_b.bar(
        xb,
        means,
        color=[c for _, _, c in r_specs],
        width=0.6,
        yerr=[lo, hi],
        capsize=3,
        error_kw={"lw": 0.9},
    )
    ax_b.axhline(50.0, color=OI_DARK, ls="--", lw=0.8)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([lbl for lbl, _, _ in r_specs], rotation=28, ha="right", fontsize=7.0)
    ax_b.set_ylim(25, 99)
    ax_b.set_ylabel("Mean CRISPRi target percentile rank (%)")
    p_all = float(r_boot["AllDrugs_SVD_k5_minus_M1"]["p_two_sided"])
    p_tn = float(r_boot["M4_null_proj_k5_minus_M1"]["p_two_sided"])
    p_diff = float(r_boot["M4_null_proj_k5_minus_AllDrugs_SVD_k5"]["p_two_sided"])
    ax_b.set_title(
        f"Untouched RPE1 OOF (n={r_block['n_unique_parents']} parents, "
        f"{r_block['n_unique_targets']} targets)"
    )
    ax_b.text(
        0.03,
        0.96,
        f"AllDrugs_k5 vs M1: {_fmt_p(p_all)}\n"
        f"TargetNull_k5 vs M1: {_fmt_p(p_tn)}\n"
        f"AllDrugs_k5 vs TargetNull_k5: {_fmt_p(p_diff)}",
        transform=ax_b.transAxes,
        va="top",
        fontsize=6.8,
        bbox={"boxstyle": "round,pad=0.3", "fc": "#F7F7F7", "ec": OI_GREY, "lw": 0.6},
    )
    _panel_label(ax_b, "b")

    # Panel C: ALL active deduplicated RPE1 drugs (ZERO cherry-picking!)
    sub = _as_dataframe(
        rpe1_dedup[
            _as_series(rpe1_dedup, "used_target_expressing_lines").astype(bool)
            & _as_series(rpe1_dedup, "is_crispri_active_rpe1").astype(bool)
        ]
    ).copy()
    sub = sub.sort_values(by=["AllDrugs_SVD_k5_rank"], ascending=False).reset_index(drop=True)

    yc = np.arange(len(sub))
    r_m1 = _as_series(sub, "M1_expressed_rank").to_numpy(dtype=float)
    r_gm = _as_series(sub, "GlobalMeanSub_rank").to_numpy(dtype=float)
    r_tn = _as_series(sub, "M4_null_proj_k5_rank").to_numpy(dtype=float)
    r_all = _as_series(sub, "AllDrugs_SVD_k5_rank").to_numpy(dtype=float)
    for i in range(len(sub)):
        ax_c.plot([r_all[i], r_m1[i]], [yc[i], yc[i]], color=OI_GREY, lw=1.0, zorder=1)
    ax_c.scatter(r_m1, yc, color=OI_GREY, s=26, zorder=2, label="M1 Expressed")
    ax_c.scatter(r_gm, yc, color=OI_VERMILION, marker="s", s=24, zorder=3, label="GlobalMeanSub")
    ax_c.scatter(r_tn, yc, color=OI_BLUE, marker="^", s=30, zorder=4, label="TargetNull_k5")
    ax_c.scatter(r_all, yc, color=OI_GREEN, marker="D", s=32, zorder=5, label="AllDrugs_SVD_k5")
    ax_c.set_xscale("log")
    ax_c.set_xlim(0.7, 3500)
    ax_c.invert_xaxis()
    labels_c = [
        f"{str(d).split(' (')[0]} ({t})"
        for d, t in zip(
            _as_series(sub, "drug").astype(str).tolist(),
            _as_series(sub, "target").astype(str).tolist(),
            strict=True,
        )
    ]
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels(labels_c, fontsize=6.7)
    ax_c.set_xlabel("True target rank out of 2,393 RPE1 targets (right = better)")
    ax_c.set_title(f"ALL {len(sub)} active deduplicated RPE1 drugs")
    ax_c.legend(frameon=False, loc="lower right", fontsize=6.6)
    _panel_label(ax_c, "c")

    return _save_fig(fig, fig_dir, "fig5_genetic_phenocopy_validation")


def _build_fig6_rigor_clinical_audit(res_dir: Path, fig_dir: Path) -> list[str]:
    """Figure 6: Within-fold rank sweep (TargetNull vs AllDrugs), QC regression & clinical."""
    rig = _load_json(res_dir / "rigor/rigor_audit_summary.json")
    clin = _load_json(res_dir / "validation/clinical_translation_summary.json")
    s2 = pd.read_csv(res_dir / "validation/Supplementary_Table_S2_pan_atlas_moadecomp.csv")

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.5), constrained_layout=True)
    ax_a: Axes = axes[0]
    ax_b: Axes = axes[1]
    ax_c: Axes = axes[2]

    # Panel A: Fixed within-fold rank sensitivity k = 0..20 (all 4 basis sources)
    rk_block = rig["rank_sensitivity_murcko_scaffold"]
    rk_tn = rk_block["TargetNull"]
    rk_all = rk_block["AllDrugs_SVD"]
    rk_de = rk_block.get("TargetExprDE_SVD")
    rk_rnd = rk_block.get("RandomSubset85_SVD")
    ks = [0, 1, 2, 3, 5, 10, 20]
    pds_tn = [float(rk_tn[f"k{k}"]["within_fold_pds"]) for k in ks]
    pds_all = [float(rk_all[f"k{k}"]["within_fold_pds"]) for k in ks]
    r_tn = [float(rk_tn[f"k{k}"]["centered_r"]) for k in ks]

    ax_a2 = ax_a.twinx()
    ax_a2.spines["top"].set_visible(False)
    l1 = ax_a.plot(ks, pds_tn, "-o", color=OI_BLUE, lw=2.0, ms=5.5, label="TargetNull_k PDS")
    l2 = ax_a.plot(ks, pds_all, "-D", color=OI_GREEN, lw=2.0, ms=5.2, label="AllDrugs_SVD_k PDS")
    extra_lines: list[Any] = []
    if rk_de is not None:
        pds_de = [float(rk_de[f"k{k}"]["within_fold_pds"]) for k in ks]
        extra_lines.extend(
            ax_a.plot(
                ks, pds_de, "-^", color=OI_ORANGE, lw=1.7, ms=5.0, label="TargetExprDE_SVD_k PDS"
            )
        )
    if rk_rnd is not None:
        pds_rnd = [float(rk_rnd[f"k{k}"]["within_fold_pds"]) for k in ks]
        extra_lines.extend(
            ax_a.plot(
                ks, pds_rnd, ":P", color=OI_PURPLE, lw=1.7, ms=5.0, label="RandomSubset85_k PDS"
            )
        )
    l3 = ax_a2.plot(
        ks, r_tn, "--s", color=OI_VERMILION, lw=1.5, ms=4.8, label="TargetNull_k centered r"
    )
    ax_a.axvline(5, color=OI_GREY, ls=":", lw=1.2)
    ax_a.text(5.4, 0.620, "Default k=5", color=OI_DARK, fontsize=6.9, weight="bold", va="top")
    ax_a.set_xlabel("Projected subspace rank k")
    ax_a.set_ylabel("Strict within-fold PDS (Murcko)", color=OI_BLUE)
    ax_a2.set_ylabel("Centered residual Pearson r", color=OI_VERMILION)
    ax_a.set_title("Within-fold rank sensitivity (k = 0..20)")
    lines = l1 + l2 + extra_lines + l3
    ax_a.legend(
        lines,
        [str(ln.get_label()) for ln in lines],
        frameon=True,
        facecolor="#FFFFFF",
        framealpha=0.88,
        edgecolor=OI_GREY,
        loc="center right",
        bbox_to_anchor=(0.99, 0.44),
        fontsize=6.2,
    )
    _panel_label(ax_a, "a")

    # Panel B: Well-order vs QC confounders + stereo-dedup clinical QC+RMS OLS adjustment
    qc = rig["qc_and_well_layout_confounders"]["correlations"]
    clin_adj = clin["tests_all_mapped_parents"]["approved_vs_investigational_qc_rms_adjusted"]
    qc_specs = [
        ("mean_well_order", "Physical well\norder"),
        ("mean_pcnt_mito", "Mitochondrial\nread %"),
        ("mean_gene_count", "Detected gene\ncount"),
        ("mean_tscp_count", "Total UMI\ncount"),
    ]
    rhos = [float(qc[k]["spearman_rho"]) for k, _ in qc_specs]
    pvals = [float(qc[k]["p_value"]) for k, _ in qc_specs]
    yb = np.arange(len(qc_specs))
    cols_b = [
        OI_GREY if p >= 0.05 else OI_ORANGE if rho < 0.2 else OI_BLUE
        for rho, p in zip(rhos, pvals, strict=True)
    ]
    bars_b = ax_b.barh(yb, rhos, color=cols_b, height=0.55)
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([lbl for _, lbl in qc_specs], fontsize=8.0)
    ax_b.set_xlim(0, 0.80)
    ax_b.set_xlabel("Spearman rho with drug target-null energy fraction")
    ax_b.set_title("QC/RMS confounding & covariate adjustment")
    for b, rho, p in zip(bars_b, rhos, pvals, strict=True):
        ax_b.text(
            rho + 0.015,
            b.get_y() + b.get_height() / 2.0,
            f"rho={rho:.2f} ({_fmt_p(p)})",
            va="center",
            ha="left",
            fontsize=7.0,
        )
    ax_b.text(
        0.97,
        0.06,
        f"Mapped parents (n={clin_adj['n_parents']}):\n"
        f"OLS R2(UMI,genes,RMS)={clin_adj['r2']:.2f}\n"
        f"Approved vs Investigational:\n"
        f"  Raw: {_fmt_p(float(clin_adj['raw_p']))}\n"
        f"  QC+RMS adj: {_fmt_p(float(clin_adj['adj_p']))}",
        transform=ax_b.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.6,
        bbox={"boxstyle": "round,pad=0.3", "fc": "#F7F7F7", "ec": OI_GREY, "lw": 0.6},
    )
    _panel_label(ax_b, "b")

    # Panel C: Fixed clinical safety boundary (deduplicated by parent_stereo_id + approval union)
    mapped = _as_dataframe(s2[_as_series(s2, "chembl_id").fillna("").astype(str) != ""])
    p_agg = mapped.groupby("parent_stereo_id", as_index=False).agg(
        mean_nuis=("mean_nuisance_energy_frac", "mean"),
        is_appr=("is_approved_union", "max"),
        has_safe=("has_safety_warning_or_withdrawn", "first"),
    )
    if not isinstance(p_agg, pd.DataFrame):
        raise TypeError(f"Expected DataFrame from groupby.agg, got {type(p_agg).__name__}")
    inv_vals = (
        _as_series(
            _as_dataframe(p_agg[~_as_series(p_agg, "is_appr").astype(bool)]), "mean_nuis"
        ).to_numpy(dtype=float)
        * 100.0
    )
    appr_clean = (
        _as_series(
            _as_dataframe(
                p_agg[
                    _as_series(p_agg, "is_appr").astype(bool)
                    & (~_as_series(p_agg, "has_safe").astype(bool))
                ]
            ),
            "mean_nuis",
        ).to_numpy(dtype=float)
        * 100.0
    )
    appr_warn = (
        _as_series(
            _as_dataframe(
                p_agg[
                    _as_series(p_agg, "is_appr").astype(bool)
                    & _as_series(p_agg, "has_safe").astype(bool)
                ]
            ),
            "mean_nuis",
        ).to_numpy(dtype=float)
        * 100.0
    )
    c_data = [inv_vals, appr_clean, appr_warn]
    c_labels = [
        f"Investigational\n(n={len(inv_vals)})",
        f"Approved\n(no warning, n={len(appr_clean)})",
        f"Approved\n(BBW/withdrawn, n={len(appr_warn)})",
    ]
    bp_c = ax_c.boxplot(
        c_data,
        patch_artist=True,
        showfliers=False,
        widths=0.52,
        medianprops={"color": OI_DARK, "lw": 1.5},
    )
    for patch, col in zip(bp_c["boxes"], [OI_SKY, OI_BLUE, OI_VERMILION], strict=True):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    p_appr_raw = float(clin_adj["raw_p"])
    p_appr_adj = float(clin_adj["adj_p"])
    p_warn = float(
        clin["tests_approved_parents_only"]["nuis_frac_safety_warning_vs_none"]["p_two_sided"]
    )
    ax_c.set_xticks([1, 2, 3])
    ax_c.set_xticklabels(c_labels, fontsize=7.0)
    ax_c.set_ylabel("5-D target-null nuisance energy (%)")
    ax_c.set_ylim(2, 54)
    ax_c.set_title("Clinical safety boundary (stereo-dedup parents)")
    ax_c.text(
        0.04,
        0.95,
        f"Approved vs Investigational:\n"
        f"  Raw {_fmt_p(p_appr_raw)} | QC+RMS adj {_fmt_p(p_appr_adj)}\n"
        f"Approved BBW/WD vs Clean: {_fmt_p(p_warn)}",
        transform=ax_c.transAxes,
        va="top",
        fontsize=6.6,
        bbox={"boxstyle": "round,pad=0.3", "fc": "#F7F7F7", "ec": OI_GREY, "lw": 0.6},
    )
    _panel_label(ax_c, "c")

    return _save_fig(fig, fig_dir, "fig6_rigor_clinical_audit")


def _export_summary_tables(res_dir: Path, tab_dir: Path) -> dict[str, str]:
    """Export dynamically generated Main Tables 1 and 2 as CSV and GitHub Markdown."""
    tab_dir.mkdir(parents=True, exist_ok=True)
    sc = _load_json(res_dir / "benchmarks/shortcut_audit_summary.json")
    gpu = _load_json(res_dir / "rigor/modal_gpu_sweep_summary.json")
    k562 = _load_json(res_dir / "benchmarks/replogle_k562_ablation_summary.json")
    rpe1 = _load_json(res_dir / "validation/replogle_rpe1_external_summary.json")
    agg: list[dict[str, Any]] = gpu["aggregated_results"]

    # Table 1: Perturbation-prediction shortcut & strict within-fold PDS benchmark
    t1_rows: list[dict[str, Any]] = []
    for split_k in ("murcko_scaffold", "target_family", "plate_batch", "naive_random_audit_only"):
        r = sc["drug_shortcut_audit_by_split"][split_k]
        mb = r["matched_rank_baselines"]
        t1_rows.append(
            {
                "Model": "Morgan Ridge",
                "Split": split_k.replace("_audit_only", ""),
                "Loss": "ridge_l2",
                "r_full": mb["raw"]["centered_r"],
                "r_TargetNull_k5": mb["TargetNull_k5"]["centered_r"],
                "r_AllDrugs_k5": mb["AllDrugs_SVD_k5"]["centered_r"],
                "Overconc_ratio": r["shortcut_overconcentration_ratio"],
                "PDS_raw": mb["raw"]["within_fold_pds"],
                "PDS_GlobalMeanSub": mb["GlobalMeanSub"]["within_fold_pds"],
                "PDS_GlobalMeanProj_k1": mb["GlobalMeanProj_k1"]["within_fold_pds"],
                "PDS_TargetNull_k5": mb["TargetNull_k5"]["within_fold_pds"],
                "PDS_AllDrugs_SVD_k5": mb["AllDrugs_SVD_k5"]["within_fold_pds"],
                "WithinDrug_Cell_r": None,
                "WithinDrug_Cell_Interaction_r": None,
                "Dummy_CellMean_WithinDrug_r": None,
            }
        )

    gpu_picks = [
        ("ChemBERTa-2 Fine-Tuned", "chemberta_finetune", "murcko_scaffold", "finetune_mse"),
        ("ChemBERTa-2 Fine-Tuned", "chemberta_finetune", "target_family", "finetune_mse"),
        ("ChemBERTa-2 Fine-Tuned", "chemberta_finetune", "plate_batch", "finetune_mse"),
        ("ChemBERTa-2 MLP", "chemberta_mlp_strict", "murcko_scaffold", "mse"),
        ("ChemBERTa-2 MLP", "chemberta_mlp_strict", "target_family", "mse"),
        ("ChemBERTa-2 MLP", "chemberta_mlp_strict", "plate_batch", "mse"),
        ("ChemBERTa-2 MLP", "chemberta_mlp_strict", "naive_random", "mse"),
        ("ChemBERTa-2 MLP (SHUFFLE)", "chemberta_mlp_strict", "murcko_SHUFFLE", "mse"),
        ("Morgan MLP", "morgan_mlp_strict", "murcko_scaffold", "mse"),
        ("Morgan MLP (SHUFFLE)", "morgan_mlp_strict", "murcko_SHUFFLE", "mse"),
        ("Dual Encoder", "dual_encoder_drug_splits", "murcko_scaffold", "dual_mse"),
        ("Dual Encoder", "dual_encoder_drug_splits", "target_family", "dual_mse"),
        ("Dual Encoder", "dual_encoder_drug_splits", "plate_batch", "dual_mse"),
        ("Dual Encoder", "dual_encoder_cell_splits", "cell_line", "dual_mse"),
        ("Dual Encoder", "dual_encoder_cell_splits", "organ", "dual_mse"),
        ("Dual Encoder", "dual_encoder_cell_splits", "naive_random_pair", "dual_mse"),
        ("Dual Encoder (SHUFFLE)", "dual_encoder_cell_splits", "cell_line_SHUFFLE", "dual_mse"),
    ]
    for label, task, split, loss in gpu_picks:
        g = _lookup_gpu(agg, task, split, loss)
        t1_rows.append(
            {
                "Model": label,
                "Split": split,
                "Loss": loss,
                "r_full": g["r_full_mean"],
                "r_TargetNull_k5": g["r_residual_centered_mean"],
                "r_AllDrugs_k5": g.get("r_all_drugs_svd_k5_mean"),
                "Overconc_ratio": g["overconcentration_ratio_mean"],
                "PDS_raw": g["pds_full_within_fold_mean"],
                "PDS_GlobalMeanSub": g.get("pds_global_mean_sub_within_fold_mean"),
                "PDS_GlobalMeanProj_k1": g.get("pds_global_mean_proj_k1_within_fold_mean"),
                "PDS_TargetNull_k5": g["pds_residual_within_fold_mean"],
                "PDS_AllDrugs_SVD_k5": g.get("pds_all_drugs_svd_k5_within_fold_mean"),
                "WithinDrug_Cell_r": g.get("within_drug_across_cell_median_r_mean"),
                "WithinDrug_Cell_Interaction_r": g.get("within_drug_cell_interaction_r_mean"),
                "Dummy_CellMean_WithinDrug_r": g.get("dummy_cell_mean_within_drug_r_mean"),
            }
        )
    t1_df = pd.DataFrame(t1_rows)
    t1_csv = tab_dir / "Table1_shortcut_and_pds_benchmark.csv"
    t1_md = tab_dir / "Table1_shortcut_and_pds_benchmark.md"
    t1_df.to_csv(t1_csv, index=False)
    t1_md.write_text(_df_to_markdown(t1_df), encoding="utf-8")

    # Table 2: Salt-collapsed, target-cluster-bootstrapped Replogle K562 & RPE1 retrieval
    t2_rows: list[dict[str, Any]] = []
    t2_conds = (
        "M0_raw",
        "M1_expressed",
        "GlobalMeanSub",
        "GlobalMeanProj_k1",
        "UMI_Slope_Proj_k1",
        "M4_null_proj_k1",
        "M4_null_proj_k5",
        "AllDrugs_SVD_k1",
        "AllDrugs_SVD_k5",
        "TargetExprDE_k5",
        "GMSub_plus_NullC4",
        "GMSub_plus_AllC4",
        "M5_prism_viab_proj",
        "M6_joint_k5",
    )
    cohorts = [
        (
            "K562 OOF target-expressing",
            k562["oof_target_family_5fold"]["target_expressing_dedup_parents"],
        ),
        ("K562 OOF CRISPRi-active", k562["oof_target_family_5fold"]["active_dedup_parents"]),
        ("RPE1 OOF all dedup", rpe1["oof_target_family_5fold"]["all_dedup_parents"]),
        ("RPE1 OOF CRISPRi-active", rpe1["oof_target_family_5fold"]["active_dedup_parents"]),
        (
            "RPE1 Frozen CRISPRi-active",
            rpe1["frozen_full_tahoe_deployment"]["active_dedup_parents"],
        ),
    ]
    for cohort_lbl, block in cohorts:
        conds = block["conditions"]
        contrasts = block["cluster_boot_contrasts"]
        for cname in t2_conds:
            if cname not in conds:
                continue
            m = conds[cname]
            c_m0 = f"{cname}_minus_M0"
            c_m1 = f"{cname}_minus_M1"
            p_m0 = contrasts[c_m0]["p_two_sided"] if c_m0 in contrasts else None
            q_m0 = contrasts[c_m0].get("bh_q") if c_m0 in contrasts else None
            p_m1 = contrasts[c_m1]["p_two_sided"] if c_m1 in contrasts else None
            q_m1 = contrasts[c_m1].get("bh_q") if c_m1 in contrasts else None
            t2_rows.append(
                {
                    "Cohort": cohort_lbl,
                    "Condition": cname,
                    "n_parents": m["n_drugs"],
                    "n_targets": m["n_unique_targets"],
                    "Mean_Pct": m["mean_pct_rank"],
                    "CI95_lo": m["mean_pct_ci95"][0],
                    "CI95_hi": m["mean_pct_ci95"][1],
                    "Top5_Pct": m["top5pct_recall"],
                    "MRR": m["mrr"],
                    "p_vs_M0": p_m0,
                    "q_vs_M0": q_m0,
                    "p_vs_M1": p_m1,
                    "q_vs_M1": q_m1,
                }
            )

    t2_df = pd.DataFrame(t2_rows)
    t2_csv = tab_dir / "Table2_cross_modality_retrieval.csv"
    t2_md = tab_dir / "Table2_cross_modality_retrieval.md"
    t2_df.to_csv(t2_csv, index=False)
    t2_md.write_text(_df_to_markdown(t2_df), encoding="utf-8")

    return {
        "table1_csv": str(t1_csv),
        "table1_md": str(t1_md),
        "table2_csv": str(t2_csv),
        "table2_md": str(t2_md),
    }


def _df_to_markdown(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns.tolist()]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for row in df.itertuples(index=False, name=None):
        cells = ["" if pd.isna(v) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def generate_all_figures_and_tables(cfg: ExperimentConfig) -> dict[str, Any]:
    """Generate all 6 publication figures (PNG + PDF) and 2 main tables dynamically."""
    _set_pub_style()
    res_dir = cfg.paths.results_dir
    fig_dir = res_dir / "figures"
    tab_dir = res_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    outputs: dict[str, Any] = {
        "figures": {
            "fig1": _build_fig1_target_null_mirage(res_dir, fig_dir),
            "fig2": _build_fig2_prism_validation(res_dir, fig_dir),
            "fig3": _build_fig3_universal_shortcut(res_dir, fig_dir),
            "fig4": _build_fig4_dose_and_dual_encoder(res_dir, fig_dir),
            "fig5": _build_fig5_genetic_phenocopy(res_dir, fig_dir),
            "fig6": _build_fig6_rigor_clinical_audit(res_dir, fig_dir),
        },
        "tables": _export_summary_tables(res_dir, tab_dir),
    }
    manifest_path = fig_dir / "figures_manifest.json"
    manifest_path.write_text(
        json.dumps(_sanitize_json(outputs), indent=2, allow_nan=False), encoding="utf-8"
    )
    return outputs
