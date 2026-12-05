"""Generate publication-grade Figures 1-6 and Tables 1-2 dynamically from results/."""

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
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.5,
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
    """Figure 1: Target-null mirage cleanup, cross-plate persistence, energy split, & SVD."""
    tn_audit = _load_json(res_dir / "discovery/target_null_audit_summary.json")
    art = _load_json(res_dir / "discovery/artifact_audit_summary.json")
    plate = _load_json(res_dir / "discovery/plate_control_summary.json")
    prism = _load_json(res_dir / "benchmarks/prism_deconv_summary.json")
    plate_csv = pd.read_csv(res_dir / "discovery/plate_control_audit.csv")
    pan_csv = pd.read_csv(res_dir / "benchmarks/pan_atlas_moa_decomposition.csv")

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2), constrained_layout=True)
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
    rand_cos = [
        float(tn_audit["overall_target_null_audit"]["random_unrelated_drug_cosine_median"]),
        float(art["expressed_centered_gate2"]["random_unrelated_centered_cosine_median"]),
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
        f"36x drop\n(DEGs: "
        f"{int(art['median_degs_drop_all_to_expr01_to_expr05']['all_18151_genes'])}"
        f" -> {int(art['median_degs_drop_all_to_expr01_to_expr05']['expressed_ge_01'])})",
        xy=(2.0, rand_cos[2] + 0.045),
        xytext=(1.15, 0.28),
        arrowprops={"arrowstyle": "->", "color": OI_DARK, "lw": 1.0},
        fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.3", "fc": "#F7F7F7", "ec": OI_GREY, "lw": 0.6},
    )
    _panel_label(ax_a, "a")

    # Panel B: Cross-plate target-null cosine distribution (Strata A/B/C)
    cp_df = _as_dataframe(plate_csv[_as_series(plate_csv, "cross_plate_doses")])
    cos_vals = _as_series(cp_df, "plate_centered_cross_dose_cos").dropna().to_numpy(dtype=float)
    pers_mask = _as_series(cp_df, "persistent_plate_centered").to_numpy(dtype=bool)
    bins = [float(x) for x in np.linspace(-0.35, 0.85, 25)]
    ax_b.hist(cos_vals[~pers_mask], bins=bins, color=OI_GREY, alpha=0.65, label="Non-persistent")
    ax_b.hist(
        cos_vals[pers_mask],
        bins=bins,
        color=OI_VERMILION,
        alpha=0.85,
        label=f"Persistent ({int(pers_mask.sum())}/{len(cos_vals)} = {pers_mask.mean():.1%})",
    )
    r_med = float(
        plate["strict_cross_plate_dose_pairs"]["random_unrelated_plate_centered_cos_median"]
    )
    r_p90 = float(plate["strict_cross_plate_dose_pairs"]["random_unrelated_plate_centered_cos_p90"])
    s_med = float(plate["strict_cross_plate_dose_pairs"]["median_plate_centered_cos"])
    ax_b.axvline(r_med, color=OI_DARK, ls="--", lw=1.1, label=f"Random median ({r_med:.3f})")
    ax_b.axvline(r_p90, color=OI_BLUE, ls=":", lw=1.3, label=f"Random 90th pct ({r_p90:.3f})")
    ax_b.set_xlabel("Cross-plate, cross-dose cosine in target-null lines")
    ax_b.set_ylabel("Number of target-null drugs")
    ax_b.set_title(
        f"Strictly cross-plate target-null persistence ({s_med / max(r_med, 1e-6):.1f}x random)"
    )
    ax_b.legend(frameon=False, loc="upper right")
    _panel_label(ax_b, "b")

    # Panel C: Pan-atlas nuisance energy fraction across target-expression strata
    strata_order = [
        ("A_contrastive_single", "Stratum A\nContrastive\nsingle-target"),
        ("B_globally_null_single", "Stratum B\nGlobally null\nsingle-target"),
        ("C_multi_target_all_null", "Stratum C\nMulti-target\nall-null"),
        ("D_ubiquitous_or_mid_single", "Stratum D\nExpressed\nsingle-target"),
        ("E_multi_target_expressed", "Stratum E\nExpressed\nmulti-target"),
        ("F_unannotated", "Stratum F\nUnannotated\ntargets"),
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
    ax_c.set_xticks(np.arange(1, len(box_labels) + 1))
    ax_c.set_xticklabels(box_labels, fontsize=7.0)
    ax_c.set_ylabel("5-D target-null nuisance energy (%)")
    ax_c.set_title("Pan-atlas MoA nuisance energy across target strata (379 drugs)")
    _panel_label(ax_c, "c")

    # Panel D: Cross-plate SVD cumulative variance + biological program annotations
    svd = plate["strict_cross_plate_svd"]
    ks = [1, 3, 5, 10]
    cum_var = [
        float(svd["pc1_var_frac"]) * 100.0,
        float(svd["pc1_to_3_cum_var"]) * 100.0,
        float(svd["pc1_to_5_cum_var"]) * 100.0,
        float(svd["pc1_to_10_cum_var"]) * 100.0,
    ]
    ax_d.plot(ks, cum_var, "-o", color=OI_BLUE, lw=2.0, ms=6.5)
    ax_d.fill_between(ks, 0, cum_var, color=OI_SKY, alpha=0.22)
    for k_v, cv in zip(ks, cum_var, strict=True):
        ax_d.text(
            k_v, cv + 3.0, f"{cv:.1f}%", ha="center", va="bottom", fontsize=8.0, weight="bold"
        )
    ax_d.set_xticks(ks)
    ax_d.set_xticklabels([f"PC1-{k}" if k > 1 else "PC1" for k in ks])
    ax_d.set_ylim(0, 105)
    ax_d.set_xlabel("Target-null principal components (cross-plate SVD)")
    ax_d.set_ylabel("Cumulative variance explained (%)")
    ax_d.set_title(f"Low-rank target-null stress subspace (n={svd['n_profiles']} drugs)")
    pc1_pos = ", ".join(svd["pc1_top_genes"]["pos"][:5])
    pc2_pos = ", ".join(svd["pc2_top_genes"]["pos"][:4])
    pc2_neg = ", ".join(svd["pc2_top_genes"]["neg"][:5])
    ax_d.text(
        0.04,
        0.10,
        f"PC1+ (Type-I IFN / ISG): {pc1_pos}\n"
        f"PC2+ (Mito / lipid): {pc2_pos}\n"
        f"PC2- (OXPHOS / redox): {pc2_neg}",
        transform=ax_d.transAxes,
        fontsize=7.2,
        va="bottom",
        bbox={"boxstyle": "round,pad=0.35", "fc": "#F7F7F7", "ec": OI_GREY, "lw": 0.6},
    )
    _panel_label(ax_d, "d")

    return _save_fig(fig, fig_dir, "fig1_target_null_mirage")


def _build_fig2_prism_validation(res_dir: Path, fig_dir: Path) -> list[str]:
    """Figure 2: Orthogonal PRISM OOF viability prediction & target-null single-line killers."""
    prism = _load_json(res_dir / "benchmarks/prism_deconv_summary.json")
    clin = _load_json(res_dir / "validation/clinical_translation_summary.json")

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), constrained_layout=True)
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
    w = 0.36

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

    ax_a.bar(
        x - w / 2,
        r_vals,
        width=w,
        color=OI_BLUE,
        yerr=[r_lo, r_hi],
        capsize=3,
        error_kw={"lw": 0.9},
        label="Pearson r (95% cluster CI)",
    )
    ax_a.bar(
        x + w / 2,
        auc_vals,
        width=w,
        color=OI_ORANGE,
        yerr=[auc_lo, auc_hi],
        capsize=3,
        error_kw={"lw": 0.9},
        label="Cytotoxic AUROC (LFC <= -1)",
    )
    ax_a.axhline(0.5, color=OI_GREY, ls="--", lw=0.8, alpha=0.8)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([lbl for _, lbl in split_specs])
    ax_a.set_ylim(0.0, 0.98)
    ax_a.set_ylabel("Out-of-fold PRISM viability performance")
    ax_a.set_title("Orthogonal single-line PRISM viability prediction (11,293 pairs)")
    ax_a.legend(frameon=False, loc="upper right")
    _panel_label(ax_a, "a")

    # Panel B: Target-null PRISM cytotoxic spotlight annotated with FDA black-box warnings
    spot = clin["tests_target_null_prism_killers"]["spotlight_target_null_killers_ge3"]
    spot_sorted = sorted(spot, key=lambda d: int(d["max_null_prism_cytotoxic_lines"]))
    names = []
    kills = []
    meas = []
    colors = []
    for d in spot_sorted:
        short = str(d["drug"]).split(" (")[0]
        names.append(
            f"{short} ({d['max_null_prism_cytotoxic_lines']}/{d['max_null_prism_measured']})"
        )
        kills.append(int(d["max_null_prism_cytotoxic_lines"]))
        meas.append(int(d["max_null_prism_measured"]))
        colors.append(OI_VERMILION if bool(d["has_bbox"]) else OI_BLUE)

    y = np.arange(len(names))
    bars = ax_b.barh(y, kills, color=colors, height=0.62, alpha=0.88)
    ax_b.set_yticks(y)
    ax_b.set_yticklabels(names, fontsize=8.0)
    ax_b.set_xlabel("Target-null cell lines killed in single-line PRISM (LFC <= -1)")
    ax_b.set_xlim(0, max(kills) * 1.32)
    ax_b.set_title("Drugs killing >=3 target-null lines in independent PRISM")
    for b, d_obj in zip(bars, spot_sorted, strict=True):
        tag = "FDA Black-Box" if bool(d_obj["has_bbox"]) else f"nuis={d_obj['mean_nuis_frac']:.0%}"
        ax_b.text(
            b.get_width() + 0.3,
            b.get_y() + b.get_height() / 2.0,
            tag,
            va="center",
            ha="left",
            fontsize=7.3,
            color=OI_VERMILION if bool(d_obj["has_bbox"]) else OI_DARK,
            fontweight="bold" if bool(d_obj["has_bbox"]) else "normal",
        )
    _panel_label(ax_b, "b")

    return _save_fig(fig, fig_dir, "fig2_prism_viability_validation")


def _lookup_gpu(agg: list[dict[str, Any]], task: str, split: str, loss: str) -> dict[str, Any]:
    for row in agg:
        if row["task"] == task and row["split"] == split and row["loss"] == loss:
            return row
    raise KeyError(f"Missing GPU sweep entry: ({task}, {split}, {loss})")


def _build_fig3_universal_shortcut(res_dir: Path, fig_dir: Path) -> list[str]:
    """Figure 3: Universal target-null shortcut across linear, neural & foundation models."""
    sc = _load_json(res_dir / "benchmarks/shortcut_audit_summary.json")
    rig = _load_json(res_dir / "rigor/rigor_audit_summary.json")
    gpu = _load_json(res_dir / "rigor/modal_gpu_sweep_summary.json")
    agg: list[dict[str, Any]] = gpu["aggregated_results"]

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.7), constrained_layout=True)
    ax_a: Axes = axes[0]
    ax_b: Axes = axes[1]
    ax_c: Axes = axes[2]

    # Panel A: r_full vs r_residual on Murcko scaffold split (real + label-shuffled controls)
    r_ridge = sc["drug_shortcut_audit_by_split"]["murcko_scaffold"]
    r_ridge_shuf = rig["negative_control_label_shuffles"]
    cb_ft = _lookup_gpu(agg, "chemberta_finetune", "murcko_scaffold", "finetune_mse")
    cb_mlp = _lookup_gpu(agg, "chemberta_mlp_strict", "murcko_scaffold", "cos_mse")
    cb_shuf = _lookup_gpu(agg, "chemberta_mlp_strict", "murcko_SHUFFLE", "mse")
    mg_mlp = _lookup_gpu(agg, "morgan_mlp_strict", "murcko_scaffold", "mse")
    mg_shuf = _lookup_gpu(agg, "morgan_mlp_strict", "murcko_SHUFFLE", "mse")

    model_rows = [
        (
            "Ridge\n(Morgan)",
            float(r_ridge["pearson_r_Y_full"]),
            float(r_ridge["pearson_r_Y_residual_from_full"]),
        ),
        (
            "Ridge\n(shuf)",
            float(r_ridge_shuf["mean_r_full_shuffled"]),
            float(r_ridge_shuf["mean_r_residual_shuffled"]),
        ),
        (
            "ChemB.\nFT",
            float(cb_ft["r_full_mean"]),
            float(cb_ft["r_residual_centered_mean"]),
        ),
        ("ChemB.\nMLP", float(cb_mlp["r_full_mean"]), float(cb_mlp["r_residual_centered_mean"])),
        (
            "ChemB.\n(shuf)",
            float(cb_shuf["r_full_mean"]),
            float(cb_shuf["r_residual_centered_mean"]),
        ),
        ("Morgan\nMLP", float(mg_mlp["r_full_mean"]), float(mg_mlp["r_residual_centered_mean"])),
        (
            "Morgan\n(shuf)",
            float(mg_shuf["r_full_mean"]),
            float(mg_shuf["r_residual_centered_mean"]),
        ),
    ]
    x = np.arange(len(model_rows))
    w = 0.37
    ax_a.bar(x - w / 2, [m[1] for m in model_rows], width=w, color=OI_VERMILION, label="Raw r_full")
    ax_a.bar(
        x + w / 2,
        [m[2] for m in model_rows],
        width=w,
        color=OI_BLUE,
        label="moadecomp r_residual",
    )
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([m[0] for m in model_rows], fontsize=6.9)
    ax_a.set_ylim(0.0, 0.56)
    ax_a.set_ylabel("Mean profile Pearson r (Murcko split)")
    ax_a.set_title("Raw r is 93-95% matched by shuffled labels")
    ax_a.legend(frameon=False, loc="upper right")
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
            "ChemBERTa\nFT (Murcko)",
            float(cb_ft["true_nuis_E_mean"]),
            float(cb_ft["pred_nuis_E_mean"]),
        ),
        (
            "ChemBERTa\nMLP (Murcko)",
            float(cb_mlp["true_nuis_E_mean"]),
            float(cb_mlp["pred_nuis_E_mean"]),
        ),
        (
            "Morgan\nMLP (Murcko)",
            float(mg_mlp["true_nuis_E_mean"]),
            float(mg_mlp["pred_nuis_E_mean"]),
        ),
    ]
    xb = np.arange(len(conc_rows))
    ax_b.bar(
        xb - w / 2,
        [c[1] * 100.0 for c in conc_rows],
        width=w,
        color=OI_GREY,
        label="True 5-D nuisance energy (%)",
    )
    bars_p = ax_b.bar(
        xb + w / 2,
        [c[2] * 100.0 for c in conc_rows],
        width=w,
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
    ax_b.legend(frameon=False, loc="upper center", ncol=1, fontsize=7.3)
    _panel_label(ax_b, "b")

    # Panel C: Within-fold PDS rescue (Raw -> GlobalMeanSub -> moadecomp)
    cb_tf = _lookup_gpu(agg, "chemberta_mlp_strict", "target_family", "cos_mse")
    cb_pl = _lookup_gpu(agg, "chemberta_mlp_strict", "plate_batch", "cos_mse")
    mg_dir = _lookup_gpu(agg, "morgan_mlp_strict", "murcko_scaffold", "direct_res_mse")
    pds_groups = [
        (
            "ChemB. FT\nMurcko",
            float(cb_ft["pds_full_within_fold_mean"]),
            float(cb_ft["pds_global_mean_sub_within_fold_mean"]),
            float(cb_ft["pds_residual_within_fold_mean"]),
        ),
        (
            "ChemB. MLP\nMurcko",
            float(cb_mlp["pds_full_within_fold_mean"]),
            float(cb_mlp["pds_global_mean_sub_within_fold_mean"]),
            float(cb_mlp["pds_residual_within_fold_mean"]),
        ),
        (
            "ChemB. MLP\nTFam",
            float(cb_tf["pds_full_within_fold_mean"]),
            float(cb_tf["pds_global_mean_sub_within_fold_mean"]),
            float(cb_tf["pds_residual_within_fold_mean"]),
        ),
        (
            "ChemB. MLP\nPlate",
            float(cb_pl["pds_full_within_fold_mean"]),
            float(cb_pl["pds_global_mean_sub_within_fold_mean"]),
            float(cb_pl["pds_residual_within_fold_mean"]),
        ),
        (
            "Morgan MLP\nMurcko",
            float(mg_mlp["pds_full_within_fold_mean"]),
            float(mg_mlp["pds_global_mean_sub_within_fold_mean"]),
            float(mg_dir["pds_residual_within_fold_mean"]),
        ),
        (
            "ChemB. MLP\nShuffled",
            float(cb_shuf["pds_full_within_fold_mean"]),
            float(cb_shuf["pds_global_mean_sub_within_fold_mean"]),
            float(cb_shuf["pds_residual_within_fold_mean"]),
        ),
    ]
    xc = np.arange(len(pds_groups))
    wc = 0.25
    ax_c.bar(xc - wc, [g[1] for g in pds_groups], width=wc, color=OI_GREY, label="Raw PDS")
    ax_c.bar(xc, [g[2] for g in pds_groups], width=wc, color=OI_SKY, label="GlobalMeanSub")
    ax_c.bar(xc + wc, [g[3] for g in pds_groups], width=wc, color=OI_GREEN, label="moadecomp")
    ax_c.axhline(0.50, color=OI_DARK, ls="--", lw=0.9)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([g[0] for g in pds_groups], rotation=22, ha="right", fontsize=7.0)
    ax_c.set_ylim(0.46, 0.61)
    ax_c.set_ylabel("Strict within-fold PDS")
    ax_c.set_title("moadecomp rescues PDS beyond GlobalMeanSub")
    ax_c.legend(frameon=False, loc="upper right")
    _panel_label(ax_c, "c")

    return _save_fig(fig, fig_dir, "fig3_universal_shortcut")


def _build_fig4_dose_and_dual_encoder(res_dir: Path, fig_dir: Path) -> list[str]:
    """Figure 4: Dose-response paradox & dual-encoder memorization vs. novel-drug splits."""
    gpu = _load_json(res_dir / "rigor/modal_gpu_sweep_summary.json")
    agg: list[dict[str, Any]] = gpu["aggregated_results"]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), constrained_layout=True)
    ax_a: Axes = axes[0]
    ax_b: Axes = axes[1]

    # Panel A: Dose-response paradox (ChemBERTa MLP across 0.05, 0.5, 5.0 uM on Murcko split)
    doses = ["0.05uM", "0.5uM", "5.0uM"]
    dose_lbls = ["0.05 uM", "0.5 uM", "5.0 uM"]
    r_full_d = [
        float(
            _lookup_gpu(agg, "multidose_neural_scaling", f"{d}_murcko_scaffold", "chemberta_mse")[
                "r_full_mean"
            ]
        )
        for d in doses
    ]
    pds_raw_d = [
        float(
            _lookup_gpu(agg, "multidose_neural_scaling", f"{d}_murcko_scaffold", "chemberta_mse")[
                "pds_full_within_fold_mean"
            ]
        )
        for d in doses
    ]
    pds_gm_d = [
        float(
            _lookup_gpu(agg, "multidose_neural_scaling", f"{d}_murcko_scaffold", "chemberta_mse")[
                "pds_global_mean_sub_within_fold_mean"
            ]
        )
        for d in doses
    ]
    pds_res_d = [
        float(
            _lookup_gpu(agg, "multidose_neural_scaling", f"{d}_murcko_scaffold", "chemberta_mse")[
                "pds_residual_within_fold_mean"
            ]
        )
        for d in doses
    ]

    xd = np.arange(len(doses))
    ax_a2 = ax_a.twinx()
    ax_a2.spines["top"].set_visible(False)
    l1 = ax_a.plot(
        xd, r_full_d, "-s", color=OI_VERMILION, lw=2.0, ms=6.5, label="Raw Pearson r (falls!)"
    )
    l2 = ax_a2.plot(xd, pds_raw_d, "--o", color=OI_GREY, lw=1.5, ms=5.5, label="Raw PDS")
    l3 = ax_a2.plot(xd, pds_gm_d, ":^", color=OI_SKY, lw=1.7, ms=6.0, label="GlobalMeanSub PDS")
    l4 = ax_a2.plot(
        xd, pds_res_d, "-D", color=OI_GREEN, lw=2.2, ms=6.5, label="moadecomp PDS (rises!)"
    )
    ax_a.set_xticks(xd)
    ax_a.set_xticklabels(dose_lbls)
    ax_a.set_xlabel("Perturbation concentration (ChemBERTa MLP, Murcko split)")
    ax_a.set_ylabel("Raw profile Pearson r", color=OI_VERMILION)
    ax_a2.set_ylabel("Strict within-fold PDS", color=OI_GREEN)
    ax_a.set_ylim(0.35, 0.435)
    ax_a2.set_ylim(0.495, 0.605)
    ax_a.set_title("Dose-response paradox: raw r falls while true PDS rises")
    lines = l1 + l2 + l3 + l4
    ax_a.legend(
        lines, [str(ln.get_label()) for ln in lines], frameon=False, loc="upper center", ncol=2
    )
    _panel_label(ax_a, "a")

    # Panel B: Dual-encoder split hierarchy (naive random -> cell/organ -> unseen drugs -> shuffle)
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
    wb = 0.36
    pds_f = [
        float(_lookup_gpu(agg, t, s, "dual_mse")["pds_full_within_fold_mean"])
        for t, s, _ in dual_specs
    ]
    pds_r = [
        float(_lookup_gpu(agg, t, s, "dual_mse")["pds_residual_within_fold_mean"])
        for t, s, _ in dual_specs
    ]
    ov_ratios = [
        float(_lookup_gpu(agg, t, s, "dual_mse")["overconcentration_ratio_mean"])
        for t, s, _ in dual_specs
    ]

    ax_b.bar(xb - wb / 2, pds_f, width=wb, color=OI_GREY, label="Raw PDS")
    bars_r = ax_b.bar(xb + wb / 2, pds_r, width=wb, color=OI_BLUE, label="moadecomp PDS")
    ax_b.axhline(0.50, color=OI_DARK, ls="--", lw=0.8)
    ax_b.axvline(2.5, color=OI_VERMILION, ls=":", lw=1.1, alpha=0.8)
    ax_b.text(1.0, 0.885, "Drugs seen in train", ha="center", fontsize=7.5, color=OI_GREY)
    ax_b.text(
        4.5,
        0.72,
        "Novel drugs held out",
        ha="center",
        fontsize=7.5,
        color=OI_VERMILION,
        weight="bold",
    )
    for b, ov in zip(bars_r, ov_ratios, strict=True):
        ax_b.text(
            b.get_x() + b.get_width() / 2.0,
            b.get_height() + 0.012,
            f"{ov:.1f}x",
            ha="center",
            va="bottom",
            fontsize=6.9,
            color=OI_DARK,
        )
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([lbl for _, _, lbl in dual_specs], fontsize=7.0)
    ax_b.set_ylim(0.45, 0.93)
    ax_b.set_ylabel("Strict within-fold PDS (over-conc. ratio above bars)")
    ax_b.set_title("Dual-encoder split leakage vs. novel-drug generalization")
    ax_b.legend(frameon=False, loc="upper right")
    _panel_label(ax_b, "b")

    return _save_fig(fig, fig_dir, "fig4_dose_paradox_and_dual_encoder")


def _build_fig5_genetic_phenocopy(res_dir: Path, fig_dir: Path) -> list[str]:
    """Figure 5: Cross-modality genetic phenocopy on Replogle K562 & untouched RPE1."""
    k562 = _load_json(res_dir / "benchmarks/replogle_k562_ablation_summary.json")
    rig = _load_json(res_dir / "rigor/rigor_audit_summary.json")
    rpe1 = _load_json(res_dir / "validation/replogle_rpe1_external_summary.json")
    rpe1_csv = pd.read_csv(res_dir / "validation/replogle_rpe1_per_drug.csv")

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.6), constrained_layout=True)
    ax_a: Axes = axes[0]
    ax_b: Axes = axes[1]
    ax_c: Axes = axes[2]

    # Panel A: Replogle K562 component ablation (target_expressing_only, n=69)
    k_expr = k562["strata"]["target_expressing_only"]["conditions"]
    k_gm = rig["mean_vs_target_null_disentanglement"][
        "replogle_k562_disentanglement_and_discordance_sensitivity"
    ]["target_expressing_all"]["methods"]["GlobalMeanSub"]
    k_methods = [
        (
            "M0 Raw",
            float(k_expr["M0_raw"]["top5pct_recall"]) * 100.0,
            float(k_expr["M0_raw"]["mrr"]),
            OI_GREY,
        ),
        (
            "M1 Expr.",
            float(k_expr["M1_expressed"]["top5pct_recall"]) * 100.0,
            float(k_expr["M1_expressed"]["mrr"]),
            OI_SKY,
        ),
        (
            "M2 All-Plate",
            float(k_expr["M2_all_plate_centered"]["top5pct_recall"]) * 100.0,
            float(k_expr["M2_all_plate_centered"]["mrr"]),
            OI_VERMILION,
        ),
        ("GlobalMean", float(k_gm["top5pct"]) * 100.0, float(k_gm["mrr"]), OI_ORANGE),
        (
            "M5 PRISM",
            float(k_expr["M5_prism_viab_proj"]["top5pct_recall"]) * 100.0,
            float(k_expr["M5_prism_viab_proj"]["mrr"]),
            OI_PURPLE,
        ),
        (
            "M4 Null k=1",
            float(k_expr["M4_null_proj_k1"]["top5pct_recall"]) * 100.0,
            float(k_expr["M4_null_proj_k1"]["mrr"]),
            OI_BLUE,
        ),
        (
            "M4 Null k=5",
            float(k_expr["M4_null_proj_k5"]["top5pct_recall"]) * 100.0,
            float(k_expr["M4_null_proj_k5"]["mrr"]),
            OI_GREEN,
        ),
    ]
    xa = np.arange(len(k_methods))
    bars_a = ax_a.bar(xa, [m[1] for m in k_methods], color=[m[3] for m in k_methods], width=0.62)
    for b, m in zip(bars_a, k_methods, strict=True):
        ax_a.text(
            b.get_x() + b.get_width() / 2.0,
            m[1] + 0.5,
            f"MRR\n{m[2]:.3f}",
            ha="center",
            va="bottom",
            fontsize=6.6,
            color=OI_DARK,
        )
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([m[0] for m in k_methods], rotation=28, ha="right", fontsize=7.2)
    ax_a.set_ylim(0, 22.5)
    ax_a.set_ylabel("Top-5% CRISPRi target recall (%)")
    ax_a.set_title("Replogle K562 ablation (5-fold target-family, n=69)")
    _panel_label(ax_a, "a")

    # Panel B: Untouched external Replogle RPE1 (CRISPRi-active, n=18)
    r_act = rpe1["oof_target_family_5fold"]["crispri_active_targets"]["conditions"]
    r_boot = rpe1["oof_target_family_5fold"]["crispri_active_targets"]["paired_bootstrap"]
    r_methods = [
        ("M0 Raw", "M0_raw", OI_GREY),
        ("M1 Expr.", "M1_expressed", OI_SKY),
        ("GlobalMean", "GlobalMeanSub", OI_ORANGE),
        ("M4 Null k=1", "M4_null_proj_k1", OI_BLUE),
        ("M4 Null k=5", "M4_null_proj_k5", OI_GREEN),
        ("GM + NullC4", "GlobalMean_plus_NullC4", OI_PURPLE),
    ]
    xb = np.arange(len(r_methods))
    means = [float(r_act[k]["mean_pct_rank"]) * 100.0 for _, k, _ in r_methods]
    lo = [
        (float(r_act[k]["mean_pct_rank"]) - float(r_act[k]["mean_pct_ci95"][0])) * 100.0
        for _, k, _ in r_methods
    ]
    hi = [
        (float(r_act[k]["mean_pct_ci95"][1]) - float(r_act[k]["mean_pct_rank"])) * 100.0
        for _, k, _ in r_methods
    ]
    ax_b.bar(
        xb,
        means,
        color=[c for _, _, c in r_methods],
        width=0.6,
        yerr=[lo, hi],
        capsize=3,
        error_kw={"lw": 0.9},
    )
    ax_b.axhline(50.0, color=OI_DARK, ls="--", lw=0.8)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([lbl for lbl, _, _ in r_methods], rotation=28, ha="right", fontsize=7.3)
    ax_b.set_ylim(25, 96)
    ax_b.set_ylabel("Mean CRISPRi target percentile rank (%)")
    p_k5 = float(r_boot["M4_null_proj_k5_minus_GlobalMean_pct"]["p_two_sided"])
    p_c4 = float(r_boot["GlobalMean_plus_NullC4_minus_GlobalMean_pct"]["p_two_sided"])
    ax_b.set_title("Frozen external Replogle RPE1 (active, n=18)")
    ax_b.text(
        0.04,
        0.95,
        f"M4 k=5 vs GlobalMean: {_fmt_p(p_k5)}\nGM+NullC4 vs GlobalMean: {_fmt_p(p_c4)}",
        transform=ax_b.transAxes,
        va="top",
        fontsize=7.2,
        bbox={"boxstyle": "round,pad=0.3", "fc": "#F7F7F7", "ec": OI_GREY, "lw": 0.6},
    )
    _panel_label(ax_b, "b")

    # Panel C: Per-drug rank rescue dumbbell plot on untouched Replogle RPE1
    spotlight_drugs = [
        "4EGI-1",
        "Bortezomib",
        "Irinotecan",
        "Temsirolimus",
        "Selinexor",
        "Topotecan (hydrochloride)",
        "9-ING-41",
        "Procainamide (hydrochloride)",
    ]
    sub = _as_dataframe(rpe1_csv[_as_series(rpe1_csv, "drug").isin(spotlight_drugs)]).copy()
    sub["best_moa_rank"] = np.minimum(
        _as_series(sub, "M4_null_proj_k1_rank").to_numpy(dtype=float),
        _as_series(sub, "M4_null_proj_k5_rank").to_numpy(dtype=float),
    )
    sub = sub.sort_values(by=["best_moa_rank"], ascending=False).reset_index(drop=True)

    yc = np.arange(len(sub))
    r_m0 = _as_series(sub, "M0_raw_rank").to_numpy(dtype=float)
    r_gm = _as_series(sub, "GlobalMeanSub_rank").to_numpy(dtype=float)
    r_moa = _as_series(sub, "M4_null_proj_k5_rank").to_numpy(dtype=float)
    r_k1 = _as_series(sub, "M4_null_proj_k1_rank").to_numpy(dtype=float)
    for i in range(len(sub)):
        ax_c.plot([r_moa[i], r_m0[i]], [yc[i], yc[i]], color=OI_GREY, lw=1.2, zorder=1)
    ax_c.scatter(r_m0, yc, color=OI_GREY, s=36, zorder=2, label="M0 Raw rank")
    ax_c.scatter(r_gm, yc, color=OI_ORANGE, marker="s", s=34, zorder=3, label="GlobalMeanSub")
    ax_c.scatter(r_k1, yc, color=OI_BLUE, marker="^", s=40, zorder=4, label="M4 Null k=1")
    ax_c.scatter(r_moa, yc, color=OI_GREEN, marker="D", s=42, zorder=5, label="M4 Null k=5")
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
    ax_c.set_yticklabels(labels_c, fontsize=7.5)
    ax_c.set_xlabel("True target rank out of 2,393 RPE1 targets (log scale, right = better)")
    ax_c.set_title("Single-drug RPE1 target rank rescues")
    ax_c.legend(frameon=False, loc="lower right", fontsize=7.0)
    _panel_label(ax_c, "c")

    return _save_fig(fig, fig_dir, "fig5_genetic_phenocopy_validation")


def _build_fig6_rigor_clinical_audit(res_dir: Path, fig_dir: Path) -> list[str]:
    """Figure 6: Rank sensitivity, well/QC confounders, & clinical translation boundary."""
    rig = _load_json(res_dir / "rigor/rigor_audit_summary.json")
    clin = _load_json(res_dir / "validation/clinical_translation_summary.json")
    s2 = pd.read_csv(res_dir / "validation/Supplementary_Table_S2_pan_atlas_moadecomp.csv")

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), constrained_layout=True)
    ax_a: Axes = axes[0]
    ax_b: Axes = axes[1]
    ax_c: Axes = axes[2]

    # Panel A: Rank sensitivity k = 0..20 (Murcko scaffold)
    rk = rig["rank_sensitivity_murcko_scaffold"]
    ks = [0, 1, 2, 3, 5, 10, 20]
    pds_k = [float(rk[f"k{k}"]["pds_residual"]) for k in ks]
    r_k = [float(rk[f"k{k}"]["r_residual"]) for k in ks]
    ax_a2 = ax_a.twinx()
    ax_a2.spines["top"].set_visible(False)
    l1 = ax_a.plot(ks, pds_k, "-o", color=OI_GREEN, lw=2.0, ms=6.0, label="Residual PDS")
    l2 = ax_a2.plot(ks, r_k, "--s", color=OI_VERMILION, lw=1.8, ms=5.5, label="Residual Pearson r")
    ax_a.axvline(5, color=OI_BLUE, ls=":", lw=1.2)
    ax_a.text(5.4, 0.565, "Default k=5", color=OI_BLUE, fontsize=7.5, weight="bold")
    ax_a.set_xlabel("Target-null subspace rank k")
    ax_a.set_ylabel("Murcko residual PDS", color=OI_GREEN)
    ax_a2.set_ylabel("Murcko residual Pearson r", color=OI_VERMILION)
    ax_a.set_title("Subspace rank sensitivity (k = 0..20)")
    lines = l1 + l2
    ax_a.legend(lines, [str(ln.get_label()) for ln in lines], frameon=False, loc="center right")
    _panel_label(ax_a, "a")

    # Panel B: Well-order & single-cell QC confounder correlations
    qc = rig["qc_and_well_layout_confounders"]["correlations"]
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
    ax_b.set_xlim(0, 0.74)
    ax_b.set_xlabel("Spearman rho with drug target-null energy fraction")
    ax_b.set_title("Well-layout null vs. cellular QC confounders")
    for b, rho, p in zip(bars_b, rhos, pvals, strict=True):
        ax_b.text(
            rho + 0.015,
            b.get_y() + b.get_height() / 2.0,
            f"rho={rho:.2f} ({_fmt_p(p)})",
            va="center",
            ha="left",
            fontsize=7.3,
        )
    _panel_label(ax_b, "b")

    # Panel C: Clinical translation boundary (unique mapped parents)
    mapped = _as_dataframe(s2[_as_series(s2, "chembl_id").fillna("").astype(str) != ""])
    p_agg = mapped.groupby("parent_id", as_index=False).agg(
        mean_nuis=("mean_nuisance_energy_frac", "mean"),
        is_appr=("ot_is_approved", "first"),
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
    p_appr = float(
        clin["tests_all_mapped_parents"]["nuis_frac_approved_vs_investigational"]["p_two_sided"]
    )
    p_warn = float(
        clin["tests_approved_parents_only"]["nuis_frac_safety_warning_vs_none"]["p_two_sided"]
    )
    ax_c.set_xticks([1, 2, 3])
    ax_c.set_xticklabels(c_labels, fontsize=7.2)
    ax_c.set_ylabel("5-D target-null nuisance energy (%)")
    ax_c.set_ylim(2, 52)
    ax_c.set_title("Clinical boundary: repurposing bias vs. toxicity null")
    ax_c.text(
        0.04,
        0.95,
        f"Approved vs Investigational: {_fmt_p(p_appr)}\n"
        f"Approved BBW/WD vs Clean: {_fmt_p(p_warn)}",
        transform=ax_c.transAxes,
        va="top",
        fontsize=7.2,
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
    rig = _load_json(res_dir / "rigor/rigor_audit_summary.json")
    rpe1 = _load_json(res_dir / "validation/replogle_rpe1_external_summary.json")

    agg: list[dict[str, Any]] = gpu["aggregated_results"]

    # Table 1: Perturbation-prediction shortcut & PDS benchmark across models & splits
    t1_rows: list[dict[str, Any]] = []
    for split_k in ("murcko_scaffold", "target_family", "plate_batch", "naive_random_audit_only"):
        r = sc["drug_shortcut_audit_by_split"][split_k]
        t1_rows.append(
            {
                "Model": "Morgan Ridge",
                "Split": split_k.replace("_audit_only", ""),
                "Loss": "ridge_l2",
                "r_full": r["pearson_r_Y_full"],
                "r_residual": r["pearson_r_Y_residual_from_full"],
                "true_nuis_E": r["median_true_nuisance_energy_frac"],
                "pred_nuis_E": r["median_pred_nuisance_energy_frac"],
                "Overconc_ratio": r["shortcut_overconcentration_ratio"],
                "PDS_raw": r["pds_Y_full"],
                "PDS_GlobalMean": None,
                "PDS_moadecomp": r["pds_Y_residual_from_full"],
            }
        )

    gpu_picks = [
        ("ChemBERTa-2 Fine-Tuned", "chemberta_finetune", "murcko_scaffold", "finetune_mse"),
        ("ChemBERTa-2 Fine-Tuned", "chemberta_finetune", "target_family", "finetune_mse"),
        ("ChemBERTa-2 Fine-Tuned", "chemberta_finetune", "plate_batch", "finetune_mse"),
        ("ChemBERTa-2 MLP", "chemberta_mlp_strict", "murcko_scaffold", "cos_mse"),
        ("ChemBERTa-2 MLP", "chemberta_mlp_strict", "target_family", "cos_mse"),
        ("ChemBERTa-2 MLP", "chemberta_mlp_strict", "plate_batch", "cos_mse"),
        ("ChemBERTa-2 MLP", "chemberta_mlp_strict", "naive_random", "cos_mse"),
        ("ChemBERTa-2 MLP (SHUFFLE)", "chemberta_mlp_strict", "murcko_SHUFFLE", "mse"),
        ("Morgan MLP", "morgan_mlp_strict", "murcko_scaffold", "mse"),
        ("Morgan MLP (SHUFFLE)", "morgan_mlp_strict", "murcko_SHUFFLE", "mse"),
        ("Dual Encoder", "dual_encoder_drug_splits", "murcko_scaffold", "dual_mse"),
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
                "r_residual": g["r_residual_centered_mean"],
                "true_nuis_E": g["true_nuis_E_mean"],
                "pred_nuis_E": g["pred_nuis_E_mean"],
                "Overconc_ratio": g["overconcentration_ratio_mean"],
                "PDS_raw": g["pds_full_within_fold_mean"],
                "PDS_GlobalMean": g.get("pds_global_mean_sub_within_fold_mean"),
                "PDS_moadecomp": g["pds_residual_within_fold_mean"],
            }
        )
    t1_df = pd.DataFrame(t1_rows)
    t1_csv = tab_dir / "Table1_shortcut_and_pds_benchmark.csv"
    t1_md = tab_dir / "Table1_shortcut_and_pds_benchmark.md"
    t1_df.to_csv(t1_csv, index=False)
    t1_md.write_text(_df_to_markdown(t1_df), encoding="utf-8")

    # Table 2: Cross-modality Replogle K562 & frozen untouched RPE1 retrieval
    t2_rows: list[dict[str, Any]] = []
    k_gm_map = rig["mean_vs_target_null_disentanglement"][
        "replogle_k562_disentanglement_and_discordance_sensitivity"
    ]
    for cohort_lbl, k_key, gm_key in [
        ("K562 target-expressing (n=69)", "target_expressing_only", "target_expressing_all"),
        ("K562 CRISPRi-active (n=19)", "crispri_active_targets", "crispri_active"),
    ]:
        conds = k562["strata"][k_key]["conditions"]
        for cname in (
            "M0_raw",
            "M1_expressed",
            "M2_all_plate_centered",
            "M4_null_proj_k1",
            "M4_null_proj_k5",
            "M5_prism_viab_proj",
            "M6_joint_k5",
        ):
            m = conds[cname]
            t2_rows.append(
                {
                    "Cohort": cohort_lbl,
                    "Condition": cname,
                    "n_drugs": m["n_drugs"],
                    "Mean_Pct": m["mean_pct_rank"],
                    "Top1_Pct": m["top1pct_recall"],
                    "Top5_Pct": m["top5pct_recall"],
                    "MRR": m["mrr"],
                }
            )
        gm = k_gm_map[gm_key]["methods"]["GlobalMeanSub"]
        t2_rows.append(
            {
                "Cohort": cohort_lbl,
                "Condition": "GlobalMeanSub",
                "n_drugs": k_gm_map[gm_key]["n_drugs"],
                "Mean_Pct": gm["mean_pct"],
                "Top1_Pct": gm["top1pct"],
                "Top5_Pct": gm["top5pct"],
                "MRR": gm["mrr"],
            }
        )

    for cohort_lbl, r_key in [
        ("RPE1 external all matched (n=23)", "all_matched_single_target"),
        ("RPE1 external CRISPRi-active (n=18)", "crispri_active_targets"),
    ]:
        conds = rpe1["oof_target_family_5fold"][r_key]["conditions"]
        for cname in (
            "M0_raw",
            "M1_expressed",
            "GlobalMeanSub",
            "GlobalMean_plus_NullC4",
            "M4_null_proj_k1",
            "M4_null_proj_k5",
            "M6_joint_k5",
        ):
            m = conds[cname]
            t2_rows.append(
                {
                    "Cohort": cohort_lbl,
                    "Condition": cname,
                    "n_drugs": m["n_drugs"],
                    "Mean_Pct": m["mean_pct_rank"],
                    "Top1_Pct": m["top1pct_recall"],
                    "Top5_Pct": m["top5pct_recall"],
                    "MRR": m["mrr"],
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
    manifest_path.write_text(json.dumps(outputs, indent=2), encoding="utf-8")
    return outputs
