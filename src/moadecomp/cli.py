"""Command-line interface for moadecomp."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from moadecomp import __version__
from moadecomp.config import load_data_manifest, load_experiment_config
from moadecomp.data.curate import run_curation
from moadecomp.data.fetch_external import fetch_external_assets
from moadecomp.data.fetch_replogle import fetch_replogle_bulk
from moadecomp.data.fetch_tahoe import fetch_tahoe_assets
from moadecomp.data.inspect_pie import run_pie_inspection
from moadecomp.eval.artifact_audit import run_artifact_audit
from moadecomp.eval.clinical_catalog import run_clinical_catalog
from moadecomp.eval.gpu_bundle import build_gpu_sweep_bundle
from moadecomp.eval.plate_control_audit import run_plate_control_audit
from moadecomp.eval.prism_deconv import run_prism_deconv
from moadecomp.eval.replogle_k562_ablation import run_replogle_k562_ablation
from moadecomp.eval.replogle_pilot import run_replogle_pilot
from moadecomp.eval.replogle_rpe1_external import run_replogle_rpe1_external
from moadecomp.eval.rigor_audit import run_rigor_audit
from moadecomp.eval.shortcut_audit import run_shortcut_audit
from moadecomp.eval.target_coverage import run_target_coverage_audit
from moadecomp.eval.target_null_audit import fetch_pie_matrices, run_target_null_audit
from moadecomp.features.splits import build_strict_splits
from moadecomp.viz.figures import generate_all_figures_and_tables

app = typer.Typer(
    name="moadecomp",
    help="Target-null causal auditing and MoA deconvolution for single-cell perturbation atlases.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def info() -> None:
    """Display package version and active workflow status."""
    console.print(f"[bold cyan]moadecomp[/bold cyan] v{__version__}")
    console.print("Workflow: Target-null causal auditing and MoA deconvolution pipeline")


@app.command("verify-config")
def verify_config(
    experiment: Annotated[Path, typer.Option(help="Path to experiment YAML.")] = Path(
        "configs/experiment_default.yaml"
    ),
    manifest: Annotated[Path, typer.Option(help="Path to data manifest YAML.")] = Path(
        "configs/data_manifest.yaml"
    ),
) -> None:
    """Validate experiment and data manifest YAML schemas."""
    exp_cfg = load_experiment_config(experiment)
    data_cfg = load_data_manifest(manifest)

    table = Table(title=f"{data_cfg.project} Data Manifest (v{data_cfg.manifest_version})")
    table.add_column("Source", style="cyan")
    table.add_column("Provider")
    table.add_column("Tier", justify="right")
    table.add_column("SHA-256 Pinned")
    for name, src in data_cfg.sources.items():
        pinned = "yes" if src.sha256 else "pending"
        table.add_row(name, src.provider, src.tier, pinned)

    console.print(table)
    console.print(
        f"[green]Config valid.[/green] Seed={exp_cfg.seed}, "
        f"plate_triplet_grouping={exp_cfg.splits.enforce_plate_triplet_grouping}, "
        f"null_thresh<={exp_cfg.target_null_audit.target_null_max_log2_tpm1}, "
        f"high_thresh>={exp_cfg.target_null_audit.target_high_min_log2_tpm1}"
    )


@app.command("fetch-tahoe")
def fetch_tahoe(
    experiment: Annotated[Path, typer.Option(help="Path to experiment YAML.")] = Path(
        "configs/experiment_default.yaml"
    ),
    depmap_source_dir: Annotated[
        Path | None,
        typer.Option(help="Optional directory containing existing DepMap raw CSVs to symlink."),
    ] = None,
) -> None:
    """Download Tahoe-100M metadata, inventory pseudobulk paths, and log SHA-256 receipt."""
    exp_cfg = load_experiment_config(experiment)
    out = fetch_tahoe_assets(
        raw_dir=exp_cfg.paths.raw_dir,
        depmap_source_dir=depmap_source_dir,
    )
    console.print(f"[green]Saved SHA-256 receipt:[/green] {out['receipt_path']}")
    console.print(f"[green]Saved HF inventory:[/green] {out['inventory_path']}")
    for rel_path, meta in out["receipt"]["schemas"].items():
        console.print(f"\n[bold]{rel_path}[/bold] shape={meta['shape']}")
        console.print(f"  columns={meta['columns']}")


@app.command("audit-coverage")
def audit_coverage(
    experiment: Annotated[Path, typer.Option(help="Path to experiment YAML.")] = Path(
        "configs/experiment_default.yaml"
    ),
) -> None:
    """Audit single-target drug target-null vs. target-high coverage across Tahoe-100M."""
    exp_cfg = load_experiment_config(experiment)
    summary = run_target_coverage_audit(exp_cfg)

    cmap = summary["cell_line_mapping"]
    dc = summary["drug_coverage_counts"]
    status = (
        "[bold green]PASS[/bold green]"
        if summary["coverage_passed"]
        else "[bold red]FAIL[/bold red]"
    )

    console.print(f"\nTarget Coverage Audit Status: {status}")
    console.print(
        f"Cell lines mapped to DepMap expression: "
        f"{cmap['n_matched_depmap_expression']} / {cmap['n_tahoe_unique_cell_lines']}"
    )
    console.print(
        f"Unique drugs: {dc['n_unique_drugs']} | "
        f"Single-target: {dc['n_drugs_single_target']} | "
        f"In DepMap expr: {dc['n_single_target_in_depmap_expr']} | "
        f"Qualifying (>=5 null & >=5 high): [bold]{dc['n_qualifying_drugs']}[/bold] "
        f"(min >= {summary['coverage_threshold_min_drugs']})"
    )
    console.print(
        "Wrote results/discovery/target_coverage_summary.json and "
        "target_coverage_qualifying_drugs.csv"
    )


@app.command("inspect-pie")
def inspect_pie(
    experiment: Annotated[Path, typer.Option(help="Path to experiment YAML.")] = Path(
        "configs/experiment_default.yaml"
    ),
) -> None:
    """Inspect PIE_tahoe100m sizes/schema and audit target-null strata on sequenced lines."""
    exp_cfg = load_experiment_config(experiment)
    report = run_pie_inspection(exp_cfg)

    ps = report["pie_schema"]
    cj = report["context_join"]
    sc = report["sequenced_strata_counts"]

    console.print("[bold cyan]PIE_tahoe100m Remote File Sizes:[/bold cyan]")
    for fname, nbytes in ps["remote_sizes"]["preprocessed_bytes"].items():
        console.print(f"  {fname}: {nbytes / (1024**2):.2f} MB")
    console.print(f"  de/*.parquet: {ps['remote_sizes']['de_parquet_summary']}")

    console.print(
        f"\n[bold]PIE Tensor Shape:[/bold] N={ps['n_rows_pert_ids']} rows "
        f"({ps['n_unique_ctx_ids']} contexts x {ps['n_unique_pert_ids']} perts), "
        f"G={ps['n_genes_in_meta']} genes"
    )
    console.print(f"Sample pert keys: {ps['sample_pert_keys'][:8]}")
    console.print(
        f"Sequenced lines mapped to DepMap expr: "
        f"{cj['n_matched_depmap_expression']} / {cj['n_pie_contexts']} "
        f"(via {cj['matched_cell_metadata_column']})"
    )
    console.print(f"\n[bold green]Sequenced 3-Stratum Counts:[/bold green] {sc}")


@app.command("fetch-pie")
def fetch_pie(
    experiment: Annotated[Path, typer.Option(help="Path to experiment YAML.")] = Path(
        "configs/experiment_default.yaml"
    ),
) -> None:
    """Download PIE_tahoe100m lfc_true.npy and fdr.npy with SHA-256 verification."""
    exp_cfg = load_experiment_config(experiment)
    receipt = fetch_pie_matrices(exp_cfg.paths.raw_dir)
    for rel_path, info in receipt.items():
        mb = info["bytes"] / (1024**2)
        console.print(
            f"[green]Verified[/green] {rel_path} ({mb:.1f} MB, sha256={info['sha256'][:12]}...)"
        )


@app.command("audit-target-null")
def audit_target_null(
    experiment: Annotated[Path, typer.Option(help="Path to experiment YAML.")] = Path(
        "configs/experiment_default.yaml"
    ),
    active_deg_thresh: Annotated[
        int, typer.Option(help="Minimum median DEGs in target-null lines to call active.")
    ] = 25,
) -> None:
    """Run target-null persistence, cross-well replication, and shared subspace SVD audit."""
    exp_cfg = load_experiment_config(experiment)
    summary = run_target_null_audit(exp_cfg, active_deg_thresh=active_deg_thresh)

    status = (
        "[bold green]PASS[/bold green]" if summary["audit_passed"] else "[bold red]FAIL[/bold red]"
    )
    ov = summary["overall_target_null_audit"]
    console.print(f"\nTarget-Null Persistence Audit Status: {status}")
    console.print(
        f"Persistent target-null drugs (Strata A+B+C): "
        f"[bold]{ov['n_persistent_target_null_drugs']} / {ov['n_auditable_drugs_strata_abc']}[/bold] "  # noqa: E501
        f"({ov['persistent_fraction']:.1%}, min >= {summary['threshold_persistent_frac']:.0%})"
    )
    console.print(f"Stratum breakdown: {summary['stratum_breakdown']}")
    console.print(f"SVD shared subspace: {summary['target_null_shared_subspace_svd']}")
    console.print(
        "Wrote results/discovery/target_null_audit_summary.json and "
        "target_null_cross_dose_audit.csv"
    )


@app.command("audit-artifacts")
def audit_artifacts(
    experiment: Annotated[Path, typer.Option(help="Path to experiment YAML.")] = Path(
        "configs/experiment_default.yaml"
    ),
    expr_min_ctrl_mean: Annotated[
        float, typer.Option(help="Minimum median ctrl_mean across contexts for expressed genes.")
    ] = 0.1,
) -> None:
    """Run artifact audit: ctrl_means filtering, drug-centering, and NR3C1 positive control."""
    exp_cfg = load_experiment_config(experiment)
    summary = run_artifact_audit(exp_cfg, expr_min_ctrl_mean=expr_min_ctrl_mean)

    ec = summary["expressed_centered_audit"]
    console.print(f"[bold]ctrl_means shape:[/bold] {summary['ctrl_means_shape']}")
    console.print(f"Suspect PC1 gene ctrl_means: {summary['suspect_pc1_genes_median_ctrl_mean']}")
    console.print(
        f"Expressed genes (>= {expr_min_ctrl_mean}): {summary['n_genes_expressed_ge_01']} / "
        f"{summary['n_genes_total']}"
    )
    console.print(f"Median DEGs drop: {summary['median_degs_drop_all_to_expr01_to_expr05']}")
    console.print(
        f"Dexamethasone (NR3C1) control: {summary['dexamethasone_nr3c1_positive_control']}"
    )
    console.print(
        f"[bold cyan]Expressed & Drug-Centered Persistent Target-Null:[/bold cyan] "
        f"{ec['n_true_persistent']} / {ec['n_auditable_drugs']} "
        f"({ec['true_persistent_fraction']:.1%}) | "
        f"self cos={ec['median_self_centered_cosine']} vs random "
        f"cos={ec['random_unrelated_centered_cosine_median']}"
    )
    console.print(f"Expressed SVD: {summary['expressed_centered_svd']}")


@app.command("audit-plate-control")
def audit_plate_control(
    experiment: Annotated[Path, typer.Option(help="Path to experiment YAML.")] = Path(
        "configs/experiment_default.yaml"
    ),
) -> None:
    """Verify target-null persistence after within-(context, plate) centering and cross-plate."""
    exp_cfg = load_experiment_config(experiment)
    summary = run_plate_control_audit(exp_cfg)
    cp = summary["strict_cross_plate_dose_pairs"]
    sp = summary["same_plate_dose_pairs"]
    console.print(f"[bold]Same-plate dose pairs:[/bold] {sp}")
    console.print(f"[bold cyan]Strict cross-plate dose pairs (plate-centered):[/bold cyan] {cp}")
    console.print(f"[bold]Salt-form concordance:[/bold] {summary['salt_form_concordance']}")
    console.print(f"[bold]Cross-plate SVD:[/bold] {summary['strict_cross_plate_svd']}")


@app.command("fetch-replogle")
def fetch_replogle(
    experiment: Annotated[Path, typer.Option(help="Path to experiment YAML.")] = Path(
        "configs/experiment_default.yaml"
    ),
) -> None:
    """Download Replogle et al. 2022 K562 genome-wide Perturb-seq bulk .h5ad."""
    exp_cfg = load_experiment_config(experiment)
    receipt = fetch_replogle_bulk(exp_cfg.paths.raw_dir)
    for fname, info in receipt["files"].items():
        mb = info["bytes"] / (1024**2)
        console.print(
            f"[green]Verified[/green] {fname} ({mb:.1f} MB, sha256={info['sha256'][:12]}...)"
        )


@app.command("eval-replogle-pilot")
def eval_replogle_pilot(
    experiment: Annotated[Path, typer.Option(help="Path to experiment YAML.")] = Path(
        "configs/experiment_default.yaml"
    ),
    dose_um: Annotated[float, typer.Option(help="Tahoe drug dose (uM) to evaluate.")] = 5.0,
) -> None:
    """Run Replogle K562 cross-modality target retrieval pilot ablation."""
    exp_cfg = load_experiment_config(experiment)
    summary = run_replogle_pilot(exp_cfg, dose_uM=dose_um)

    console.print(
        f"[bold cyan]Replogle K562 Pilot Target Retrieval[/bold cyan] "
        f"(dose={summary['dose_uM']} uM, targets={summary['n_replogle_targets_valid']}, "
        f"shared_expr_genes={summary['n_shared_genes_expressed']}, "
        f"null_basis_drugs={summary['n_null_pool_drugs_for_basis']})"
    )
    for name, block in summary["ablation"].items():
        console.print(f"\n[bold]{name}[/bold]")
        for cname, metrics in block["conditions"].items():
            console.print(f"  {cname}: {metrics}")
        console.print(f"  Bootstrap CIs: {block['paired_bootstrap']}")


@app.command("fetch-external")
def fetch_external(
    experiment: Annotated[Path, typer.Option(help="Path to experiment YAML.")] = Path(
        "configs/experiment_default.yaml"
    ),
    depmap_source_dir: Annotated[
        Path | None, typer.Option(help="Directory containing existing DepMap raw CSVs.")
    ] = None,
) -> None:
    """Fetch PRISM 24Q2 + Replogle RPE1, copy Chronos, and write unified download_receipt.json."""
    exp_cfg = load_experiment_config(experiment)
    receipt = fetch_external_assets(
        raw_dir=exp_cfg.paths.raw_dir,
        depmap_source_dir=depmap_source_dir,
    )
    console.print(
        f"[green]Verified {receipt['n_files_verified']} raw files[/green] -> "
        f"data/raw/download_receipt.json"
    )
    console.print(f"PRISM Figshare files: {receipt['prism_available_figshare_files']}")
    for name, schema in receipt["external_schemas"].items():
        console.print(f"\n[bold]{name}[/bold]: {schema}")


@app.command("curate")
def curate(
    experiment: Annotated[Path, typer.Option(help="Path to experiment YAML.")] = Path(
        "configs/experiment_default.yaml"
    ),
) -> None:
    """Build canonical 1:1 tables and write curation_exclusion_log.json."""
    exp_cfg = load_experiment_config(experiment)
    log = run_curation(exp_cfg)
    cl = log["cell_lines"]
    dp = log["drugs_and_prism"]
    console.print(
        f"[green]Curation Complete.[/green] "
        f"Cells: {cl['n_in_depmap_expr']}/{cl['n_sequenced_contexts']} expr, "
        f"{cl['n_in_depmap_chronos']} chronos, {cl['n_in_prism_24q2']} PRISM "
        f"(rescued={cl['n_rescued_via_model_csv']})"
    )
    console.print(
        f"Drugs: {dp['n_tahoe_drugs_total']} total -> {dp['n_unique_parent_compounds']} "
        f"unique parents ({dp['n_salt_duplicate_entries_collapsed']} salt duplicates collapsed), "
        f"{dp['n_unique_murcko_scaffolds']} Murcko scaffolds, "
        f"{dp['n_matched_prism_matrix_drugs']} matched in PRISM "
        f"({dp['n_prism_viability_drug_cell_pairs']} drug-cell pairs)"
    )
    console.print(f"Tahoe vs PRISM target concordance: {dp['target_concordance_counts']}")
    console.print(f"Replogle active targets: {log['replogle_screens']}")


@app.command("build-splits")
def build_splits(
    experiment: Annotated[Path, typer.Option(help="Path to experiment YAML.")] = Path(
        "configs/experiment_default.yaml"
    ),
) -> None:
    """Build and audit all strict anti-leakage splits."""
    exp_cfg = load_experiment_config(experiment)
    audit = build_strict_splits(exp_cfg)
    console.print("[green]Strict Anti-Leakage Splits Built & Audited:[/green]")
    for axis in (
        "murcko_scaffold_split",
        "target_family_split",
        "plate_batch_split",
        "cell_line_split",
    ):
        console.print(f"  [bold]{axis}[/bold]: {audit[axis]}")
    console.print(
        f"[yellow]Naive random split leakage preview (for leakage audit):[/yellow] "
        f"{audit['naive_random_leakage_preview']}"
    )


@app.command("eval-prism")
def eval_prism(
    experiment: Annotated[Path, typer.Option(help="Path to experiment YAML.")] = Path(
        "configs/experiment_default.yaml"
    ),
    dose_um: Annotated[float, typer.Option(help="Tahoe drug dose (uM) to analyze.")] = 5.0,
    null_k: Annotated[int, typer.Option(help="Number of target-null basis components.")] = 5,
) -> None:
    """Run OOF PRISM viability validation and pan-atlas MoA decomposition."""
    exp_cfg = load_experiment_config(experiment)
    summary = run_prism_deconv(exp_cfg, dose_uM=dose_um, null_k=null_k)

    console.print(
        f"[bold cyan]PRISM Viability & Pan-Atlas MoA Decomposition Complete[/bold cyan] "
        f"(dose={summary['dose_uM']} uM, drugs={summary['n_drugs_decomposed']})"
    )
    console.print(f"Pan-atlas median energy split: {summary['pan_atlas_median_energy_fractions']}")
    console.print("\n[bold]OOF PRISM Viability Prediction by Split:[/bold]")
    for axis, m in summary["oof_prism_viability_by_split"].items():
        console.print(
            f"  {axis:24s} r={m['pearson_r']:.4f} {m['pearson_r_ci95']} | "
            f"rho={m['spearman_rho']:.4f} | AUROC={m['cytotoxic_auroc']} | "
            f"within-drug rho={m['within_cytotoxic_drug_median_rho']}"
        )
    su = summary["strict_union_target_null_audit"]
    console.print(
        f"\nDrugs killing >=3 target-null lines in single-line PRISM: "
        f"[bold]{summary['n_drugs_killing_ge3_target_null_lines_in_prism']}[/bold] "
        f"(strict union <=1.0: [bold]{su['threshold_1_0']['n_survivors']}[/bold], "
        f"strict union <=0.05: [bold]{su['threshold_0_05']['n_survivors']}[/bold])"
    )


@app.command("eval-replogle-k562")
def eval_replogle_k562(
    experiment: Annotated[Path, typer.Option(help="Path to experiment YAML.")] = Path(
        "configs/experiment_default.yaml"
    ),
    dose_um: Annotated[float, typer.Option(help="Tahoe drug dose (uM) to evaluate.")] = 5.0,
) -> None:
    """Run 5-fold target_family & frozen-deployment component ablation on Replogle K562."""
    exp_cfg = load_experiment_config(experiment)
    summary = run_replogle_k562_ablation(exp_cfg, dose_uM=dose_um)
    console.print(
        f"[bold cyan]Replogle K562 Ablation[/bold cyan] "
        f"(dose={summary['dose_uM']} uM, split={summary['split_axis']})"
    )
    for mode in ("oof_target_family_5fold", "frozen_full_tahoe_deployment"):
        console.print(f"\n[bold underline]{mode}[/bold underline]")
        for sname, block in summary[mode].items():
            console.print(
                f"\n[bold]{sname}[/bold] "
                f"(parents={block['n_unique_parents']}, targets={block['n_unique_targets']})"
            )
            for cname, m in block["conditions"].items():
                console.print(
                    f"  {cname:24s} mean={m['mean_pct_rank']:.4f} "
                    f"{m['mean_pct_ci95']} | top5%={m['top5pct_recall']:.4f} | "
                    f"MRR={m['mrr']:.5f}"
                )


@app.command("eval-shortcuts")
def eval_shortcuts(
    experiment: Annotated[Path, typer.Option(help="Path to experiment YAML.")] = Path(
        "configs/experiment_default.yaml"
    ),
    dose_um: Annotated[float, typer.Option(help="Tahoe drug dose (uM) to audit.")] = 5.0,
    null_k: Annotated[int, typer.Option(help="Number of target-null basis components.")] = 5,
) -> None:
    """Run perturbation-prediction shortcut and leakage-inflation audit."""
    exp_cfg = load_experiment_config(experiment)
    summary = run_shortcut_audit(exp_cfg, dose_uM=dose_um, null_k=null_k)
    console.print(
        f"[bold cyan]Shortcut & Leakage Audit[/bold cyan] "
        f"(dose={summary['dose_uM']} uM, drugs={summary['n_rdkit_valid_drugs_evaluated']}, "
        f"null_k={summary['null_k']})"
    )
    for axis, m in summary["drug_shortcut_audit_by_split"].items():
        console.print(
            f"  {axis:24s} r_full={m['pearson_r_Y_full']:.4f} -> "
            f"r_res={m['pearson_r_Y_residual_from_full']:.4f} "
            f"(p={m['pearson_r_drop_full_to_residual']['p_two_sided']}) | "
            f"PDS_full={m['pds_Y_full']:.4f} -> PDS_res={m['pds_Y_residual_from_full']:.4f} | "
            f"pred_nuis_E={m['median_pred_nuisance_energy_frac']:.3f} vs "
            f"true_nuis_E={m['median_true_nuisance_energy_frac']:.3f} "
            f"({m['shortcut_overconcentration_ratio']}x)"
        )


@app.command("eval-rigor")
def eval_rigor(
    experiment: Annotated[Path, typer.Option(help="Path to experiment YAML.")] = Path(
        "configs/experiment_default.yaml"
    ),
) -> None:
    """Run rigor audit: subspace geometry, matched-rank controls, rank sweep, shuffles, and QC."""
    exp_cfg = load_experiment_config(experiment)
    summary = run_rigor_audit(exp_cfg)

    geom = summary["subspace_geometry"]
    shuf = summary["negative_control_label_shuffles"]
    cov = summary["qc_and_well_layout_confounders"]["covariate_adjusted_regression"]
    console.print(
        f"[bold cyan]Rigor Audit Complete[/bold cyan]\n"
        f"Principal cosines U_null5 vs U_all5: {geom['principal_cos_U_null5_vs_U_all5']}\n"
        f"cos(u_null1, global_mean)={geom['cos_u_null1_vs_global_mean']} | "
        f"U_null5 vs UMI slope={geom['principal_cos_U_null5_vs_umi_slope']}\n"
        f"Shuffled Murcko within-fold PDS (5 seeds): "
        f"raw={shuf['mean_pds_full_shuffled']}, "
        f"TargetNull_k5={shuf['mean_pds_residual_shuffled']}, "
        f"AllDrugs_SVD_k5={shuf['mean_pds_all_drugs_svd_k5_shuffled']}\n"
        f"QC/RMS covariate-adjusted regression: R2={cov['r2_explained_by_UMI_genes_RMS']}, "
        f"ABC vs DE p={cov['ABC_vs_DE_raw_p']} -> {cov['ABC_vs_DE_after_QC_RMS_p']}, "
        f"Approved vs Non p={cov['Approved_vs_Non_raw_p']} -> "
        f"{cov['Approved_vs_Non_after_QC_RMS_p']}"
    )


@app.command("prep-gpu-bundle")
def prep_gpu_bundle(
    experiment: Annotated[Path, typer.Option(help="Path to experiment YAML.")] = Path(
        "configs/experiment_default.yaml"
    ),
) -> None:
    """Package compact float32/float16 bundle for the 6-H100 Modal GPU sweep."""
    exp_cfg = load_experiment_config(experiment)
    meta = build_gpu_sweep_bundle(exp_cfg)
    mb = meta["bundle_bytes"] / (1024**2)
    console.print(
        f"[green]Built Modal GPU bundle:[/green] data/interim/gpu_sweep_bundle.npz "
        f"({mb:.1f} MB) | "
        f"drugs={meta['n_drugs']}, cells={meta['n_cells']}, pairs={meta['n_cell_drug_pairs_5uM']}"
    )


@app.command("eval-replogle-rpe1")
def eval_replogle_rpe1(
    experiment: Annotated[Path, typer.Option(help="Path to experiment YAML.")] = Path(
        "configs/experiment_default.yaml"
    ),
    dose_um: Annotated[float, typer.Option(help="Tahoe drug dose (uM) to evaluate.")] = 5.0,
) -> None:
    """Run frozen external validation on untouched Replogle RPE1 Perturb-seq."""
    exp_cfg = load_experiment_config(experiment)
    summary = run_replogle_rpe1_external(exp_cfg, dose_uM=dose_um)
    console.print(
        f"[bold cyan]External Validation: Replogle RPE1[/bold cyan] "
        f"(targets={summary['n_replogle_rpe1_targets']}, "
        f"active={summary['n_crispri_active_rpe1_targets']}, "
        f"shared_expr_genes={summary['n_shared_genes_expressed']})"
    )
    for mode in ("oof_target_family_5fold", "frozen_full_tahoe_deployment"):
        console.print(f"\n[bold underline]{mode}[/bold underline]")
        for sname, block in summary[mode].items():
            console.print(f"\n[bold]{sname}[/bold]")
            for cname, m in block["conditions"].items():
                console.print(
                    f"  {cname:24s} n={m['n_drugs']} | mean={m['mean_pct_rank']:.4f} "
                    f"{m['mean_pct_ci95']} | top1%={m['top1pct_recall']:.4f} | "
                    f"top5%={m['top5pct_recall']:.4f} | MRR={m['mrr']:.5f}"
                )


@app.command("eval-clinical")
def eval_clinical(
    experiment: Annotated[Path, typer.Option(help="Path to experiment YAML.")] = Path(
        "configs/experiment_default.yaml"
    ),
    force_refresh: Annotated[
        bool, typer.Option(help="Re-query ChEMBL & Open Targets even if local cache exists.")
    ] = False,
) -> None:
    """Run Open Targets & ChEMBL clinical safety audit and export Table S2."""
    exp_cfg = load_experiment_config(experiment)
    summary = run_clinical_catalog(exp_cfg, force_refresh=force_refresh)
    cc = summary["clinical_counts_mapped_parents"]
    console.print(
        f"[bold cyan]Clinical Safety Audit & Table S2 Complete[/bold cyan]\n"
        f"Mapped parents: {summary['n_unique_parents_mapped_chembl']} / "
        f"{summary['n_unique_parents_total']} ChEMBL | "
        f"{summary['n_unique_parents_mapped_opentargets']} Open Targets\n"
        f"Clinical counts: {cc}\n"
        f"All-parent safety warning vs nuis_frac: "
        f"{summary['tests_all_mapped_parents']['nuis_frac_safety_warning_vs_none']}\n"
        f"Approved-only safety warning vs nuis_frac: "
        f"{summary['tests_approved_parents_only']['nuis_frac_safety_warning_vs_none']}\n"
        f"Target-null PRISM killers (>=3) spotlight: "
        f"{len(summary['tests_target_null_prism_killers']['spotlight_target_null_killers_ge3'])} "
        f"drugs\n"
        f"Exported: {summary['supplementary_table_s2_path']} "
        f"({summary['n_rows_supplementary_table_s2']} rows)"
    )


@app.command("make-figures")
def make_figures(
    experiment: Annotated[Path, typer.Option(help="Path to experiment YAML.")] = Path(
        "configs/experiment_default.yaml"
    ),
) -> None:
    """Generate all 6 publication figures (PNG + PDF) and summary Tables 1-2."""
    exp_cfg = load_experiment_config(experiment)
    out = generate_all_figures_and_tables(exp_cfg)
    console.print("[bold green]Generated 6 publication figures (PNG + PDF):[/bold green]")
    for key, paths in out["figures"].items():
        console.print(f"  {key}: {', '.join(paths)}")
    console.print("[bold green]Generated summary tables:[/bold green]")
    for key, path in out["tables"].items():
        console.print(f"  {key}: {path}")


if __name__ == "__main__":
    app()
