"""Command-line interface for moadecomp."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from moadecomp import __version__
from moadecomp.config import load_data_manifest, load_experiment_config
from moadecomp.data.curate_phase1 import run_phase1_curation
from moadecomp.data.fetch_phase1 import fetch_phase1_assets
from moadecomp.data.phase0_fetch import fetch_phase0_assets
from moadecomp.data.phase0_pie import run_phase0_pie_inspection
from moadecomp.data.phase0_replogle import fetch_replogle_bulk
from moadecomp.eval.phase0_gate1 import run_gate1_audit
from moadecomp.eval.phase0_gate2 import fetch_pie_matrices, run_gate2_kill_test
from moadecomp.eval.phase0_gate3 import run_gate3_replogle_ablation
from moadecomp.eval.phase0_plate_check import run_plate_centered_check
from moadecomp.eval.phase0_sanity import run_phase0_sanity_audit
from moadecomp.eval.phase3_prism_decomp import run_phase3a_prism_decomp
from moadecomp.eval.phase3_replogle_ablation import run_phase3b_replogle_ablation
from moadecomp.eval.phase3_shortcut_audit import run_phase3c_shortcut_audit
from moadecomp.eval.phase4_gpu_prep import build_phase4_gpu_bundle
from moadecomp.eval.phase4_rigor_audit import run_phase4a_rigor_audit
from moadecomp.eval.phase5_clinical_catalog import run_phase5b_clinical_and_catalog
from moadecomp.eval.phase5_rpe1_external import run_phase5a_rpe1_external
from moadecomp.features.splits import build_phase2_splits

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
    console.print("Workflow: Phase-gated computational biology pipeline (Phase 0A active)")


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
    table.add_column("Phase", justify="right")
    table.add_column("SHA-256 Pinned")
    for name, src in data_cfg.sources.items():
        pinned = "yes" if src.sha256 else "pending"
        table.add_row(name, src.provider, str(src.phase), pinned)

    console.print(table)
    console.print(
        f"[green]Config valid.[/green] Seed={exp_cfg.seed}, "
        f"well_grouping={exp_cfg.splits.enforce_well_grouping}, "
        f"null_thresh<={exp_cfg.phase0_kill_test.target_null_max_log2_tpm1}, "
        f"high_thresh>={exp_cfg.phase0_kill_test.target_high_min_log2_tpm1}"
    )


@app.command("phase0-fetch")
def phase0_fetch(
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
    out = fetch_phase0_assets(
        raw_dir=exp_cfg.paths.raw_dir,
        depmap_source_dir=depmap_source_dir,
    )
    console.print(f"[green]Saved SHA-256 receipt:[/green] {out['receipt_path']}")
    console.print(f"[green]Saved HF inventory:[/green] {out['inventory_path']}")
    for rel_path, meta in out["receipt"]["schemas"].items():
        console.print(f"\n[bold]{rel_path}[/bold] shape={meta['shape']}")
        console.print(f"  columns={meta['columns']}")


@app.command("phase0-gate1")
def phase0_gate1(
    experiment: Annotated[Path, typer.Option(help="Path to experiment YAML.")] = Path(
        "configs/experiment_default.yaml"
    ),
) -> None:
    """Run Phase 0A Gate 1: single-target drug target-null vs. target-high coverage audit."""
    exp_cfg = load_experiment_config(experiment)
    summary = run_gate1_audit(exp_cfg)

    cmap = summary["cell_line_mapping"]
    dc = summary["drug_coverage_counts"]
    status = (
        "[bold green]PASS[/bold green]" if summary["gate1_passed"] else "[bold red]FAIL[/bold red]"
    )

    console.print(f"\nPhase 0A Gate 1 Status: {status}")
    console.print(
        f"Cell lines mapped to DepMap expression: "
        f"{cmap['n_matched_depmap_expression']} / {cmap['n_tahoe_unique_cell_lines']}"
    )
    console.print(
        f"Unique drugs: {dc['n_unique_drugs']} | "
        f"Single-target: {dc['n_drugs_single_target']} | "
        f"In DepMap expr: {dc['n_single_target_in_depmap_expr']} | "
        f"Qualifying (>=5 null & >=5 high): [bold]{dc['n_qualifying_drugs']}[/bold] "
        f"(gate >= {summary['gate1_threshold_min_drugs']})"
    )
    console.print("Wrote results/phase0/gate1_coverage_summary.json and gate1_qualifying_drugs.csv")


@app.command("phase0-inspect-pie")
def phase0_inspect_pie(
    experiment: Annotated[Path, typer.Option(help="Path to experiment YAML.")] = Path(
        "configs/experiment_default.yaml"
    ),
) -> None:
    """Inspect PIE_tahoe100m sizes/schema and audit target-null strata on sequenced lines."""
    exp_cfg = load_experiment_config(experiment)
    report = run_phase0_pie_inspection(exp_cfg)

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


@app.command("phase0-fetch-pie")
def phase0_fetch_pie(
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


@app.command("phase0-gate2")
def phase0_gate2(
    experiment: Annotated[Path, typer.Option(help="Path to experiment YAML.")] = Path(
        "configs/experiment_default.yaml"
    ),
    active_deg_thresh: Annotated[
        int, typer.Option(help="Minimum median DEGs in target-null lines to call active.")
    ] = 25,
) -> None:
    """Run Phase 0B Gate 2: target-null persistence, cross-well replication, and SVD audit."""
    exp_cfg = load_experiment_config(experiment)
    summary = run_gate2_kill_test(exp_cfg, active_deg_thresh=active_deg_thresh)

    status = (
        "[bold green]PASS[/bold green]" if summary["gate2_passed"] else "[bold red]FAIL[/bold red]"
    )
    ov = summary["overall_target_null_audit"]
    console.print(f"\nPhase 0B Gate 2 Status: {status}")
    console.print(
        f"Persistent target-null drugs (Strata A+B+C): "
        f"[bold]{ov['n_persistent_target_null_drugs']} / {ov['n_auditable_drugs_strata_abc']}[/bold] "  # noqa: E501
        f"({ov['persistent_fraction']:.1%}, gate >= {summary['gate2_threshold_persistent_frac']:.0%})"  # noqa: E501
    )
    console.print(f"Stratum breakdown: {summary['stratum_breakdown']}")
    console.print(f"SVD shared subspace: {summary['target_null_shared_subspace_svd']}")
    console.print(
        "Wrote results/phase0/phase0_gate2_summary.json and phase0_gate2_cross_dose_audit.csv"
    )


@app.command("phase0-sanity")
def phase0_sanity(
    experiment: Annotated[Path, typer.Option(help="Path to experiment YAML.")] = Path(
        "configs/experiment_default.yaml"
    ),
    expr_min_ctrl_mean: Annotated[
        float, typer.Option(help="Minimum median ctrl_mean across contexts for expressed genes.")
    ] = 0.1,
) -> None:
    """Run Phase 0B sanity check: ctrl_means artifact, drug-centering, and NR3C1 control."""
    exp_cfg = load_experiment_config(experiment)
    summary = run_phase0_sanity_audit(exp_cfg, expr_min_ctrl_mean=expr_min_ctrl_mean)

    ec = summary["expressed_centered_gate2"]
    console.print(f"[bold]ctrl_means shape:[/bold] {summary['ctrl_means_shape']}")
    console.print(f"Suspect PC1 gene ctrl_means: {summary['suspect_pc1_genes_median_ctrl_mean']}")
    console.print(
        f"Expressed genes (>= {expr_min_ctrl_mean}): {summary['n_genes_expressed_ge_01']} / \
        {summary['n_genes_total']}"
    )
    console.print(f"Median DEGs drop: {summary['median_degs_drop_all_to_expr01_to_expr05']}")
    console.print(
        f"Dexamethasone (NR3C1) control: {summary['dexamethasone_nr3c1_positive_control']}"
    )
    console.print(
        f"[bold cyan]Expressed & Drug-Centered Persistent Target-Null:[/bold cyan] "
        f"{ec['n_true_persistent']} / {ec['n_auditable_drugs']} \
        ({ec['true_persistent_fraction']:.1%}) | "
        f"self cos={ec['median_self_centered_cosine']} vs random \
        cos={ec['random_unrelated_centered_cosine_median']}"
    )
    console.print(f"Expressed SVD: {summary['expressed_centered_svd']}")


@app.command("phase0-plate-check")
def phase0_plate_check(
    experiment: Annotated[Path, typer.Option(help="Path to experiment YAML.")] = Path(
        "configs/experiment_default.yaml"
    ),
) -> None:
    """Verify target-null persistence after within-(context, plate) centering and \
        cross-plate check."""
    exp_cfg = load_experiment_config(experiment)
    summary = run_plate_centered_check(exp_cfg)
    cp = summary["strict_cross_plate_dose_pairs"]
    sp = summary["same_plate_dose_pairs"]
    console.print(f"[bold]Same-plate dose pairs:[/bold] {sp}")
    console.print(f"[bold cyan]Strict cross-plate dose pairs (plate-centered):[/bold cyan] {cp}")
    console.print(f"[bold]Salt-form concordance:[/bold] {summary['salt_form_concordance']}")
    console.print(f"[bold]Cross-plate SVD:[/bold] {summary['strict_cross_plate_svd']}")


@app.command("phase0-fetch-replogle")
def phase0_fetch_replogle(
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


@app.command("phase0-gate3")
def phase0_gate3(
    experiment: Annotated[Path, typer.Option(help="Path to experiment YAML.")] = Path(
        "configs/experiment_default.yaml"
    ),
    dose_um: Annotated[float, typer.Option(help="Tahoe drug dose (uM) to evaluate.")] = 5.0,
) -> None:
    """Run Phase 0C Gate 3: Replogle K562 cross-modality target retrieval ablation."""
    exp_cfg = load_experiment_config(experiment)
    summary = run_gate3_replogle_ablation(exp_cfg, dose_uM=dose_um)

    console.print(
        f"[bold cyan]Gate 3 Replogle K562 Retrieval[/bold cyan] "
        f"(dose={summary['dose_uM']} uM, targets={summary['n_replogle_targets_valid']}, "
        f"shared_expr_genes={summary['n_shared_genes_expressed']}, "
        f"null_basis_drugs={summary['n_null_pool_drugs_for_basis']})"
    )
    for name, block in summary["ablation"].items():
        console.print(f"\n[bold]{name}[/bold]")
        for cname, metrics in block["conditions"].items():
            console.print(f"  {cname}: {metrics}")
        console.print(f"  Bootstrap CIs: {block['paired_bootstrap']}")


@app.command("phase1-fetch")
def phase1_fetch(
    experiment: Annotated[Path, typer.Option(help="Path to experiment YAML.")] = Path(
        "configs/experiment_default.yaml"
    ),
    depmap_source_dir: Annotated[
        Path | None, typer.Option(help="Directory containing existing DepMap raw CSVs.")
    ] = None,
) -> None:
    """Fetch PRISM 24Q2 + Replogle RPE1, copy Chronos, and write unified download_receipt.json."""
    exp_cfg = load_experiment_config(experiment)
    receipt = fetch_phase1_assets(
        raw_dir=exp_cfg.paths.raw_dir,
        depmap_source_dir=depmap_source_dir,
    )
    console.print(
        f"[green]Verified {receipt['n_files_verified']} raw files[/green] -> "
        f"data/raw/download_receipt.json"
    )
    console.print(f"PRISM Figshare files: {receipt['prism_available_figshare_files']}")
    for name, schema in receipt["phase1_new_schemas"].items():
        console.print(f"\n[bold]{name}[/bold]: {schema}")


@app.command("phase1-curate")
def phase1_curate(
    experiment: Annotated[Path, typer.Option(help="Path to experiment YAML.")] = Path(
        "configs/experiment_default.yaml"
    ),
) -> None:
    """Build Phase 1 canonical 1:1 tables and write curation_exclusion_log.json."""
    exp_cfg = load_experiment_config(experiment)
    log = run_phase1_curation(exp_cfg)
    cl = log["cell_lines"]
    dp = log["drugs_and_prism"]
    console.print(
        f"[green]Phase 1 Curation Complete.[/green] "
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


@app.command("phase2-splits")
def phase2_splits(
    experiment: Annotated[Path, typer.Option(help="Path to experiment YAML.")] = Path(
        "configs/experiment_default.yaml"
    ),
) -> None:
    """Build and audit all Phase 2 strict anti-leakage splits."""
    exp_cfg = load_experiment_config(experiment)
    audit = build_phase2_splits(exp_cfg)
    console.print("[green]Phase 2 Strict Anti-Leakage Splits Built & Audited:[/green]")
    for axis in (
        "murcko_scaffold_split",
        "target_family_split",
        "plate_batch_split",
        "cell_line_split",
    ):
        console.print(f"  [bold]{axis}[/bold]: {audit[axis]}")
    console.print(
        f"[yellow]Naive random split leakage preview (for Phase 4):[/yellow] "
        f"{audit['naive_random_leakage_preview']}"
    )


@app.command("phase3-prism")
def phase3_prism(
    experiment: Annotated[Path, typer.Option(help="Path to experiment YAML.")] = Path(
        "configs/experiment_default.yaml"
    ),
    dose_um: Annotated[float, typer.Option(help="Tahoe drug dose (uM) to analyze.")] = 5.0,
    null_k: Annotated[int, typer.Option(help="Number of target-null basis components.")] = 5,
) -> None:
    """Run Phase 3A: OOF PRISM viability validation and pan-atlas MoA decomposition."""
    exp_cfg = load_experiment_config(experiment)
    summary = run_phase3a_prism_decomp(exp_cfg, dose_uM=dose_um, null_k=null_k)

    console.print(
        f"[bold cyan]Phase 3A Complete[/bold cyan] "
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
    console.print(
        f"\nDrugs killing >=3 target-null lines in single-line PRISM: "
        f"[bold]{summary['n_drugs_killing_ge3_target_null_lines_in_prism']}[/bold]"
    )


@app.command("phase3-replogle")
def phase3_replogle(
    experiment: Annotated[Path, typer.Option(help="Path to experiment YAML.")] = Path(
        "configs/experiment_default.yaml"
    ),
    dose_um: Annotated[float, typer.Option(help="Tahoe drug dose (uM) to evaluate.")] = 5.0,
) -> None:
    """Run Phase 3B: 5-fold target_family 7-condition component ablation on Replogle K562."""
    exp_cfg = load_experiment_config(experiment)
    summary = run_phase3b_replogle_ablation(exp_cfg, dose_uM=dose_um)
    console.print(
        f"[bold cyan]Phase 3B Replogle K562 Ablation[/bold cyan] "
        f"(dose={summary['dose_uM']} uM, split={summary['split_axis']})"
    )
    for sname, block in summary["strata"].items():
        console.print(f"\n[bold]{sname}[/bold]")
        for cname, m in block["conditions"].items():
            console.print(
                f"  {cname:24s} n={m['n_drugs']} | mean={m['mean_pct_rank']:.4f} "
                f"{m['mean_pct_ci95']} | top1%={m['top1pct_recall']:.4f} | "
                f"top5%={m['top5pct_recall']:.4f} | MRR={m['mrr']:.5f}"
            )


@app.command("phase3-shortcut")
def phase3_shortcut(
    experiment: Annotated[Path, typer.Option(help="Path to experiment YAML.")] = Path(
        "configs/experiment_default.yaml"
    ),
    dose_um: Annotated[float, typer.Option(help="Tahoe drug dose (uM) to audit.")] = 5.0,
    null_k: Annotated[int, typer.Option(help="Number of target-null basis components.")] = 5,
) -> None:
    """Run Phase 3C: Perturbation-prediction shortcut and leakage-inflation audit."""
    exp_cfg = load_experiment_config(experiment)
    summary = run_phase3c_shortcut_audit(exp_cfg, dose_uM=dose_um, null_k=null_k)
    console.print(
        f"[bold cyan]Phase 3C Shortcut & Leakage Audit[/bold cyan] "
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


@app.command("phase4-rigor")
def phase4_rigor(
    experiment: Annotated[Path, typer.Option(help="Path to experiment YAML.")] = Path(
        "configs/experiment_default.yaml"
    ),
) -> None:
    """Run Phase 4A: Mean vs target-null disentanglement, dose scaling, shuffles, and QC audit."""
    exp_cfg = load_experiment_config(experiment)
    summary = run_phase4a_rigor_audit(exp_cfg)

    mvn = summary["mean_vs_target_null_disentanglement"]
    console.print(
        f"[bold cyan]Phase 4A Rigor Audit Complete[/bold cyan]\n"
        f"Cosine(global_mean, target_null u1): {mvn['mean_cosine_global_mean_vs_u1']}\n"
        f"Centered non-mean null (k=4) over-concentration: "
        f"{mvn['centered_non_mean_null_c4_energy']}\n"
        f"Murcko shortcut disentanglement: "
        f"{mvn['murcko_scaffold_shortcut_disentanglement']['metrics']}\n"
        f"Shuffle negative controls (5 seeds): "
        f"{summary['negative_control_label_shuffles']['mean_r_residual_shuffled']} r_res, "
        f"{summary['negative_control_label_shuffles']['mean_pds_residual_shuffled']} pds_res\n"
        f"Well/QC confounders: {summary['qc_and_well_layout_confounders']['correlations']}"
    )


@app.command("phase4-prep-gpu")
def phase4_prep_gpu(
    experiment: Annotated[Path, typer.Option(help="Path to experiment YAML.")] = Path(
        "configs/experiment_default.yaml"
    ),
) -> None:
    """Package compact float32/float16 bundle for the 6-H100 Modal GPU sweep."""
    exp_cfg = load_experiment_config(experiment)
    meta = build_phase4_gpu_bundle(exp_cfg)
    mb = meta["bundle_bytes"] / (1024**2)
    console.print(
        f"[green]Built Modal GPU bundle:[/green] data/interim/phase4b_gpu_bundle.npz \
        ({mb:.1f} MB) | "
        f"drugs={meta['n_drugs']}, cells={meta['n_cells']}, pairs={meta['n_cell_drug_pairs_5uM']}"
    )


@app.command("phase5-rpe1")
def phase5_rpe1(
    experiment: Annotated[Path, typer.Option(help="Path to experiment YAML.")] = Path(
        "configs/experiment_default.yaml"
    ),
    dose_um: Annotated[float, typer.Option(help="Tahoe drug dose (uM) to evaluate.")] = 5.0,
) -> None:
    """Run Phase 5A: Frozen external validation on untouched Replogle RPE1 Perturb-seq."""
    exp_cfg = load_experiment_config(experiment)
    summary = run_phase5a_rpe1_external(exp_cfg, dose_uM=dose_um)
    console.print(
        f"[bold cyan]Phase 5A External Validation: Replogle RPE1[/bold cyan] "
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


@app.command("phase5-clinical")
def phase5_clinical(
    experiment: Annotated[Path, typer.Option(help="Path to experiment YAML.")] = Path(
        "configs/experiment_default.yaml"
    ),
    force_refresh: Annotated[
        bool, typer.Option(help="Re-query ChEMBL & Open Targets even if local cache exists.")
    ] = False,
) -> None:
    """Run Phase 5B/5C: Open Targets & ChEMBL clinical safety audit and export Table S2."""
    exp_cfg = load_experiment_config(experiment)
    summary = run_phase5b_clinical_and_catalog(exp_cfg, force_refresh=force_refresh)
    cc = summary["clinical_counts_mapped_parents"]
    console.print(
        f"[bold cyan]Phase 5B Clinical Audit & Table S2 Complete[/bold cyan]\n"
        f"Mapped parents: {summary['n_unique_parents_mapped_chembl']} / "
        f"{summary['n_unique_parents_total']} ChEMBL | "
        f"{summary['n_unique_parents_mapped_opentargets']} Open Targets\n"
        f"Clinical counts: {cc}\n"
        f"All-parent safety warning vs nuis_frac: "
        f"{summary['tests_all_mapped_parents']['nuis_frac_safety_warning_vs_none']}\n"
        f"Approved-only safety warning vs nuis_frac: "
        f"{summary['tests_approved_parents_only']['nuis_frac_safety_warning_vs_none']}\n"
        f"Target-null PRISM killers (>=3) spotlight: "
        f"{len(summary['tests_target_null_prism_killers']['spotlight_target_null_killers_ge3'])} \
            drugs\n"
        f"Exported: {summary['supplementary_table_s2_path']} "
        f"({summary['n_rows_supplementary_table_s2']} rows)"
    )


if __name__ == "__main__":
    app()
