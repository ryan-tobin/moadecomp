"""Phase 4B: 6-H100 parallel Modal cloud GPU neural & foundation-model shortcut sweep.

Run locally after `moadecomp phase4-prep-gpu`:
    modal run scripts/modal_phase4_sweep.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import modal

app = modal.App("moadecomp-phase4b-h100")

gpu_image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch>=2.4",
    "transformers>=4.45",
    "numpy>=1.26",
    "scipy>=1.13",
    "scikit-learn>=1.5",
    "pandas>=2.2",
    "huggingface-hub>=0.25",
)

vol = modal.Volume.from_name("moadecomp-phase4b-vol", create_if_missing=True)
VOL_PATH = "/vol"
CHEMBERTA_ID = "DeepChem/ChemBERTa-77M-MTR"


def _fit_null_basis(y_null_train: Any, k: int = 5) -> Any:
    import numpy as np
    import torch

    x = np.nan_to_num(np.asarray(y_null_train, dtype=np.float32), nan=0.0)
    if torch.cuda.is_available():
        xt = torch.tensor(x, dtype=torch.float32, device="cuda")
        _, _, vh = torch.linalg.svd(xt, full_matrices=False)
        return vh[: min(k, int(vh.shape[0]))].cpu().numpy().astype(np.float64)
    _, _, vt = np.linalg.svd(x.astype(np.float64), full_matrices=False)
    return np.asarray(vt[: min(k, vt.shape[0])], dtype=np.float64)


def _decompose(y: Any, basis: Any) -> tuple[Any, Any]:
    import numpy as np

    arr = np.asarray(y, dtype=np.float64)
    y_nuis = (arr @ basis.T) @ basis
    return y_nuis, arr - y_nuis


def _profile_pearson(y_true: Any, y_pred: Any) -> Any:
    import numpy as np

    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    yt_c = yt - yt.mean(axis=1, keepdims=True)
    yp_c = yp - yp.mean(axis=1, keepdims=True)
    num = np.sum(yt_c * yp_c, axis=1)
    den = np.linalg.norm(yt_c, axis=1) * np.linalg.norm(yp_c, axis=1)
    return np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0)


def _within_fold_pds(y_true: Any, y_pred: Any) -> Any:
    """Strict within-fold PDS (never mixes different folds' bases; shuffled == 0.500)."""
    import numpy as np

    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    yt_n = yt / np.maximum(np.linalg.norm(yt, axis=1, keepdims=True), 1e-12)
    yp_n = yp / np.maximum(np.linalg.norm(yp, axis=1, keepdims=True), 1e-12)
    sim = yp_n @ yt_n.T
    n = int(sim.shape[0])
    if n < 2:
        return np.full(n, 0.5, dtype=np.float64)
    diag = np.diag(sim)[:, None]
    return (sim < diag).sum(axis=1).astype(np.float64) / float(n - 1)


def _group_mean_by_id(mat: Any, group_ids: Any, min_count: int = 1) -> Any:
    """Fast O(N) per-group mean without repeated boolean-mask scans."""
    from collections import defaultdict

    import numpy as np

    buckets: dict[int, list[int]] = defaultdict(list)
    for pos, gid in enumerate(group_ids.tolist()):
        buckets[int(gid)].append(pos)
    rows = [
        mat[idxs].mean(axis=0) for gid in sorted(buckets) if len(idxs := buckets[gid]) >= min_count
    ]
    return np.vstack(rows) if rows else np.empty((0, mat.shape[1]), dtype=mat.dtype)


def _extract_chemberta_embeddings(smiles_list: list[str], device: str) -> Any:
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(CHEMBERTA_ID)
    if tok is None:
        raise RuntimeError(f"Failed to load tokenizer {CHEMBERTA_ID}")
    enc = AutoModel.from_pretrained(CHEMBERTA_ID).to(device)
    enc.eval()
    embs: list[Any] = []
    with torch.no_grad():
        for start in range(0, len(smiles_list), 64):
            batch = smiles_list[start : start + 64]
            inputs = tok(
                batch, padding=True, truncation=True, max_length=256, return_tensors="pt"
            ).to(device)
            out = enc(**inputs).last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1).float()
            pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
            embs.append(pooled.cpu().numpy().astype(np.float32))
    return np.vstack(embs)


def _train_residual_mlp(
    x_tr: Any,
    y_tr: Any,
    x_te: Any,
    seed: int,
    device: str,
    loss_mode: str = "mse",
    hidden_dim: int = 512,
    epochs: int = 120,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    batch_size: int = 64,
) -> Any:
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(seed)
    np.random.seed(seed)

    in_dim = int(x_tr.shape[1])
    out_dim = int(y_tr.shape[1])

    class ResMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_proj = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(0.25),
            )
            self.block = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(0.25),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
            )
            self.head = nn.Linear(hidden_dim, out_dim)

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            h = self.in_proj(z)
            h = F.gelu(h + self.block(h))
            return self.head(h)

    model = ResMLP().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    xt = torch.tensor(x_tr, dtype=torch.float32, device=device)
    yt = torch.tensor(y_tr, dtype=torch.float32, device=device)
    n = int(xt.shape[0])

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            xb, yb = xt[idx], yt[idx]
            pred = model(xb)
            mse = F.mse_loss(pred, yb)
            if loss_mode == "cos_mse":
                cos_loss = 1.0 - F.cosine_similarity(pred, yb, dim=1).mean()
                loss = mse + 0.5 * cos_loss
            else:
                loss = mse
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        xe = torch.tensor(x_te, dtype=torch.float32, device=device)
        preds: list[Any] = []
        for s in range(0, int(xe.shape[0]), 256):
            preds.append(model(xe[s : s + 256]).cpu().numpy().astype(np.float64))
    return np.vstack(preds)


def _eval_drug_cv_mlp(
    x_feat: Any,
    y_full: Any,
    y_null: Any,
    has_null: Any,
    folds: Any,
    seed: int,
    device: str,
    loss_mode: str,
    train_on_residual: bool = False,
    shuffle_x: bool = False,
    null_k: int = 5,
    epochs: int = 120,
) -> dict[str, float]:
    import numpy as np
    from sklearn.preprocessing import StandardScaler

    x_use = x_feat.copy()
    if shuffle_x:
        rng = np.random.default_rng(seed + 10000)
        x_use = x_use[rng.permutation(len(x_use))]

    r_full_all: list[float] = []
    r_nuis_all: list[float] = []
    r_res_all: list[float] = []
    r_mean_sub_all: list[float] = []
    pds_full_all: list[float] = []
    pds_mean_sub_all: list[float] = []
    pds_res_all: list[float] = []
    true_nuis_e: list[float] = []
    pred_nuis_e: list[float] = []
    align_shares: list[float] = []

    for f in sorted(set(folds.tolist())):
        te = folds == int(f)
        tr = ~te
        scaler = StandardScaler()
        x_tr = scaler.fit_transform(x_use[tr]).astype(np.float32)
        x_te = scaler.transform(x_use[te]).astype(np.float32)

        basis = _fit_null_basis(y_null[tr & has_null], k=null_k)
        tr_mean = y_full[tr].mean(axis=0, keepdims=True)
        _, y_tr_res = _decompose(y_full[tr], basis)
        y_te_nuis, y_te_res = _decompose(y_full[te], basis)

        y_target = y_tr_res if train_on_residual else y_full[tr]
        p_te = _train_residual_mlp(
            x_tr,
            y_target,
            x_te,
            seed=seed + int(f),
            device=device,
            loss_mode=loss_mode,
            epochs=epochs,
        )

        if train_on_residual:
            # Evaluate direct residual model cleanly against y_te_res (subtracting train res mean)
            res_mean = y_tr_res.mean(axis=0, keepdims=True)
            r_res_all.extend(_profile_pearson(y_te_res - res_mean, p_te - res_mean).tolist())
            pds_res_all.extend(_within_fold_pds(y_te_res - res_mean, p_te - res_mean).tolist())
            continue

        p_nuis, p_res = _decompose(p_te, basis)
        res_mean = y_tr_res.mean(axis=0, keepdims=True)

        r_full_all.extend(_profile_pearson(y_full[te], p_te).tolist())
        r_nuis_all.extend(_profile_pearson(y_te_nuis, p_nuis).tolist())
        r_mean_sub_all.extend(_profile_pearson(y_full[te] - tr_mean, p_te - tr_mean).tolist())
        r_res_all.extend(_profile_pearson(y_te_res - res_mean, p_res - res_mean).tolist())

        # Strictly within-fold PDS!
        pds_full_all.extend(_within_fold_pds(y_full[te], p_te).tolist())
        pds_mean_sub_all.extend(_within_fold_pds(y_full[te] - tr_mean, p_te - tr_mean).tolist())
        pds_res_all.extend(_within_fold_pds(y_te_res - res_mean, p_res - res_mean).tolist())

        te_e = np.sum(y_full[te] ** 2, axis=1)
        pe_e = np.sum(p_te**2, axis=1)
        true_nuis_e.extend((np.sum(y_te_nuis**2, axis=1) / np.maximum(te_e, 1e-12)).tolist())
        pred_nuis_e.extend((np.sum(p_nuis**2, axis=1) / np.maximum(pe_e, 1e-12)).tolist())

        d_nuis = np.sum(y_te_nuis * p_nuis, axis=1)
        d_res = np.sum(y_te_res * p_res, axis=1)
        d_tot = d_nuis + d_res
        pos = d_tot > 1e-6
        if np.any(pos):
            align_shares.extend((d_nuis[pos] / d_tot[pos]).tolist())

    if train_on_residual:
        return {
            "r_residual_centered": round(float(np.mean(r_res_all)), 4),
            "pds_residual_within_fold": round(float(np.mean(pds_res_all)), 4),
        }

    med_true_e = float(np.median(true_nuis_e))
    med_pred_e = float(np.median(pred_nuis_e))
    return {
        "r_full": round(float(np.mean(r_full_all)), 4),
        "r_nuisance_5D": round(float(np.mean(r_nuis_all)), 4),
        "r_global_mean_sub": round(float(np.mean(r_mean_sub_all)), 4),
        "r_residual_centered": round(float(np.mean(r_res_all)), 4),
        "pds_full_within_fold": round(float(np.mean(pds_full_all)), 4),
        "pds_global_mean_sub_within_fold": round(float(np.mean(pds_mean_sub_all)), 4),
        "pds_residual_within_fold": round(float(np.mean(pds_res_all)), 4),
        "true_nuis_E": round(med_true_e, 4),
        "pred_nuis_E": round(med_pred_e, 4),
        "overconcentration_ratio": round(med_pred_e / max(med_true_e, 1e-6), 3),
        "nuisance_alignment_share": round(float(np.median(align_shares)), 4)
        if align_shares
        else 0.0,
    }


def _eval_chemberta_finetune(
    smiles_list: list[str],
    y_full: Any,
    y_null: Any,
    has_null: Any,
    folds: Any,
    seed: int,
    device: str,
    null_k: int = 5,
    epochs: int = 25,
) -> dict[str, float]:
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(CHEMBERTA_ID)
    if tok is None:
        raise RuntimeError(f"Failed to load tokenizer {CHEMBERTA_ID}")
    enc_all = tok(smiles_list, padding=True, truncation=True, max_length=256, return_tensors="pt")
    input_ids = enc_all["input_ids"].to(device)
    attn_mask = enc_all["attention_mask"].to(device)
    out_dim = int(y_full.shape[1])

    r_full_all: list[float] = []
    r_mean_sub_all: list[float] = []
    r_res_all: list[float] = []
    pds_full_all: list[float] = []
    pds_mean_sub_all: list[float] = []
    pds_res_all: list[float] = []
    true_nuis_e: list[float] = []
    pred_nuis_e: list[float] = []
    align_shares: list[float] = []

    for f in sorted(set(folds.tolist())):
        torch.manual_seed(seed + int(f))
        te_idx = np.where(folds == int(f))[0]
        tr_idx = np.where(folds != int(f))[0]

        basis = _fit_null_basis(y_null[(folds != int(f)) & has_null], k=null_k)
        tr_mean = y_full[tr_idx].mean(axis=0, keepdims=True)
        _, y_tr_res = _decompose(y_full[tr_idx], basis)
        res_mean = y_tr_res.mean(axis=0, keepdims=True)
        y_te_nuis, y_te_res = _decompose(y_full[te_idx], basis)

        backbone = AutoModel.from_pretrained(CHEMBERTA_ID).to(device)
        # Freeze embeddings + lower layers; fine-tune top 2 encoder layers + linear head
        for name, param in backbone.named_parameters():
            unfreeze = any(k in name for k in ("layer.1", "layer.2", "pooler"))
            param.requires_grad = unfreeze
        hidden = int(backbone.config.hidden_size)
        head = nn.Sequential(nn.LayerNorm(hidden), nn.Dropout(0.2), nn.Linear(hidden, out_dim)).to(
            device
        )

        params = [p for p in backbone.parameters() if p.requires_grad] + list(head.parameters())
        opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        yt = torch.tensor(y_full[tr_idx], dtype=torch.float32, device=device)
        tr_t = torch.tensor(tr_idx, dtype=torch.long, device=device)
        te_t = torch.tensor(te_idx, dtype=torch.long, device=device)

        backbone.train()
        head.train()
        for _ in range(epochs):
            perm = torch.randperm(len(tr_idx), device=device)
            for s in range(0, len(tr_idx), 32):
                loc = perm[s : s + 32]
                g_idx = tr_t[loc]
                out = backbone(input_ids=input_ids[g_idx], attention_mask=attn_mask[g_idx])
                m = attn_mask[g_idx].unsqueeze(-1).float()
                pooled = (out.last_hidden_state * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-6)
                pred = head(pooled)
                loss = F.mse_loss(pred, yt[loc])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sched.step()

        backbone.eval()
        head.eval()
        with torch.no_grad():
            out = backbone(input_ids=input_ids[te_t], attention_mask=attn_mask[te_t])
            m = attn_mask[te_t].unsqueeze(-1).float()
            pooled = (out.last_hidden_state * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-6)
            p_te = head(pooled).cpu().numpy().astype(np.float64)

        p_nuis, p_res = _decompose(p_te, basis)
        r_full_all.extend(_profile_pearson(y_full[te_idx], p_te).tolist())
        r_mean_sub_all.extend(_profile_pearson(y_full[te_idx] - tr_mean, p_te - tr_mean).tolist())
        r_res_all.extend(_profile_pearson(y_te_res - res_mean, p_res - res_mean).tolist())
        pds_full_all.extend(_within_fold_pds(y_full[te_idx], p_te).tolist())
        pds_mean_sub_all.extend(_within_fold_pds(y_full[te_idx] - tr_mean, p_te - tr_mean).tolist())
        pds_res_all.extend(_within_fold_pds(y_te_res - res_mean, p_res - res_mean).tolist())

        te_e = np.sum(y_full[te_idx] ** 2, axis=1)
        pe_e = np.sum(p_te**2, axis=1)
        true_nuis_e.extend((np.sum(y_te_nuis**2, axis=1) / np.maximum(te_e, 1e-12)).tolist())
        pred_nuis_e.extend((np.sum(p_nuis**2, axis=1) / np.maximum(pe_e, 1e-12)).tolist())
        d_nuis = np.sum(y_te_nuis * p_nuis, axis=1)
        d_res = np.sum(y_te_res * p_res, axis=1)
        d_tot = d_nuis + d_res
        pos = d_tot > 1e-6
        if np.any(pos):
            align_shares.extend((d_nuis[pos] / d_tot[pos]).tolist())

    med_true_e = float(np.median(true_nuis_e))
    med_pred_e = float(np.median(pred_nuis_e))
    return {
        "r_full": round(float(np.mean(r_full_all)), 4),
        "r_global_mean_sub": round(float(np.mean(r_mean_sub_all)), 4),
        "r_residual_centered": round(float(np.mean(r_res_all)), 4),
        "pds_full_within_fold": round(float(np.mean(pds_full_all)), 4),
        "pds_global_mean_sub_within_fold": round(float(np.mean(pds_mean_sub_all)), 4),
        "pds_residual_within_fold": round(float(np.mean(pds_res_all)), 4),
        "true_nuis_E": round(med_true_e, 4),
        "pred_nuis_E": round(med_pred_e, 4),
        "overconcentration_ratio": round(med_pred_e / max(med_true_e, 1e-6), 3),
        "nuisance_alignment_share": round(float(np.median(align_shares)), 4)
        if align_shares
        else 0.0,
    }


def _eval_dual_encoder_pairs(
    chem_emb: Any,
    ccle_hvg: Any,
    pair_drug_idx: Any,
    pair_cell_idx: Any,
    pair_is_null: Any,
    y_pair: Any,
    pair_folds: Any,
    seed: int,
    device: str,
    shuffle_pairs: bool = False,
    null_k: int = 5,
    epochs: int = 25,
) -> dict[str, float]:
    """Train cell-line-conditioned dual encoder (ChemBERTa + CCLE PCA -> (drug, cell) LFC)."""
    import numpy as np
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    d_idx_use = pair_drug_idx.copy()
    c_idx_use = pair_cell_idx.copy()
    if shuffle_pairs:
        rng = np.random.default_rng(seed + 50000)
        perm = rng.permutation(len(d_idx_use))
        d_idx_use = d_idx_use[perm]
        c_idx_use = c_idx_use[perm]

    r_full_all: list[float] = []
    r_mean_sub_all: list[float] = []
    r_res_all: list[float] = []
    true_nuis_e: list[float] = []
    pred_nuis_e: list[float] = []
    align_shares: list[float] = []
    pds_full_all: list[float] = []
    pds_res_all: list[float] = []

    for f in sorted(set(pair_folds.tolist())):
        te = pair_folds == int(f)
        tr = ~te

        # Fit cell PCA strictly on training cell lines (zero cell-line leakage!)
        tr_cells = np.unique(c_idx_use[tr])
        c_scaler = StandardScaler()
        c_tr_scaled = c_scaler.fit_transform(ccle_hvg[tr_cells])
        n_comp = min(20, int(c_tr_scaled.shape[0]) - 1)
        pca = PCA(n_components=n_comp, random_state=seed)
        pca.fit(c_tr_scaled)
        cell_z_all = pca.transform(c_scaler.transform(ccle_hvg)).astype(np.float32)

        d_scaler = StandardScaler()
        tr_drugs = np.unique(d_idx_use[tr])
        d_scaler.fit(chem_emb[tr_drugs])
        drug_z_all = d_scaler.transform(chem_emb).astype(np.float32)

        x_tr = np.hstack([drug_z_all[d_idx_use[tr]], cell_z_all[c_idx_use[tr]]])
        x_te = np.hstack([drug_z_all[d_idx_use[te]], cell_z_all[c_idx_use[te]]])
        y_tr = y_pair[tr].astype(np.float32)
        y_te = y_pair[te].astype(np.float64)

        # Fit target-null basis strictly on training-fold target-null rows
        tr_null_rows = y_pair[tr & pair_is_null].astype(np.float32)
        tr_null_d = pair_drug_idx[tr & pair_is_null]
        basis = _fit_null_basis(_group_mean_by_id(tr_null_rows, tr_null_d, min_count=5), k=null_k)
        tr_mean = y_tr.mean(axis=0, keepdims=True).astype(np.float64)
        _, y_tr_res = _decompose(y_tr, basis)
        res_mean = y_tr_res.mean(axis=0, keepdims=True)

        p_te = _train_residual_mlp(
            x_tr,
            y_tr,
            x_te,
            seed=seed + int(f),
            device=device,
            loss_mode="mse",
            hidden_dim=512,
            epochs=epochs,
            lr=1e-3,
            batch_size=512,
        )

        y_te_nuis, y_te_res = _decompose(y_te, basis)
        p_nuis, p_res = _decompose(p_te, basis)

        r_full_all.extend(_profile_pearson(y_te, p_te).tolist())
        r_mean_sub_all.extend(_profile_pearson(y_te - tr_mean, p_te - tr_mean).tolist())
        r_res_all.extend(_profile_pearson(y_te_res - res_mean, p_res - res_mean).tolist())

        # Per-drug consensus PDS within test fold
        te_drugs = pair_drug_idx[te]
        if len(np.unique(te_drugs)) >= 5:
            yt_d = _group_mean_by_id(y_te, te_drugs)
            yp_d = _group_mean_by_id(p_te, te_drugs)
            yr_d = _group_mean_by_id(y_te_res - res_mean, te_drugs)
            pr_d = _group_mean_by_id(p_res - res_mean, te_drugs)
            pds_full_all.extend(_within_fold_pds(yt_d, yp_d).tolist())
            pds_res_all.extend(_within_fold_pds(yr_d, pr_d).tolist())

        te_e = np.sum(y_te**2, axis=1)
        pe_e = np.sum(p_te**2, axis=1)
        true_nuis_e.extend((np.sum(y_te_nuis**2, axis=1) / np.maximum(te_e, 1e-12)).tolist())
        pred_nuis_e.extend((np.sum(p_nuis**2, axis=1) / np.maximum(pe_e, 1e-12)).tolist())

        d_nuis = np.sum(y_te_nuis * p_nuis, axis=1)
        d_res = np.sum(y_te_res * p_res, axis=1)
        d_tot = d_nuis + d_res
        pos = d_tot > 1e-6
        if np.any(pos):
            align_shares.extend((d_nuis[pos] / d_tot[pos]).tolist())

    med_true_e = float(np.median(true_nuis_e))
    med_pred_e = float(np.median(pred_nuis_e))
    return {
        "r_full": round(float(np.mean(r_full_all)), 4),
        "r_global_mean_sub": round(float(np.mean(r_mean_sub_all)), 4),
        "r_residual_centered": round(float(np.mean(r_res_all)), 4),
        "pds_full_within_fold": round(float(np.mean(pds_full_all)), 4) if pds_full_all else 0.5,
        "pds_residual_within_fold": round(float(np.mean(pds_res_all)), 4) if pds_res_all else 0.5,
        "true_nuis_E": round(med_true_e, 4),
        "pred_nuis_E": round(med_pred_e, 4),
        "overconcentration_ratio": round(med_pred_e / max(med_true_e, 1e-6), 3),
        "nuisance_alignment_share": round(float(np.median(align_shares)), 4)
        if align_shares
        else 0.0,
    }


@app.function(
    image=gpu_image,
    gpu="H100",
    volumes={VOL_PATH: vol},
    timeout=1800,
)
def run_h100_task(task_name: str) -> dict[str, Any]:
    """Execute one of the 6 parallel Phase 4B H100 GPU sweep tasks."""
    import numpy as np
    import torch

    t0 = time.time()
    ckpt_dir = Path(f"{VOL_PATH}/results")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{task_name}.json"
    if ckpt_path.exists():
        return json.loads(ckpt_path.read_text(encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    data = np.load(f"{VOL_PATH}/phase4b_gpu_bundle.npz")
    meta = json.loads(Path(f"{VOL_PATH}/phase4b_meta.json").read_text(encoding="utf-8"))
    seeds: list[int] = [int(s) for s in meta["multi_seeds"]]
    smiles: list[str] = [str(s) for s in meta["smiles"]]

    split_map = {
        "murcko_scaffold": data["fold_murcko"],
        "target_family": data["fold_tfam"],
        "plate_batch": data["fold_plate"],
        "naive_random": data["fold_random"],
    }

    records: list[dict[str, Any]] = []

    if task_name == "morgan_mlp_strict":
        x_fp = data["x_fp"]
        for split_name, folds in split_map.items():
            for loss_mode in ("mse", "cos_mse"):
                for s in seeds:
                    m = _eval_drug_cv_mlp(
                        x_fp,
                        data["yc_500"],
                        data["yn_500"],
                        data["hn_500"],
                        folds,
                        seed=s,
                        device=device,
                        loss_mode=loss_mode,
                    )
                    records.append(
                        {"task": task_name, "split": split_name, "loss": loss_mode, "seed": s, **m}
                    )
            # Direct residual training on murcko/tfam/plate
            if split_name != "naive_random":
                for s in seeds[:3]:
                    m_dir = _eval_drug_cv_mlp(
                        x_fp,
                        data["yc_500"],
                        data["yn_500"],
                        data["hn_500"],
                        folds,
                        seed=s,
                        device=device,
                        loss_mode="mse",
                        train_on_residual=True,
                    )
                    records.append(
                        {
                            "task": task_name,
                            "split": split_name,
                            "loss": "direct_res_mse",
                            "seed": s,
                            **m_dir,
                        }
                    )
        for s in seeds:
            m_shuf = _eval_drug_cv_mlp(
                x_fp,
                data["yc_500"],
                data["yn_500"],
                data["hn_500"],
                split_map["murcko_scaffold"],
                seed=s,
                device=device,
                loss_mode="mse",
                shuffle_x=True,
            )
            records.append(
                {"task": task_name, "split": "murcko_SHUFFLE", "loss": "mse", "seed": s, **m_shuf}
            )

    elif task_name == "chemberta_mlp_strict":
        chem_emb = _extract_chemberta_embeddings(smiles, device=device)
        for split_name, folds in split_map.items():
            for loss_mode in ("mse", "cos_mse"):
                for s in seeds:
                    m = _eval_drug_cv_mlp(
                        chem_emb,
                        data["yc_500"],
                        data["yn_500"],
                        data["hn_500"],
                        folds,
                        seed=s,
                        device=device,
                        loss_mode=loss_mode,
                    )
                    records.append(
                        {"task": task_name, "split": split_name, "loss": loss_mode, "seed": s, **m}
                    )
        for s in seeds:
            m_shuf = _eval_drug_cv_mlp(
                chem_emb,
                data["yc_500"],
                data["yn_500"],
                data["hn_500"],
                split_map["murcko_scaffold"],
                seed=s,
                device=device,
                loss_mode="mse",
                shuffle_x=True,
            )
            records.append(
                {"task": task_name, "split": "murcko_SHUFFLE", "loss": "mse", "seed": s, **m_shuf}
            )

    elif task_name == "chemberta_finetune":
        for split_name in ("murcko_scaffold", "target_family", "plate_batch"):
            folds = split_map[split_name]
            for s in seeds[:3]:
                m = _eval_chemberta_finetune(
                    smiles,
                    data["yc_500"],
                    data["yn_500"],
                    data["hn_500"],
                    folds,
                    seed=s,
                    device=device,
                )
                records.append(
                    {"task": task_name, "split": split_name, "loss": "finetune_mse", "seed": s, **m}
                )

    elif task_name == "dual_encoder_drug_splits":
        chem_emb = _extract_chemberta_embeddings(smiles, device=device)
        p_drug = data["pair_drug_idx"]
        for split_name in ("murcko_scaffold", "target_family", "plate_batch"):
            pair_folds = split_map[split_name][p_drug]
            for s in seeds[:3]:
                m = _eval_dual_encoder_pairs(
                    chem_emb,
                    data["ccle_hvg"],
                    p_drug,
                    data["pair_cell_idx"],
                    data["pair_is_null"],
                    data["y_pair_500"],
                    pair_folds,
                    seed=s,
                    device=device,
                )
                records.append(
                    {"task": task_name, "split": split_name, "loss": "dual_mse", "seed": s, **m}
                )

    elif task_name == "dual_encoder_cell_splits":
        chem_emb = _extract_chemberta_embeddings(smiles, device=device)
        p_drug = data["pair_drug_idx"]
        p_cell = data["pair_cell_idx"]
        cell_split_map = {
            "cell_line": data["fold_cell"][p_cell],
            "organ": data["fold_organ"][p_cell],
            "naive_random_pair": (np.random.default_rng(42).permutation(len(p_drug)) % 5).astype(
                np.int32
            ),
        }
        for split_name, p_folds in cell_split_map.items():
            for s in seeds[:3]:
                m = _eval_dual_encoder_pairs(
                    chem_emb,
                    data["ccle_hvg"],
                    p_drug,
                    p_cell,
                    data["pair_is_null"],
                    data["y_pair_500"],
                    p_folds,
                    seed=s,
                    device=device,
                )
                records.append(
                    {"task": task_name, "split": split_name, "loss": "dual_mse", "seed": s, **m}
                )
        for s in seeds[:3]:
            m_shuf = _eval_dual_encoder_pairs(
                chem_emb,
                data["ccle_hvg"],
                p_drug,
                p_cell,
                data["pair_is_null"],
                data["y_pair_500"],
                cell_split_map["cell_line"],
                seed=s,
                device=device,
                shuffle_pairs=True,
            )
            records.append(
                {
                    "task": task_name,
                    "split": "cell_line_SHUFFLE",
                    "loss": "dual_mse",
                    "seed": s,
                    **m_shuf,
                }
            )

    elif task_name == "multidose_neural_scaling":
        chem_emb = _extract_chemberta_embeddings(smiles, device=device)
        dose_bundles = [
            ("0.05uM", data["yc_005"], data["yn_005"], data["hn_005"]),
            ("0.5uM", data["yc_050"], data["yn_050"], data["hn_050"]),
            ("5.0uM", data["yc_500"], data["yn_500"], data["hn_500"]),
        ]
        for dose_lbl, yc, yn, hn in dose_bundles:
            for split_name in ("murcko_scaffold", "target_family", "plate_batch"):
                for s in seeds[:3]:
                    m = _eval_drug_cv_mlp(
                        chem_emb,
                        yc,
                        yn,
                        hn,
                        split_map[split_name],
                        seed=s,
                        device=device,
                        loss_mode="mse",
                    )
                    records.append(
                        {
                            "task": task_name,
                            "split": f"{dose_lbl}_{split_name}",
                            "loss": "chemberta_mse",
                            "seed": s,
                            **m,
                        }
                    )

    result = {
        "task_name": task_name,
        "gpu": gpu_name,
        "elapsed_sec": round(time.time() - t0, 1),
        "records": records,
    }
    ckpt_path.write_text(json.dumps(result), encoding="utf-8")
    vol.commit()
    return result


@app.local_entrypoint()
def main() -> None:
    import pandas as pd

    bundle_local = Path("data/interim/phase4b_gpu_bundle.npz")
    meta_local = Path("data/interim/phase4b_meta.json")
    if not bundle_local.exists() or not meta_local.exists():
        raise FileNotFoundError("Run `moadecomp phase4-prep-gpu` first.")

    print("Uploading compact Phase 4B bundle to Modal Volume...")
    with vol.batch_upload(force=True) as batch:
        batch.put_file(str(bundle_local), "phase4b_gpu_bundle.npz")
        batch.put_file(str(meta_local), "phase4b_meta.json")

    tasks = [
        "morgan_mlp_strict",
        "chemberta_mlp_strict",
        "chemberta_finetune",
        "dual_encoder_drug_splits",
        "dual_encoder_cell_splits",
        "multidose_neural_scaling",
    ]
    print(f"Launching {len(tasks)} parallel H100 containers via .map()...")
    t_start = time.time()
    all_records: list[dict[str, Any]] = []
    timings: dict[str, Any] = {}

    for res in run_h100_task.map(tasks):
        tname = str(res["task_name"])
        timings[tname] = {
            "gpu": res["gpu"],
            "elapsed_sec": res["elapsed_sec"],
            "n_runs": len(res["records"]),
        }
        all_records.extend(res["records"])
        print(
            f"  [DONE] {tname}: {res['elapsed_sec']}s on {res['gpu']} ({len(res['records'])} runs)"
        )

    out_dir = Path("results/phase4")
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(all_records)
    df.to_csv(out_dir / "phase4b_modal_per_seed.csv", index=False)

    # Aggregate mean +/- std across seeds per (task, split, loss)
    num_cols = [c for c in df.columns if c not in {"task", "split", "loss", "seed"}]
    agg_summary: list[dict[str, Any]] = []
    for gkey, grp in df.groupby(["task", "split", "loss"], sort=True):
        if not isinstance(gkey, tuple) or len(gkey) != 3:
            continue
        t_k, s_k, l_k = gkey
        row: dict[str, Any] = {
            "task": str(t_k),
            "split": str(s_k),
            "loss": str(l_k),
            "n_seeds": int(len(grp)),
        }
        for col in num_cols:
            vals = grp[col].dropna()
            if len(vals) > 0:
                row[f"{col}_mean"] = round(float(vals.mean()), 4)
                row[f"{col}_std"] = round(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, 4)
        agg_summary.append(row)

    summary = {
        "total_wall_clock_sec": round(time.time() - t_start, 1),
        "n_parallel_h100_tasks": len(tasks),
        "timings_by_task": timings,
        "aggregated_results": agg_summary,
    }
    (out_dir / "phase4b_modal_gpu_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        f"Saved results/phase4/phase4b_modal_gpu_summary.json \
        (wall={summary['total_wall_clock_sec']}s)"
    )
