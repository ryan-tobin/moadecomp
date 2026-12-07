"""Fold-isolated MoA subspace decomposers (zero test-fold leakage)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class DecompositionResult:
    """Orthogonal decomposition of perturbation profiles into nuisance and on-target components."""

    x_null: np.ndarray
    x_viab: np.ndarray
    x_residual: np.ndarray
    null_energy_frac: np.ndarray
    viab_energy_frac: np.ndarray
    residual_energy_frac: np.ndarray
    pred_prism_lfc: np.ndarray


def _clean_2d(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {arr.shape}")
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


class TargetNullSubspaceDecomposer:
    """Fit target-null nuisance basis (and optional null-only plate offsets) strictly on train."""

    def __init__(
        self,
        n_components: int = 5,
        center_svd: bool = False,
        use_null_plate_offsets: bool = False,
        min_null_per_plate: int = 3,
    ) -> None:
        self.n_components = n_components
        self.center_svd = center_svd
        self.use_null_plate_offsets = use_null_plate_offsets
        self.min_null_per_plate = min_null_per_plate

        self.basis_: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.svd_mean_: np.ndarray = np.empty((0,), dtype=np.float64)
        self.plate_offsets_: dict[str, np.ndarray] = {}
        self.global_null_offset_: np.ndarray = np.empty((0,), dtype=np.float64)
        self.explained_variance_ratio_: np.ndarray = np.empty((0,), dtype=np.float64)
        self._is_fitted = False

    def fit(
        self,
        x_null_train: np.ndarray,
        plates_train: list[str] | None = None,
    ) -> TargetNullSubspaceDecomposer:
        """Fit orthonormal target-null singular vectors strictly on training target-null rows."""
        x = _clean_2d(x_null_train)
        n_samples, n_genes = x.shape
        if n_samples < 2:
            raise ValueError(f"Need at least 2 training target-null profiles, got {n_samples}")

        self.global_null_offset_ = x.mean(axis=0)
        self.plate_offsets_ = {}

        if self.use_null_plate_offsets and plates_train is not None:
            if len(plates_train) != n_samples:
                raise ValueError("plates_train length must match x_null_train rows")
            x_work = x.copy()
            unique_plates = sorted(set(plates_train))
            for plate in unique_plates:
                idxs = [i for i, p in enumerate(plates_train) if p == plate]
                if len(idxs) >= self.min_null_per_plate:
                    offset = x[idxs].mean(axis=0)
                    self.plate_offsets_[plate] = offset
                    x_work[idxs] = x[idxs] - offset
                else:
                    x_work[idxs] = x[idxs] - self.global_null_offset_
        else:
            x_work = x

        if self.center_svd:
            self.svd_mean_ = x_work.mean(axis=0)
            x_svd = x_work - self.svd_mean_[None, :]
        else:
            self.svd_mean_ = np.zeros(n_genes, dtype=np.float64)
            x_svd = x_work

        _, s, vt = np.linalg.svd(x_svd, full_matrices=False)
        var = s**2
        total_var = float(var.sum())
        k_eff = min(max(self.n_components, 0), int(vt.shape[0]))
        self.basis_ = np.asarray(vt[:k_eff], dtype=np.float64)
        self.explained_variance_ratio_ = (
            np.asarray(var[:k_eff] / total_var, dtype=np.float64)
            if total_var > 1e-12 and k_eff > 0
            else np.zeros(k_eff, dtype=np.float64)
        )
        self._is_fitted = True
        return self

    def _apply_plate_offset(self, x: np.ndarray, plates: list[str] | None) -> np.ndarray:
        if not self.use_null_plate_offsets:
            return x
        if plates is None:
            return x - self.global_null_offset_[None, :]
        out = np.empty_like(x)
        for i, plate in enumerate(plates):
            offset = self.plate_offsets_.get(plate, self.global_null_offset_)
            out[i] = x[i] - offset
        return out

    def decompose(
        self,
        x: np.ndarray,
        plates: list[str] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (x_null_component, x_residual, null_energy_fraction)."""
        if not self._is_fitted:
            raise RuntimeError("TargetNullSubspaceDecomposer must be fit before decompose()")
        x_clean = _clean_2d(x)
        x_adj = self._apply_plate_offset(x_clean, plates)

        if self.basis_.shape[0] == 0:
            x_null = np.zeros_like(x_adj)
            x_res = x_adj.copy()
        else:
            coeffs = x_adj @ self.basis_.T
            x_null = coeffs @ self.basis_
            x_res = x_adj - x_null

        total_e = np.sum(x_adj * x_adj, axis=1)
        null_e = np.sum(x_null * x_null, axis=1)
        frac = np.where(total_e > 1e-12, null_e / np.maximum(total_e, 1e-12), 0.0)
        return x_null, x_res, np.clip(frac, 0.0, 1.0)

    def transform(self, x: np.ndarray, plates: list[str] | None = None) -> np.ndarray:
        """Return target-null-residualized (on-target) expression matrix."""
        _, x_res, _ = self.decompose(x, plates=plates)
        return x_res


class PrismViabilityDecomposer:
    """Fit a cell-intrinsic cytotoxicity axis anchored to PRISM 24Q2 viability strictly on train."""

    def __init__(
        self,
        ridge_alpha: float | None = None,
        alphas: tuple[float, ...] = (1e4, 5e4, 1e5, 5e5, 1e6),
        clip_lfc: float = 5.0,
        seed: int = 42,
    ) -> None:
        self.ridge_alpha = ridge_alpha
        self.alphas = alphas
        self.clip_lfc = clip_lfc
        self.seed = seed
        self.unit_axis_: np.ndarray = np.empty((0,), dtype=np.float64)
        self.scaler_: StandardScaler | None = None
        self.model_: Ridge | None = None
        self.selected_alpha_: float = float("nan")
        self.used_drug_grouped_inner_cv_: bool = False
        self._is_fitted = False

    def _prep(self, x: np.ndarray) -> np.ndarray:
        arr = _clean_2d(x)
        if self.clip_lfc > 0.0:
            arr = np.clip(arr, -self.clip_lfc, self.clip_lfc)
        return arr

    def fit(
        self,
        x_train: np.ndarray,
        y_prism_lfc_train: np.ndarray,
        drug_groups: list[str] | np.ndarray | None = None,
    ) -> PrismViabilityDecomposer:
        """Fit scaled fast-lsqr Ridge with drug-grouped inner 80/20 alpha selection."""
        x = self._prep(x_train)
        y = np.asarray(y_prism_lfc_train, dtype=np.float64).ravel()
        valid = np.isfinite(y)
        n_valid = int(valid.sum())
        if n_valid < 10:
            raise ValueError(f"Need at least 10 finite PRISM labels to fit, got {n_valid}")

        x_v = x[valid]
        y_v = y[valid]
        self.used_drug_grouped_inner_cv_ = False

        if self.ridge_alpha is not None:
            best_alpha = float(self.ridge_alpha)
        else:
            # Prefer drug-grouped 80/20 inner split strictly inside training fold
            use_grouped = False
            tr_idx = np.empty((0,), dtype=np.int64)
            val_idx = np.empty((0,), dtype=np.int64)
            if drug_groups is not None:
                g_arr = np.asarray(drug_groups)
                if len(g_arr) == len(y):
                    g_v = g_arr[valid]
                    if len(set(g_v.tolist())) >= 5:
                        gss = GroupShuffleSplit(
                            n_splits=1, test_size=0.2, random_state=self.seed
                        )
                        tr_idx, val_idx = next(gss.split(x_v, y_v, groups=g_v))
                        use_grouped = True
                        self.used_drug_grouped_inner_cv_ = True
            if not use_grouped:
                rng = np.random.default_rng(self.seed)
                perm = rng.permutation(n_valid)
                n_val = max(int(0.2 * n_valid), 2)
                val_idx = perm[:n_val]
                tr_idx = perm[n_val:]

            inner_scaler = StandardScaler(with_mean=True, with_std=True)
            x_in_tr = np.asarray(inner_scaler.fit_transform(x_v[tr_idx]), dtype=np.float32)
            x_in_val = np.asarray(inner_scaler.transform(x_v[val_idx]), dtype=np.float32)
            y_in_tr = y_v[tr_idx]
            y_in_val = y_v[val_idx]

            best_alpha = float(self.alphas[0])
            best_mse = float("inf")
            for alpha in self.alphas:
                cand = Ridge(alpha=float(alpha), solver="lsqr", tol=1e-3, fit_intercept=True)
                cand.fit(x_in_tr, y_in_tr)
                pred_val = np.asarray(cand.predict(x_in_val), dtype=np.float64)
                mse = float(np.mean((y_in_val - pred_val) ** 2))
                if mse < best_mse:
                    best_mse = mse
                    best_alpha = float(alpha)

        scaler = StandardScaler(with_mean=True, with_std=True)
        x_s = np.asarray(scaler.fit_transform(x_v), dtype=np.float32)
        model = Ridge(alpha=best_alpha, solver="lsqr", tol=1e-3, fit_intercept=True)
        model.fit(x_s, y_v)
        self.selected_alpha_ = best_alpha

        raw_scale = (
            np.asarray(scaler.scale_, dtype=np.float64)
            if scaler.scale_ is not None
            else np.ones(x_v.shape[1], dtype=np.float64)
        )
        scale = np.where(raw_scale > 1e-12, raw_scale, 1.0)
        coef_raw = np.asarray(model.coef_, dtype=np.float64).ravel() / scale
        norm = float(np.linalg.norm(coef_raw))
        self.unit_axis_ = coef_raw / norm if norm > 1e-12 else np.zeros_like(coef_raw)
        self.scaler_ = scaler
        self.model_ = model
        self._is_fitted = True
        return self

    def predict_viability(self, x: np.ndarray) -> np.ndarray:
        """Predict cell-intrinsic PRISM viability LFC from transcriptional delta."""
        if not self._is_fitted or self.model_ is None or self.scaler_ is None:
            raise RuntimeError("PrismViabilityDecomposer must be fit before predict_viability()")
        x_s = np.asarray(self.scaler_.transform(self._prep(x)), dtype=np.float32)
        return np.asarray(self.model_.predict(x_s), dtype=np.float64)

    def decompose(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (x_viab_component, x_viab_orthogonal, viab_energy_frac, pred_prism_lfc)."""
        if not self._is_fitted:
            raise RuntimeError("PrismViabilityDecomposer must be fit before decompose()")
        x_clean = _clean_2d(x)
        proj_scalar = x_clean @ self.unit_axis_
        x_viab = np.outer(proj_scalar, self.unit_axis_)
        x_orth = x_clean - x_viab

        total_e = np.sum(x_clean * x_clean, axis=1)
        viab_e = np.sum(x_viab * x_viab, axis=1)
        frac = np.where(total_e > 1e-12, viab_e / np.maximum(total_e, 1e-12), 0.0)
        pred_y = self.predict_viability(x_clean)
        return x_viab, x_orth, np.clip(frac, 0.0, 1.0), pred_y


class JointMoADecomposer:
    """Sequentially project out target-null subspace and PRISM-anchored cytotoxicity axis."""

    def __init__(
        self,
        null_k: int = 5,
        ridge_alpha: float | None = None,
        center_svd: bool = False,
        use_null_plate_offsets: bool = False,
    ) -> None:
        self.null_decomposer = TargetNullSubspaceDecomposer(
            n_components=null_k,
            center_svd=center_svd,
            use_null_plate_offsets=use_null_plate_offsets,
        )
        self.viab_decomposer = PrismViabilityDecomposer(ridge_alpha=ridge_alpha)

    def fit(
        self,
        x_null_train: np.ndarray,
        x_prism_train: np.ndarray,
        y_prism_train: np.ndarray,
        plates_null_train: list[str] | None = None,
        plates_prism_train: list[str] | None = None,
        prism_drug_groups: list[str] | np.ndarray | None = None,
    ) -> JointMoADecomposer:
        """Fit target-null basis first, then fit PRISM cytotoxicity axis on residualized train."""
        self.null_decomposer.fit(x_null_train, plates_train=plates_null_train)
        x_prism_res = self.null_decomposer.transform(x_prism_train, plates=plates_prism_train)
        self.viab_decomposer.fit(x_prism_res, y_prism_train, drug_groups=prism_drug_groups)
        return self

    def decompose(
        self,
        x: np.ndarray,
        plates: list[str] | None = None,
    ) -> DecompositionResult:
        """Decompose perturbation profiles into orthogonal null, viability, and on-target parts."""
        x_clean = _clean_2d(x)
        x_adj = self.null_decomposer._apply_plate_offset(x_clean, plates)
        total_e = np.sum(x_adj * x_adj, axis=1)

        x_null, x_after_null, _ = self.null_decomposer.decompose(x_clean, plates=plates)
        x_viab, x_res, _, pred_y = self.viab_decomposer.decompose(x_after_null)

        denom = np.maximum(total_e, 1e-12)
        null_frac = np.where(total_e > 1e-12, np.sum(x_null * x_null, axis=1) / denom, 0.0)
        viab_frac = np.where(total_e > 1e-12, np.sum(x_viab * x_viab, axis=1) / denom, 0.0)
        res_frac = np.where(total_e > 1e-12, np.sum(x_res * x_res, axis=1) / denom, 0.0)

        return DecompositionResult(
            x_null=x_null,
            x_viab=x_viab,
            x_residual=x_res,
            null_energy_frac=np.clip(null_frac, 0.0, 1.0),
            viab_energy_frac=np.clip(viab_frac, 0.0, 1.0),
            residual_energy_frac=np.clip(res_frac, 0.0, 1.0),
            pred_prism_lfc=pred_y,
        )
