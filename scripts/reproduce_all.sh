#!/usr/bin/env bash
set -euo pipefail

echo "=== moadecomp end-to-end reproducibility pipeline ==="
echo "Commit: $(git rev-parse --short HEAD 2>/dev/null || echo 'uncommitted')"

# 1. Config & unit tests
moadecomp verify-config
.venv/bin/pytest -v

# 2. Discovery & artifact audits (assumes data/raw/ already fetched or run fetch-* commands)
moadecomp audit-coverage
moadecomp inspect-pie
moadecomp audit-target-null
moadecomp audit-artifacts
moadecomp audit-plate-control
moadecomp eval-replogle-pilot --dose-um 5.0

# 3. Canonical curation & strict anti-leakage splits
moadecomp curate
moadecomp build-splits

# 4. Core benchmarks & component ablations
moadecomp eval-prism --dose-um 5.0
moadecomp eval-replogle-k562 --dose-um 5.0
moadecomp eval-shortcuts --dose-um 5.0

# 5. Rigor audit & GPU sweep bundle (optional: modal run scripts/modal_neural_sweep.py)
moadecomp eval-rigor
moadecomp prep-gpu-bundle

# 6. Frozen external validation (Replogle RPE1) & clinical safety catalog (Table S2)
moadecomp eval-replogle-rpe1 --dose-um 5.0
moadecomp eval-clinical

# 7. Publication figures (PNG + PDF) and main summary tables
moadecomp make-figures

echo "=== All moadecomp outputs synchronized ==="