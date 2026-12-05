#!/usr/bin/env bash
set -euo pipefail

echo "=== moadecomp reproducibility pipeline ==="
echo "Commit $(git rev-parse --short HEAD 2>/dev/null || echo 'uncommited')"

moadecomp verify-config
pytest