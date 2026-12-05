# moadecomp

Target-null causal auditing and on-target vs. cytotoxicity/off-target mechanism deconvolution across giga-scale single-cell drug perturbation atlases (Tahoe-100M, DepMap/PRISM, Replogle Perturb-seq, and Open Targets).

## Quickstart

```zsh
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e ".[dev]"
moadecomp info
moadecomp verify-config
pytest
```