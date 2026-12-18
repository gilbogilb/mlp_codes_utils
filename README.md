# mlputils

Tools for the full lifecycle of machine learning interatomic potentials: generating DFT reference data, creating train/test datasets, training potentials via offline active learning, and benchmarking predictions against DFT. Targets FCC metals (Cu, Au, Al) and their nanoparticles. 

## Installation

```bash
pip install -e .
```

Optional dependencies are split by functionality:

| Extra | Package | Needed for |
|-------|---------|------------|
| `mace` | `mace` | MACE models |
| `phonopy` | `phonopy` | Phonon calculations |
| `snow` | `snow` | GCN/CNAP sorting, KL divergence |
| `all` | all above | Everything |

```bash
pip install -e ".[mace]"      # MACE only
pip install -e ".[all]"       # everything
```

Additional optional packages (not pip-installable via extras):
- FLARE (`mir-flare`) — FLARE training; install it from the FLARE fork with its
  `scripts/macos/install_flare.sh`, not from PyPI
- `tqdm` — progress bars (graceful fallback if missing)
- `lammps` Python bindings — LAMMPS-based FLARE calculator

## Module map

```
reference_dft_maker.py  →  generates QE inputs + parses DFT outputs
        ↓ (reference data)
    makesets.py         →  splits configs into train/test sets
        ↓ (datasets)
offline_training.py     →  trains FLARE Sparse GP potentials
        ↓ (trained model)
    benchmark.py        →  validates MLP against DFT properties
```

All modules are runnable from the command line:

```bash
mlpu_reference <dft_parameters.yaml> --input_ref|--input_conv|--parse
python -m mlputils.makesets <config.yaml>
python -m mlputils.offline_training <config.yaml>
python -m mlputils.benchmark <config.yaml>
```

## Quick start

### 1. Generate DFT reference data

Copy and edit `workflows_examples/dft_parameters.yaml` (every key is commented), then:

```bash
mlpu_reference dft_parameters.yaml --input_conv   # convergence scans
mlpu_reference dft_parameters.yaml --input_ref    # reference calculations
# run pw.x on the generated .pwi files (outputs: same name, .pwo), then:
mlpu_reference dft_parameters.yaml --parse        # -> <output_folder>/parsed.yaml
```

Inputs are written to `<output_folder>/reference/<calculation>/` and
`<output_folder>/convergence/<scan>/`, with a `manifest.yaml` of the resolved parameters.
Calculations that need a lattice constant (`a0_tentative`, `a0_relax`, `a0_eos`) are
skipped with a warning while it is unset: fill it in from the bulk results and rerun.
Use `kpts_per_conv: gamma` for Gamma-only calculations, or a positive integer for the
conventional-cell Monkhorst-Pack mesh (rescaled for slabs and phonon supercells).
Use `koffset: null` or `0` for an unshifted mesh, `1` for shifts in all directions,
or a three-element list such as `[1, 0, 1]`. Gamma inputs ignore mesh offsets.

## Offline optimization rollback

```yaml
when_rollback: accept
```

`accept` is the default. If optimized hyperparameter magnitudes are nonfinite or
fall outside the existing strict `minhyps < abs(hyps) < maxhyps` limits, the learner
restores the parameters in use immediately before that optimization. Newly added
training structures and sparse environments stay in the GP. Matrices are rebuilt
using the restored parameters, and logs record the rollback and actual parameters
in use.

`discard` also restores the previous hyperparameters, but additionally rolls back
the environments/structure added in that same optimization iteration (the GP is
rebuilt from the previously accepted additions). The rejected frame is not logged
as an accepted training step.

## Citation
As of now, a doi is available to reference to this (wip) package: [![DOI](https://zenodo.org/badge/1140536520.svg)](https://doi.org/10.5281/zenodo.23668058)
