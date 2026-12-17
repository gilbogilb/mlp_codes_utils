# Roadmap: DTC GPR uncertainty in mlputils

Restart notes for this session. Written 2026-11-26. No code was changed yet;
this is a design handoff.

## Goal

Add property-aware uncertainty reporting to `mlputils`, using FLARE's sparse GP
DTC (Deterministic Training Conditional) predictive variance, plus a thin FLARE
ASE calculator adapter. User-confirmed scope: **uncertainty module + calculator
+ benchmark integration** (not the training loop in the first pass).

## Decisions from discussion

- Uncertainty must depend on the question asked:
  - **Energy-derived scalars** (surface energy, cohesive energy, bulk modulus,
    excess energy, isomer gaps): give the *total* uncertainty of the derived
    quantity, propagated from per-config DTC energy variances.
  - **Forces / stresses**: use full DTC posterior variances directly.
  - **Environments / atoms**: use the simplified normalized local predictive
    variance equivalent to LAMMPS `compute flare/std/atom` (`c_unc`).
- Implement a `FLARECalculator` ASE calculator, but as a thin subclass of
  FLARE's existing `SGP_Calculator`, not a reimplementation of GP math.
- Default `variance_type = "DTC"` for the new API; keep `"local"` available.

## Key findings

### mlputils (`/Users/ginardi/Desktop/science/code/mlp_codes_utils`)

- `mlputils/offline_training.py:603-628` already uses FLARE calculator
  `properties="stds"` for active learning, with config keys `call_threshold`
  and `add_threshold`. Default config `variance_type: local`.
- `mlputils/benchmark.py:906-938` `get_calc()`:
  - `"flare_lammps"` -> `LAMMPSlib` with `pair_style flare`
  - `"flare"` -> `NotImplementedError`
  - no uncertainty handling anywhere in `benchmark.py`
- Natural insertion points: `compute_test_errors` (291-532),
  `predict_configs` (659-709), `eos_fcc_fit` (40), `low_index_surfen` (109),
  `clusters_excess_energy` (534), `energy_levels_crossings` (742),
  `dimer_curve`/`adsorbate_curve` (206/235), `main` (943).
- FLARE is intentionally not a pip extra: it is installed separately from the FLARE fork.
- `tests/test_compute_test_errors.py` uses a mock calculator with only
  energy/forces/stress: new benchmark code must degrade gracefully.

### FLARE (`/Users/ginardi/software/flare`)

- `SparseGP::predict_DTC` (`src/flare_pp/bffs/sparse_gp.cpp:672-701`):
  `Var = K_self - K_*u Kuu^-1 K_u* + K_*u Sigma K_u*`, with
  `Sigma = (Kuu + Kuf Lambda Kuf^T)^-1`; no observation noise added.
  Writes `Structure::variance_efs` of length `1 + 3N + 6` (E, forces, stress).
- `SparseGP::compute_cluster_uncertainties` (`sparse_gp.cpp:93-133`):
  `K_self - diag((L_inv_block K_env,u^T)^T (...))`; cluster order, not atom
  order; FLARE TODO notes empty environments are not zeroed and Sigma is
  omitted. Reorder with `sort_variances` (`flare/bffs/sgp/calculator.py:188-206`).
- `SGP_Calculator` (`flare/bffs/sgp/calculator.py:16`) is already an ASE
  Calculator: `implemented_properties = ["energy","forces","stress","stds"]`.
  `calculate()` builds the Structure, dispatches prediction on
  `gp_model.variance_type` ("DTC"/"SOR"/"local"), converts stress to ASE, and
  writes `results["stds"]` as `(N,3)` with **sign-preserving** sqrt of variance.
  `get_uncertainties(atoms)` = `get_property("stds", atoms)`.
- `SGP_Calculator.from_file()` returns `(calc, kernels)`. The `kernels` list
  must be kept alive (pybind polymorphism; FLARE tests note this).
- `SGP_Wrapper.from_dict()` replays training structures and calls
  `update_matrices_QR()`; model JSON does not store raw Kuu/Sigma matrices.
- DTC gives only diagonal variances; no built-in cross-structure covariance.

### LAMMPS reference (do not conflate with full DTC)

`compute flare/std/atom` (`/Users/ginardi/software/lammps_flare_3.10/src/compute_flare_std_atom.cpp:174-224`)
computes per-atom `var = K_self - sigma^2 * ||L_inv k_*u||^2` using
`L_inv_lmp.flare` + `sparse_desc_lmp.flare`. This is the local/prior variance
(the "environment" quantity), **not** full DTC posterior variance. User's prior
runs: `/Users/ginardi/Desktop/science/code/sintering/with_gpr_uncertainty/`.

### Environment caveat

- Default `python` here is 3.12 (`snow-dev` env) and cannot import
  `flare.bffs.sgp._C_flare` (only a cpython-38 build exists).
- `/Users/ginardi/miniconda3/envs/flare/bin/python` (3.8) can import it:
  `from flare.bffs.sgp.sparse_gp import SparseGP` works.
- New module must import FLARE lazily / guard imports; tests should skip when
  `_C_flare` is unavailable.

## Implementation plan

### 1. `mlputils/flare_calculator.py` (new)

Subclass `SGP_Calculator`; reuse its energy/forces/stress/stds and add extras.

Core sketch:

```python
class FLARECalculator(SGP_Calculator):
    implemented_properties = SGP_Calculator.implemented_properties + [
        "energy_std", "stress_stds", "local_stds"]

    def __init__(self, sgp_model, use_mapping=False, variance_type="DTC"):
        super().__init__(sgp_model, use_mapping=use_mapping)
        self.gp_model.variance_type = variance_type
        self._kernels = None
        self._structure_descriptor = None

    @classmethod
    def from_file(cls, path, variance_type="DTC"):
        base, kernels = SGP_Calculator.from_file(str(path))
        calc = cls(base.gp_model, base.use_mapping, variance_type)
        calc._kernels = kernels          # keep pybind kernels alive
        return calc

    def predict_on_structure(self, sd):
        self._structure_descriptor = sd  # cache; avoid rebuilding descriptors
        super().predict_on_structure(sd)

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms=atoms, properties=properties,
                          system_changes=system_changes)
        var = np.asarray(self._structure_descriptor.variance_efs)
        self.results["energy_std"] = _signed_std(var[0])
        self.results["stress_stds"] = _signed_std(var[-6:])
        cvars = self.gp_model.sparse_gp.compute_cluster_uncertainties(
            self._structure_descriptor)
        per_atom = sum(cvars) if len(cvars) > 1 else cvars[0]
        self.results["local_stds"] = _signed_std(
            sort_variances(self._structure_descriptor, per_atom))
        self.atoms.arrays["unc_force"] = self.results["stds"]
        self.atoms.arrays["c_unc"] = self.results["local_stds"]
        self.atoms.info["unc_energy"] = float(self.results["energy_std"])
        self.atoms.info["unc_stress"] = self.results["stress_stds"]

    def get_uncertainties(self, atoms, kind="force"):
        key = {"force": "stds", "energy": "energy_std",
               "stress": "stress_stds", "environment": "local_stds"}[kind]
        return self.get_property(key, atoms)
```

`_signed_std(v) = where(v >= 0, sqrt(v), -sqrt(abs(v)))` preserves FLARE's
negative-variance convention. Zero out empty environments explicitly.

### 2. `mlputils/uncertainty.py` (new)

- `load_sgp(model_file)` / `dtc_uncertainty(atoms, calc)` returning an
  `UncertaintyResult` with `energy`, `forces`, `stress`, `environment`.
- `propagate_uncertainty(fn, inputs, energy_vars)`: numerical Jacobian,
  `Var(fn) = J^T diag(V_i) J`. Used for surface energy, EOS fit outputs,
  excess energies, crossing gaps. Diagonal-only (independence) assumption;
  leave a hook for correlated DTC covariance if added to FLARE later.

### 3. `mlputils/benchmark.py`

- `get_calc()`: `"flare"` / `"flare_sgp"` -> `FLARECalculator.from_file(
  model_file, variance_type=config.get("variance_type", "DTC"))`.
  Keep `"flare_lammps"` unchanged.
- Add opt-in uncertainty columns to `compute_test_errors`, `predict_configs`,
  and the physics-curve functions; propagate derived scalars in
  `eos_fcc_fit`, `low_index_surfen`, `clusters_excess_energy`,
  `energy_levels_crossings`. Write stds into `{calculator}_benchmark.yaml`.
- New config keys: `compute_uncertainty`, `variance_type`,
  `uncertainty_threshold`. Defaults off; tolerate mocks lacking `stds`.

### 4. Tests and docs

- Compare `FLARECalculator` vs `SGP_Calculator`: energy/forces/stress/stds
  identical; shapes of new fields; sign convention.
- Check `local_stds` against LAMMPS `c_unc` (mirrors FLARE
  `tests/test_lammps.py:140-249`).
- Check kernel objects survive a deepcopy/MD loop.
- Skip tests when `_C_flare` unavailable; run under the 3.8 `flare` env.
- README section + commented keys in
  `workflows_examples/benchmark_setup.yaml`.

## Deferred / open

- Correlated energy errors (slab vs bulk sharing sparse environments) need a
  FLARE C++/pybind binding exposing DTC cross-covariance between structures.
- DTC-driven active learning in `offline_training.py` (config key
  `active_learning_variance_type`) is deferred; thresholds would need retuning
  because DTC stds are in model units rather than the unitless local values.
- A LAMMPS uncertainty wrapper calculator (issuing `compute flare/std/atom`)
  is optional; only needed for ASE-driven MD with LAMMPS potentials.
