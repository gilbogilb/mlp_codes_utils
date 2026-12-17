# Roadmap: uncertainty estimates in mlputils

Revised 2026-12-17 (replaces the 2026-11-26 handoff). Theory follows
Vandermause et al., Nat. Commun. 13, 5183 (2022), Methods, Eqs. 12-18.

## Theory in one paragraph

A FLARE sparse GP predicts local energies eps_i; the total energy is
E = sum_i eps_i. Under DTC every weighted sum of local energies Q = sum_i w_i eps_i
is Gaussian, and two such sums have covariance

    C_12 = k_12 - k_1S Kuu^-1 k_S2 + k_1S Sigma k_S2

(prior - Nystrom + Sigma term). Everything we need is a special case:

| quantity                        | how                                            |
|---------------------------------|------------------------------------------------|
| one environment eps_i, DTC (eV) | w = one-hot; both terms                        |
| environment novelty (unitless)  | Eq. 17-18: (k_ii - k_iS Kuu^-1 k_Si) / sigma^2 |
| total energy of a configuration | w = 1; equals `predict_DTC` variance_efs[0]    |
| forces, stress                  | `predict_DTC` variance_efs[1:]                 |
| linear combination a^T E        | a^T C a with C over several structures         |
| surface/cohesive/excess energy  | linear combination with fixed coefficients     |
| EOS fit (a0, B)                 | sample E ~ N(mu, C) over the volume scan, refit |

Correlations are essential: errors of different structures (or atoms) are
strongly and positively correlated. Treating them as independent overestimates
differences (surface energies, EOS curvature) and underestimates sums (total
energies). The old plan's "diagonal-only propagation" is dropped.

## Decisions

- New module `mlputils/uncertainty.py`. Single-point: functions take any ASE
  `Atoms` and return numbers; nothing is relaxed or assumed relaxed.
- Model-agnostic front end, one backend class per model type. A backend
  implements `calculate(atoms)` and `energy_covariance(structures)`; the
  module-level functions only use these two methods. Start with FLARE only.
- FLARE backend built from `SGP_Calculator.from_file(model.json)` (it replays
  the training data and rebuilds Kuu^-1 and Sigma). The `build_map()` files
  are not enough: they hold the mean coefficients, L_inv and sparse
  descriptors (term 1 only, used by LAMMPS `compute flare/std/atom`); Sigma
  is never written.
- Use FLARE's API wherever it exists:
  `predict_DTC` (E/F/S variances), `compute_cluster_uncertainties` + `sort_variances`
  (novelty), `kernel.struc_struc` (prior k_12), `kernel.envs_struc` (k_ES).
  The only numpy piece is the per-atom kernel k_iS = sigma^2 (d_i . d_s)^xi,
  needed for the DTC environment variance, because `ClusterDescriptor` has no
  Python constructor so `envs_envs` cannot be called on a test structure.
- Scope: single kernel, single species (as the rest of mlputils).
- FLARE is imported lazily inside the backend: the module imports in
  environments without FLARE. Works in both the `flare` (py3.8) and
  `flare-mac` (py3.12) conda envs.
- Negative variances (numerical noise) are reported as negative stds, as FLARE does.

## Status

- [x] `mlputils/uncertainty.py`: `FlareUncertainty` backend, `load_model`,
      `compute_unc_env`, `compute_unc_config`, `compute_covariance`,
      `compute_unc_LC`, `compute_unc_surf_energy`.
- [x] `tests/test_uncertainty.py` (skipped without FLARE).
- [ ] `compute_unc_eos`: sample energies from N(mu, C), refit EOS per sample,
      report std of a0, B, E_coh. Check: a rigid shift of E(V) gives zero std.
- [x] Benchmark integration, energies: `get_calc("flare")` loads the model
      JSON; `get_unc_model` (on by default for flare, `compute_uncertainty:
      False` to disable) feeds `e0_std` (`eos_fcc_fit`), `gamma_std`
      (`low_index_surfen`), `energy_std`/`excess_energy_std` (`predict_configs`).
- [ ] Isomers (`energy_levels_crossings`): covariance of the excess energies,
      pairwise gap stds, count inversions that are significant (|gap| > 2 sigma)
      vs within uncertainty.
- [ ] Remaining benchmark pieces: `clusters_excess_energy`, `compute_test_errors`.
- [ ] Optional ASE `Calculator` wrapper around `FlareUncertainty.calculate`
      (so stds land in `atoms.calc.results` during MD).
- [ ] Other backends (e.g. committee of MACE models: covariance = sample
      covariance of member energies).

## Open / to watch

- `kernel.struc_struc` builds the full (1+3N+6)^2 block incl. forces; for
  large structures this may be slow. Fallback: prior k_12 from descriptors
  in numpy (sum of sigma^2 (D1 D2^T)^xi).
- `from_file` replays all training data: load once, reuse the backend.
- DTC-driven active learning in `offline_training.py` stays deferred
  (thresholds are in eV, not the unitless novelty).
- Multi-kernel models would need the cross-kernel blocks of Sigma.
