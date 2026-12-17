"""Uncertainty estimates for machine learning potentials.

Single-point estimates: every function takes ASE ``Atoms`` as they are (no
relaxation, no assumption that the structure is relaxed or special) and
returns standard deviations in eV-based units (eV, eV/A, eV/A^3, eV/A^2).

The module is model-agnostic. Each model type has a *backend* class that
implements two methods,

    calculate(atoms)               -> dict of stds (see FlareUncertainty)
    energy_covariance(structures)  -> (M, M) covariance of the M total energies

and the functions below only use these two. Today only FLARE sparse GPs are
supported (``FlareUncertainty``); a new model needs a new backend class and an
entry in ``BACKENDS``.

Why a covariance: errors of different structures are strongly correlated
(a slab and a bulk cell share the same bulk-like environments). For any linear
combination Q = sum_k a_k E_k the variance is a^T C a, which is what
``compute_unc_LC`` and ``compute_unc_surf_energy`` use. Treating the errors as
independent overestimates differences and underestimates sums.

Typical use::

    from mlputils import uncertainty as unc
    model = unc.load_model("model.json")            # load once, it is slow
    unc.compute_unc_config(model, atoms)            # energy/forces/stress stds
    unc.compute_unc_env(model, atoms)               # per-atom DTC std (eV)
    unc.compute_unc_env(model, atoms, "novelty")    # per-atom novelty in [0, 1] - novelty is the normalized simplified predictive uncertainty
    unc.compute_unc_surf_energy(model, slab, bulk)  # std of gamma (eV/A^2)
"""
import numpy as np


def _std(var):
    """sqrt that keeps the sign: negative variances (numerical noise) give
    negative stds, the same convention as FLARE."""
    var = np.asarray(var, dtype=float)
    return np.sign(var) * np.sqrt(np.abs(var))


class FlareUncertainty:
    """Uncertainties of a FLARE sparse GP (single kernel, single species).

    Theory (Vandermause et al., Nat. Commun. 13, 5183 (2022), Eqs. 12-18).
    The GP predicts a local energy eps_i per atom and E = sum_i eps_i. Under the
    DTC approximation the variance of eps_i is the sum of two terms:

        Var(eps_i) = [k_ii - k_iS Kuu^-1 k_Si]  +  k_iS Sigma k_Si
                      (1) novelty                  (2) data term

    (1) is how badly the sparse set S represents environment i. It does not
        depend on the training labels or noise hyperparameters. Divided by the
        signal variance sigma^2 it lies in [0, 1]: this is FLARE's "local"
        uncertainty, LAMMPS ``compute flare/std/atom``, and what the active
        learning thresholds in ``offline_training`` use.
    (2) is how loosely the training labels fix the local energies of S. It
        shrinks with more data.

    The total-energy, force and stress variances are the same construction
    applied to E, F and S (FLARE's ``predict_DTC``). Note that eps_i is not a
    DFT observable (the split of E into atomic terms is not unique), so the
    per-environment std is a model quantity that cannot be checked against DFT;
    energies, forces and stresses can.

    Interpretation of ``calculate(atoms)`` results (uncertainties only; get the
    predictions themselves from the model's ASE calculator, e.g. ``self.calc``):

    ``energy_std``   std of the total energy (eV).
    ``forces_std``   (N, 3) std of each force component (eV/A). A force depends
                     on all neighbouring environments, so this is not a
                     per-environment quantity.
    ``stress_std``   (6,) std of the stress, ASE Voigt order (eV/A^3).
    ``env_std``      (N,) full DTC std of each local energy, terms (1)+(2) (eV).
                     Use it as an error bar on site energies.
    ``env_novelty``  (N,) sqrt(term (1)) / sigma, unitless in [0, 1]. Use it to
                     spot environments unlike the training set (extrapolation).

    Uncertainties are the model's own (epistemic) ones under its
    hyperparameters: no observation noise, no DFT error, no hyperparameter
    uncertainty.

    Usage::

        model = FlareUncertainty.from_file("model.json")  # or FlareUncertainty(calc)
        res = model.calculate(atoms)
        res["energy_std"], res["env_novelty"]
        C = model.energy_covariance([slab, bulk])          # (2, 2), eV^2

    Implementation: everything goes through FLARE's API (``predict_DTC``,
    ``compute_cluster_uncertainties``, ``kernel.envs_struc``,
    ``kernel.struc_struc``) except the per-atom kernel k_iS used in term (2),
    computed here as sigma^2 (d_i . d_s)^xi from FLARE's descriptors because
    FLARE does not expose it per atom.
    """

    def __init__(self, calc, kernels=None):
        """``calc``: a FLARE ``SGP_Calculator``. ``kernels``: the kernel list
        returned by ``SGP_Calculator.from_file``; keep it, the C++ objects must
        stay alive as long as the model is used."""
        self.calc = calc
        self.gp = calc.gp_model.sparse_gp
        self.kernels = kernels if kernels is not None else self.gp.kernels
        if len(self.kernels) != 1:
            raise NotImplementedError("only single-kernel FLARE models are supported")
        self.kernel = self.kernels[0]

    @classmethod
    def from_file(cls, model_file):
        """Load a FLARE model JSON (as written by ``SGP_Calculator.write_model``).
        This replays the training data to rebuild the GP matrices: it can take
        a while for large models, so load once and reuse the object."""
        from flare.bffs.sgp.calculator import SGP_Calculator
        calc, kernels = SGP_Calculator.from_file(str(model_file))
        return cls(calc, kernels)

    def _structure(self, atoms):
        """FLARE Structure (descriptors) of ``atoms``, as in ``SGP_Calculator``."""
        from flare.bffs.sgp._C_flare import Structure
        gpm = self.calc.gp_model
        species = [gpm.species_map[z] for z in atoms.numbers]
        return Structure(atoms.cell, species, atoms.positions, gpm.cutoff,
                         gpm.descriptor_calculators)

    def _k_env(self, struc):
        """k_iS: (N_atoms, N_sparse) kernel between each atom (atom order) and
        each sparse environment (FLARE's sparse order). Empty environments
        (no neighbours) get zero rows, as in FLARE."""
        sigma, xi = self.kernel.kernel_hyperparameters[0], self.kernel.power
        dv, sp = struc.descriptors[0], self.gp.sparse_descriptors[0]
        k = np.zeros((struc.noa, sum(len(np.asarray(d)) for d in sp.descriptors)))
        col = 0
        for s in range(len(sp.descriptors)):
            Ds = _unit(sp.descriptors[s], sp.descriptor_norms[s])
            D = _unit(dv.descriptors[s], dv.descriptor_norms[s])
            if len(D) and len(Ds):
                k[np.asarray(dv.atom_indices[s]), col:col + len(Ds)] = sigma**2 * (D @ Ds.T) ** xi
            col += len(Ds)
        return k

    def calculate(self, atoms):
        """Single-point stds of ``atoms``; see the class docstring."""
        from flare.bffs.sgp.calculator import sort_variances
        struc = self._structure(atoms)
        self.gp.predict_DTC(struc)
        var = np.asarray(struc.variance_efs)
        ase = [0, 3, 5, 4, 2, 1]  # FLARE (xx, xy, xz, yy, yz, zz) -> ASE Voigt

        novelty = sort_variances(struc, np.asarray(self.gp.compute_cluster_uncertainties(struc)[0]))
        k = self._k_env(struc)
        env_var = novelty + np.einsum("iu,uv,iv->i", k, np.asarray(self.gp.Sigma), k)
        return dict(
            energy_std=float(_std(var[0])), forces_std=_std(var[1:-6]).reshape(-1, 3),
            stress_std=_std(var[-6:][ase]),
            env_std=_std(env_var),
            env_novelty=_std(novelty) / abs(self.kernel.kernel_hyperparameters[0]),
        )

    def energy_covariance(self, structures):
        """(M, M) DTC covariance of the total energies of ``structures`` (eV^2):
        C_ab = k_ab - k_aS Kuu^-1 k_Sb + k_aS Sigma k_Sb. The diagonal equals
        ``calculate(atoms)["energy_std"]**2``. Isolated-atom energies are
        constants and add no variance."""
        strucs = [self._structure(a).descriptors[0] for a in structures]
        hyps, sp = self.kernel.kernel_hyperparameters, self.gp.sparse_descriptors[0]
        K = np.array([np.asarray(self.kernel.envs_struc(sp, s, hyps))[:, 0] for s in strucs])
        P = np.zeros((len(strucs), len(strucs)))
        for a in range(len(strucs)):
            for b in range(a, len(strucs)):  # prior covariance; struc_struc also builds force blocks
                P[a, b] = P[b, a] = np.asarray(self.kernel.struc_struc(strucs[a], strucs[b], hyps))[0, 0]
        C = P - K @ np.asarray(self.gp.Kuu_inverse) @ K.T + K @ np.asarray(self.gp.Sigma) @ K.T
        return (C + C.T) / 2  # the terms nearly cancel; remove round-off asymmetry


def _unit(D, norms):
    """Rows of D divided by their norms; empty environments become zero rows."""
    D, norms = np.asarray(D, dtype=float), np.asarray(norms, dtype=float)
    out = np.zeros_like(D)
    ok = norms > 1e-8
    out[ok] = D[ok] / norms[ok, None]
    return out


BACKENDS = {"flare": FlareUncertainty}


def load_model(model_file, kind="flare"):
    """Load an uncertainty backend of type ``kind`` (see ``BACKENDS``)."""
    return BACKENDS[kind].from_file(model_file)


def compute_unc_config(model, atoms):
    """Stds of total energy (eV), forces (N, 3, eV/A) and stress (6, eV/A^3)."""
    res = model.calculate(atoms)
    return {k: res[k] for k in ("energy_std", "forces_std", "stress_std")}


def compute_unc_env(model, atoms, kind="dtc"):
    """Per-atom uncertainty of the local energies. ``kind="dtc"``: full DTC std
    (eV), an error bar. ``kind="novelty"``: unitless novelty in [0, 1]."""
    return model.calculate(atoms)["env_std" if kind == "dtc" else "env_novelty"]


def compute_covariance(model, structures):
    """(M, M) covariance of the total energies of ``structures`` (eV^2)."""
    return model.energy_covariance(structures)


def compute_unc_LC(model, structures, coeffs):
    """Std of Q = sum_k coeffs[k] * E(structures[k]), with all correlations.
    Constant offsets (e.g. isolated-atom energies) do not change the std."""
    a = np.asarray(coeffs, dtype=float)
    return float(_std(a @ model.energy_covariance(structures) @ a))


def compute_unc_surf_energy(model, slab, bulk, n_surfaces=2):
    """Std of gamma = (E_slab - N_slab/N_bulk * E_bulk) / (n_surfaces * A) in
    eV/A^2. A is the area spanned by the first two slab cell vectors (surface
    normal along c, as built by ASE's surface tools); ``bulk`` is any bulk
    cell of the same material."""
    area = np.linalg.norm(np.cross(slab.cell[0], slab.cell[1]))
    coeffs = np.array([1.0, -len(slab) / len(bulk)]) / (n_surfaces * area)
    return compute_unc_LC(model, [slab, bulk], coeffs)
