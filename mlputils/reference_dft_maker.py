"""Quantum ESPRESSO inputs for DFT reference data, and parsing of the results.

Input generation is driven by one YAML file (see workflows_examples/dft_parameters.yaml):

    mlpu_reference dft_parameters.yaml --input_ref    # reference calculations
    mlpu_reference dft_parameters.yaml --input_conv   # convergence scans
    mlpu_reference dft_parameters.yaml --parse        # outputs -> <output_folder>/parsed.yaml

The YAML holds
  * top-level DFT parameters shared by every calculation (ecutwfc, dual, kpts_per_conv, ...),
  * three lattice constants: a0_tentative (a first guess), a0_relax (from the bulk
    vc-relax) and a0_eos (from the EOS fit). A calculation that needs one of them is
    skipped with a warning while it is missing: run the bulk calculations, write the
    result in the YAML, run the command again;
  * a `reference:` and a `convergence:` block, with one optional sub-block per
    calculation (geometry settings, plus any top-level DFT key to override it there,
    e.g. nspin).

Precedence for each calculation: code defaults < calculation defaults < your
top-level keys < your calculation block. Every calculation writes into its own
subfolder of <output_folder>/reference or <output_folder>/convergence, and a
manifest.yaml there records the resolved parameters and what was skipped.
"""

import yaml

from ase.io import write, read
from ase.build import bulk, fcc111, fcc110, fcc100
from ase.cluster import Octahedron, Decahedron, Icosahedron
from ase import Atoms
from ase.units import Rydberg as ry
from ase.units import kJ, GPa
from ase.eos import EquationOfState
from ase.spacegroup import crystal
from ase.constraints import FixAtoms

import numpy as np

import argparse
import sys
import os
import warnings
from mlputils._outputs import output_path
import re

##################
### parameters ###
##################

REQUIRED = object()  # marks a key that has no default and must be given in the YAML

# Top-level keys: shared by all calculations, overridable in each calculation block.
DEFAULTS = {
    'symbol': REQUIRED,
    'pseudos': REQUIRED,                # {element: pseudopotential file}
    'pseudo_dir': REQUIRED,
    'vacuum': REQUIRED,                 # A, per side, for slabs, clusters, dimers, atoms
    'ecutwfc': REQUIRED,                # Ry
    'dual': REQUIRED,                   # ecutrho = ecutwfc * dual
    'kpts_per_conv': REQUIRED,          # MP points along a conventional cubic edge (k-point density);
                                        # rescaled for other cells; 'gamma' for gamma only
    'koffset': REQUIRED,                # 0, 1 or three 0/1 values
    'econv_eV_peratom': REQUIRED,       # conv_thr = econv_eV_peratom * nat
    'degauss_eV': REQUIRED,
    'output_folder': './',
    'a0_tentative': None,               # A, conventional fcc cell; calculations needing an
    'a0_relax': None,                   # unset one are skipped
    'a0_eos': None,
    'smearing': 'mv',
    'smearing_divider': 1.0,            # degauss = degauss_eV / smearing_divider
    'mixing_beta': 0.7,
    'mixing_mode': 'plain',
    'electron_maxstep': 500,
    'nspin': 1,
    'starting_magnetization': 1.0,      # used only with nspin: 2
    'etot_conv_thr_eV_peratom': 1e-4,   # relaxations only
    'forc_conv_thr': 1e-3,              # relaxations only, Ry/Bohr
}

# Per-calculation defaults; REQUIRED keys must be given in the calculation's block
# (unless it has enabled: false). `a0` names the lattice constant the calculation needs.
REFERENCE = {
    'isolated_atom': dict(mixing_mode='local-TF', electron_maxstep=1500),
    'eos':           dict(a0='tentative', range_perc=[-3, 3], npoints=10),
    'bulk_relax':    dict(a0='tentative'),
    'surfaces':      dict(a0='relax', facets=['111', '110', '100'], size=[2, 2, 7], fixed_layers=3, relax=True),
    'isomers':       dict(a0='tentative', sizes=[55, 147], shapes=['Ih', 'Oh', 'Dh'], mixing_mode='local-TF'),
    'dimers':        dict(a0='tentative', range_nn=[0.65, 3.0], npoints=10, mixing_beta=0.05,
                          mixing_mode='local-TF', electron_maxstep=1500),
    'phonons':       dict(a0='relax', supercell=4, displacement=0.02),
}
CONVERGENCE = {
    'ecutwfc':       dict(a0='tentative', values=REQUIRED),
    'dual':          dict(a0='tentative', values=REQUIRED),
    'kpts_smearing': dict(a0='tentative', kpts_values=REQUIRED, degauss_values=REQUIRED, rattle=0.05, seed=0),
    'isolated_atom': dict(vacuum_values=REQUIRED, mixing_mode='local-TF', electron_maxstep=1500),
}


def load_parameters(path):
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(config, section, name):
    """Parameters of one calculation, following the precedence in the module docstring.
    Raises on unknown keys (so that typos do not pass silently) and on missing
    required ones (block keys only if the calculation is enabled)."""
    defaults = (REFERENCE if section == 'reference' else CONVERGENCE)[name]
    top = {k: v for k, v in config.items() if k not in ('reference', 'convergence')}
    unknown = set(top) - set(DEFAULTS)
    if unknown:
        raise ValueError(f'unknown top-level keys: {sorted(unknown)}')
    block = (config.get(section) or {}).get(name) or {}
    unknown = set(block) - set(DEFAULTS) - set(defaults) - {'enabled'}
    if unknown:
        raise ValueError(f'unknown keys in {section}.{name}: {sorted(unknown)}')
    missing = [k for k, v in DEFAULTS.items() if v is REQUIRED and k not in top]
    if missing:
        raise ValueError(f'missing required top-level keys: {missing}')
    p = {**DEFAULTS, **defaults, **top, **block}
    missing = [k for k, v in defaults.items() if v is REQUIRED and p[k] is REQUIRED]
    if missing and p.get('enabled', True):
        raise ValueError(f'missing required keys in {section}.{name}: {missing} (or set enabled: false)')
    return p


def lattice_constant(p):
    """The lattice constant a calculation needs (None if it needs none or it is missing)."""
    return p.get(f"a0_{p['a0']}") if 'a0' in p else None


#################
### utilities ###
#################

def _gamma_kpoints(value):
    return value is None or (isinstance(value, str) and value.lower() == 'gamma')


def _kpts_grid(value):
    if _gamma_kpoints(value):
        return None  # ASE emits the optimized K_POINTS gamma card.
    if not np.isfinite(value) or value < 1 or int(value) != value:
        raise ValueError('kpts must be a positive integer or gamma')
    return [int(value)] * 3


def _koffset(parameters):
    value = parameters['koffset']
    if value is None or (isinstance(value, str) and value.lower() in ('none', 'null')):
        return 0
    values = [value] * 3 if np.isscalar(value) else list(value)
    if len(values) != 3 or any(v not in (0, 1) for v in values):
        raise ValueError('koffset must be 0, 1, or three 0/1 values')
    return tuple(int(v) for v in values)


def kpts_equiv(length, kpts_ref, length_ref, floor=True):
    if _gamma_kpoints(kpts_ref):
        return None
    _kpts_grid(kpts_ref)  # Validate the reference mesh.
    if not np.isfinite(length) or length <= 0:
        raise ValueError('cell length must be positive')
    k = kpts_ref * length_ref / length
    rounded = np.floor(k) if floor else np.ceil(k)
    return max(1, int(rounded))


def kpts_surf_calculator(cell, kpts_equivalent_conventional, a_ref, floor=True):
    if _gamma_kpoints(kpts_equivalent_conventional):
        return None
    Lx, Ly = np.linalg.norm(cell[0]), np.linalg.norm(cell[1])
    kx = kpts_equiv(Lx, kpts_equivalent_conventional, a_ref, floor)
    ky = kpts_equiv(Ly, kpts_equivalent_conventional, a_ref, floor)
    return [kx, ky, 1]


def input_from_yaml(p, nat, calculation='scf'):
    """pw.x namelists from resolved parameters ``p``; energy thresholds scale with nat.
    starting_magnetization is set in _write (single species: starting_magnetization(1))."""
    input_data = {
        'control': {
            'calculation': calculation,
            'pseudo_dir': p['pseudo_dir'],
            'tstress': True,
            'tprnfor': True,
            'etot_conv_thr': p['etot_conv_thr_eV_peratom']/ry*nat,  # not used if not relaxing
            'forc_conv_thr': p['forc_conv_thr'],                    # not used if not relaxing
        },
        'system': {
            'ecutwfc': p['ecutwfc'],
            'ecutrho': p['ecutwfc']*p['dual'],
            'occupations': 'smearing',
            'smearing': p['smearing'],
            'degauss': p['degauss_eV']/ry/p['smearing_divider'],
            'nspin': p['nspin'],
        },
        'electrons': {
            'mixing_beta': p['mixing_beta'],
            'electron_maxstep': p['electron_maxstep'],
            'mixing_mode': p['mixing_mode'],
            'conv_thr': p['econv_eV_peratom']/ry*nat,
        },
    }
    return input_data


def _write(p, folder, name, atoms, calculation='scf', kpts=None):
    """Write one pw.x input in <output_folder>/<folder>/<symbol>_<name>.pwi; return its path.
    kpts: None/'gamma' (gamma point), an integer n (n x n x n grid) or an explicit 3-list."""
    grid = list(kpts) if isinstance(kpts, (list, tuple)) else _kpts_grid(kpts)
    path = output_path(os.path.join(p['output_folder'], folder), f'{p["symbol"]}_{name}.pwi')
    write(path, atoms, format='espresso-in', input_data=input_from_yaml(p, len(atoms), calculation),
          kpts=grid, koffset=_koffset(p) if grid is not None else 0, pseudopotentials=p['pseudos'])
    if p['nspin'] == 2:
        # ASE writes starting_magnetization(1) from the atoms' initial moments, and older
        # versions rescale it by the valence: set the QE value (fraction, -1..1) directly.
        with open(path) as f:
            text = f.read()
        with open(path, 'w') as f:
            f.write(re.sub(r'starting_magnetization\(1\)\s*=\s*\S+',
                           f"starting_magnetization(1) = {p['starting_magnetization']}", text))
    return path


def _bulk(p, a):
    return bulk(p['symbol'], 'fcc', a, cubic=True)


##############################
### reference calculations ###
##############################

def input_iso(p, folder='reference/isolated_atom'):
    """Isolated atom (spin-polarized by default) in a cubic box."""
    atom = Atoms([p['symbol']], [[0., 0., 0.]], pbc=False)
    atom.center(vacuum=p['vacuum'])
    return [_write(p, folder, 'iso', atom)]


def input_eos(p, a0, folder='reference/eos'):
    """Conventional fcc cells over a0 * (1 + range_perc/100)."""
    lo, hi = p['range_perc']
    return [_write(p, folder, f'fcc_{a:.3f}', _bulk(p, a), kpts=p['kpts_per_conv'])
            for a in np.linspace(a0*(1+lo/100.), a0*(1+hi/100.), p['npoints'])]


def input_fcc_relax(p, a0, folder='reference/bulk_relax'):
    """vc-relax of the conventional fcc cell, starting from a0."""
    return [_write(p, folder, 'fcc_relax', _bulk(p, a0), 'vc-relax', kpts=p['kpts_per_conv'])]


def input_surfaces(p, a0, folder='reference/surfaces'):
    """Slabs of the requested facets; the `fixed_layers` central layers are held
    fixed when relaxing. k-points are rescaled from the conventional cell."""
    builders = {'111': fcc111, '110': fcc110, '100': fcc100}
    nx, ny, nl = p['size']
    if not 0 <= p['fixed_layers'] <= nl:
        raise ValueError('fixed_layers must be between 0 and the number of layers')
    first = (nl - p['fixed_layers'])//2 + 1   # tags run 1..nl; central block is fixed
    files = []
    for facet in p['facets']:
        slab = builders[str(facet)](p['symbol'], (nx, ny, nl), a=a0, vacuum=p['vacuum'])
        if p['relax']:
            fixed = (slab.get_tags() >= first) & (slab.get_tags() < first + p['fixed_layers'])
            slab.set_constraint(FixAtoms(mask=fixed))
        name = f'surf_{facet}_{nx}x{ny}x{nl}' + ('_relax' if p['relax'] else '')
        files.append(_write(p, folder, name, slab, 'relax' if p['relax'] else 'scf',
                            kpts=kpts_surf_calculator(slab.get_cell(), p['kpts_per_conv'], a0)))
    return files


ISOMERS = {  # size -> shape -> builder(symbol, a0)
    55:  {'Ih': lambda s, a: Icosahedron(s, 3, a), 'Oh': lambda s, a: Octahedron(s, 5, 2, a),
          'Dh': lambda s, a: Decahedron(s, 3, 3, 0, a)},
    147: {'Ih': lambda s, a: Icosahedron(s, 4, a), 'Oh': lambda s, a: Octahedron(s, 7, 3, a),
          'Dh': lambda s, a: Decahedron(s, 4, 4, 0, a)},
}


def input_isomers(p, a0, folder='reference/isomers'):
    """Relaxations of Ih/Oh/Dh clusters of the requested sizes (55, 147)."""
    files = []
    for size in p['sizes']:
        for shape in p['shapes']:
            cluster = ISOMERS[size][shape](p['symbol'], a0)
            cluster.center(vacuum=p['vacuum'])
            files.append(_write(p, folder, f'{shape}_{len(cluster)}_relax', cluster, 'relax'))
    return files


def input_dimers(p, a0, folder='reference/dimers'):
    """Dimers at separations range_nn (in units of the fcc nearest-neighbour distance a0/sqrt(2))."""
    nn = a0/np.sqrt(2.)
    files = []
    for d in np.linspace(p['range_nn'][0]*nn, p['range_nn'][1]*nn, p['npoints']):
        dimer = Atoms([p['symbol']]*2, [[0., 0., 0.], [0., 0., d]])
        dimer.center(vacuum=p['vacuum'])
        files.append(_write(p, folder, f'dimer_{d:.3f}', dimer))
    return files


def input_phonons(p, a0, folder='reference/phonons'):
    """Finite-displacement supercells from phonopy (primitive fcc cell at a0, repeated
    `supercell` times); also writes the phonopy yaml needed to parse the forces."""
    from phonopy import Phonopy
    from phonopy.structure.atoms import PhonopyAtoms

    cell = crystal(p['symbol'], [(0., 0., 0.)], spacegroup=225, cellpar=[a0, a0, a0, 90., 90., 90.], primitive_cell=True)
    phcell = PhonopyAtoms(cell=cell.get_cell(), positions=cell.get_positions(), numbers=cell.get_atomic_numbers())
    phonon = Phonopy(phcell, supercell_matrix=np.eye(3)*p['supercell'])
    phonon.generate_displacements(distance=p['displacement'])
    files = []
    for i, sc in enumerate(phonon.supercells_with_displacements):
        atoms = Atoms(cell=sc.cell, numbers=sc.numbers, positions=sc.positions, pbc=True)
        files.append(_write(p, folder, f'phonopy_structure_{i}', atoms,
                            kpts=kpts_equiv(atoms.cell.lengths()[0], p['kpts_per_conv'], a0)))
    yaml_file = output_path(os.path.join(p['output_folder'], folder), f'{p["symbol"]}_phonopy.yaml')
    phonon.save(yaml_file)
    return files + [yaml_file]


################################
### convergence calculations ###
################################

def convergence_ecutwfc(p, a0, folder='convergence/ecutwfc'):
    return [_write({**p, 'ecutwfc': e}, folder, f'bulk_ecut_{e}', _bulk(p, a0), kpts=p['kpts_per_conv'])
            for e in p['values']]


def convergence_dual(p, a0, folder='convergence/dual'):
    return [_write({**p, 'dual': d}, folder, f'bulk_dual_{d}', _bulk(p, a0), kpts=p['kpts_per_conv'])
            for d in p['values']]


def convergence_kpts_smearing(p, a0, folder='convergence/kpts_smearing'):
    """Rattled conventional cell (displacements ~ rattle*a0, reproducible via seed)
    over a grid of k-points and smearing widths (eV)."""
    atoms = _bulk(p, a0)
    atoms.positions += np.random.default_rng(p['seed']).normal(scale=p['rattle']*a0, size=atoms.positions.shape)
    return [_write({**p, 'degauss_eV': s}, folder, f'bulk_kpts_{k}x{k}x{k}_smearing_{s}eV', atoms, kpts=k)
            for k in p['kpts_values'] for s in p['degauss_values']]


def convergence_iso(p, folder='convergence/isolated_atom'):
    """Isolated atom over box sizes (vacuum, A per side)."""
    files = []
    for v in p['vacuum_values']:
        atom = Atoms([p['symbol']], [[0., 0., 0.]], pbc=False)
        atom.center(vacuum=v)
        files.append(_write(p, folder, f'iso_vacuum_{v}', atom))
    return files


#####################
### main wrappers ###
#####################

REFERENCE_MAKERS = {'isolated_atom': input_iso, 'eos': input_eos, 'bulk_relax': input_fcc_relax,
                    'surfaces': input_surfaces, 'isomers': input_isomers, 'dimers': input_dimers,
                    'phonons': input_phonons}
CONVERGENCE_MAKERS = {'ecutwfc': convergence_ecutwfc, 'dual': convergence_dual,
                      'kpts_smearing': convergence_kpts_smearing, 'isolated_atom': convergence_iso}


def write_inputs(config, section):
    """Write every enabled calculation of ``section`` ('reference' or 'convergence').
    Calculations whose lattice constant is missing are skipped with a warning.
    Returns the manifest, also written to <output_folder>/<section>/manifest.yaml."""
    makers = REFERENCE_MAKERS if section == 'reference' else CONVERGENCE_MAKERS
    unknown = set(config.get(section) or {}) - set(makers)
    if unknown:
        raise ValueError(f'unknown calculations in {section}: {sorted(unknown)}')
    resolved = {name: resolve(config, section, name) for name in makers}  # validate before writing
    manifest = {}
    for name, maker in makers.items():
        p = resolved[name]
        if not p.get('enabled', True):
            manifest[name] = {'skipped': 'disabled'}
            continue
        if 'a0' in p and lattice_constant(p) is None:
            reason = f'needs a0_{p["a0"]}, which is not set'
            warnings.warn(f'{section}.{name} skipped: {reason}')
            manifest[name] = {'skipped': reason}
            continue
        try:
            files = maker(p, lattice_constant(p)) if 'a0' in p else maker(p)
        except ImportError as e:  # e.g. phonopy not installed
            warnings.warn(f'{section}.{name} skipped: {e}')
            manifest[name] = {'skipped': str(e)}
            continue
        manifest[name] = {'parameters': p,
                          'files': [os.path.relpath(f, p['output_folder']) for f in files]}
    out = output_path(os.path.join(config.get('output_folder', DEFAULTS['output_folder']), section), 'manifest.yaml')
    with open(out, 'w') as f:
        yaml.safe_dump(manifest, f, sort_keys=False)
    return manifest


###############
### parsing ###
###############

# Each output is read with ASE (energy, forces, stress, final geometry). If ASE fails
# (e.g. ASE 3.22, pinned by FLARE, on spin-polarized output of recent QE versions),
# the energy, total force, pressure and cell volume are read from the pw.x text
# ('!    total energy' etc.) and the geometry from the matching .pwi; the fallback is
# reported in the warnings of parsed.yaml.

J_M2 = 16.0218  # eV/A^2 -> J/m^2


def read_pwo(path, relax=False):
    """Results of one pw.x output: dict with 'energy' (eV), 'total_force' (eV/A, as
    pw.x 'Total force'), 'pressure' (GPa), 'volume' (A^3, final cell), 'atoms' (final
    geometry), 'forces' (N,3 array, ASE only) and 'reader' ('ase' or the reason ASE
    failed). Raises ValueError with the reason if the file cannot be used."""
    if not os.path.exists(path):
        raise ValueError('missing')
    with open(path) as f:
        text = f.read()
    if 'convergence NOT achieved' in text:
        raise ValueError('scf not converged')
    if relax and 'bfgs converged' not in text:
        raise ValueError('relaxation not converged')
    try:
        atoms = read(path, format='espresso-out', index=-1)
        results = atoms.calc.results
        forces, stress = results.get('forces'), results.get('stress')
        return dict(energy=float(results['energy']),
                    total_force=float(np.linalg.norm(forces)) if forces is not None else None,
                    pressure=float(-np.mean(stress[:3])/GPa) if stress is not None else None,
                    volume=float(atoms.get_volume()), atoms=atoms, forces=forces, reader='ase')
    except Exception as e:
        result = _read_pwo_text(path, text)
        result['reader'] = f"text ({type(e).__name__}{': ' + str(e) if str(e) else ''})"
        return result


def _read_pwo_text(path, text):
    """Fallback: the last values pw.x prints, geometry from the .pwi next to the output."""
    from ase.units import Bohr
    energies = re.findall(r'^!\s+total energy\s+=\s+(\S+)\s+Ry', text, re.M)
    if not energies:
        raise ValueError('no total energy found')
    forces = re.findall(r'Total force\s*=\s*(\S+)', text)
    pressures = re.findall(r'P=\s*(\S+)', text)
    volumes = re.findall(r'unit-cell volume\s*=\s*(\S+)\s*\(?a\.u\.\)?\^3', text)
    pwi = path[:-4] + '.pwi'
    if not os.path.exists(pwi):
        raise ValueError(f'ASE could not read the output and {os.path.basename(pwi)} was not found')
    return dict(energy=float(energies[-1])*ry,
                total_force=float(forces[-1])*ry/Bohr if forces else None,
                pressure=float(pressures[-1])/10. if pressures else None,
                volume=float(volumes[-1])*Bohr**3 if volumes else None,
                atoms=read(pwi, format='espresso-in'), forces=None)


class _Parsed:
    """Collects results: scalars per calculation, curves (lists), warnings, failures."""

    def __init__(self):
        self.reference, self.convergence, self.curves = {}, {}, {}
        self.warnings, self.failed = [], {}

    def warn(self, message):
        warnings.warn(message)
        self.warnings.append(message)

    def read(self, name, files, relax=False):
        """{path: result} for the usable files; the others go to failed[name]."""
        ok = {}
        for path in files:
            try:
                ok[path] = read_pwo(path, relax)
            except ValueError as e:
                self.failed.setdefault(name, {})[os.path.basename(path)] = str(e)
                continue
            if ok[path]['reader'] != 'ase':
                self.warn(f"{name}: {os.path.basename(path)} read from the pw.x text, ASE failed: "
                          f"{ok[path]['reader'][6:-1]}")
        return ok


def _files(folder, pattern):
    """(match, .pwo path) pairs for the inputs (.pwi) in ``folder`` whose output name
    fully matches ``pattern``: outputs that do not exist are then reported as missing."""
    if not os.path.isdir(folder):
        return []
    names = [f[:-4] + '.pwo' for f in sorted(os.listdir(folder)) if f.endswith('.pwi')]
    found = [(re.fullmatch(pattern, f), os.path.join(folder, f)) for f in names]
    return [(m, path) for m, path in found if m]


def _parse_reference(s, ref, out):
    """Reference calculations in folder ``ref`` for element ``s``, into ``out``."""
    E_iso = e_bulk = None
    q = re.escape(s)

    # isolated atom
    iso = out.read('isolated_atom', [os.path.join(ref, 'isolated_atom', f'{s}_iso.pwo')])
    if iso:
        E_iso = next(iter(iso.values()))['energy']
        out.reference['isolated_atom'] = {'E_iso': E_iso}

    # equation of state (Murnaghan), conventional fcc cells
    eos = out.read('eos', [p for _, p in _files(os.path.join(ref, 'eos'), rf'{q}_fcc_[\d.]+\.pwo')])
    if len(eos) >= 5:
        n = len(next(iter(eos.values()))['atoms'])
        V = np.array([r['atoms'].get_volume() for r in eos.values()])
        E = np.array([r['energy'] for r in eos.values()])
        order = np.argsort(V)
        v0, e0, B = EquationOfState(V[order], E[order], eos='murnaghan').fit()
        res = {'a0_eos': float((4*v0/n)**(1/3)), 'Bulk_modulus': float(B/kJ*1e24), 'E0_per_atom': float(e0/n)}
        if E_iso is not None:
            res['ecoh_eos'] = float(e0/n - E_iso)
        out.reference['eos'] = res
        out.curves['eos'] = {'a0': [float((4*v/n)**(1/3)) for v in V[order]],
                             'energy_per_atom': [float(e/n) for e in E[order]]}
    elif eos:
        out.warn(f'eos: only {len(eos)} usable points, no fit (need 5)')

    # bulk vc-relax: the volume is the last one printed by pw.x
    relax = out.read('bulk_relax', [os.path.join(ref, 'bulk_relax', f'{s}_fcc_relax.pwo')], relax=True)
    if relax:
        r = next(iter(relax.values()))
        n = len(r['atoms'])
        e_bulk = r['energy']/n
        res = {'a0_relax': float((4*(r['volume'] or r['atoms'].get_volume())/n)**(1/3)),  # final cell
               'E_per_atom': float(e_bulk)}
        if E_iso is not None:
            res['ecoh_relax'] = float(e_bulk - E_iso)
        out.reference['bulk_relax'] = res

    # surfaces, referenced to the relaxed bulk energy per atom
    found = _files(os.path.join(ref, 'surfaces'), rf'{q}_surf_(\w+?)_(\d+)x(\d+)x(\d+)(?:_relax)?\.pwo')
    if found and e_bulk is None:
        out.warn('surfaces: no relaxed bulk energy, surface energies not computed')
    elif found:
        res, curves = {}, {}
        for m, path in found:
            r = out.read('surfaces', [path], relax=path.endswith('_relax.pwo')).get(path)
            if r is None:
                continue
            cell = r['atoms'].get_cell()
            gamma = (r['energy'] - len(r['atoms'])*e_bulk)/(2*np.linalg.norm(np.cross(cell[0], cell[1])))*J_M2
            curves.setdefault(m.group(1), []).append((int(m.group(4)), float(gamma), os.path.basename(path)))
        for facet, values in curves.items():
            values.sort()
            if len(values) > 1:
                out.warn(f'surfaces {facet}: {len(values)} slabs found, using the thickest ({values[-1][0]} layers)')
            res[facet] = {'surface_energy': values[-1][1], 'layers': values[-1][0], 'file': values[-1][2]}
        out.reference['surfaces'] = res
        out.curves['surfaces'] = {f: {'layers': [v[0] for v in vals], 'surface_energy': [v[1] for v in vals]}
                                  for f, vals in curves.items()}

    # isomers: energies, excess energies, gaps to the lowest isomer of each size
    found = _files(os.path.join(ref, 'isomers'), rf'{q}_([A-Za-z]+)_(\d+)_relax\.pwo')
    isomers = out.read('isomers', [p for _, p in found], relax=True)
    res = {}
    for m, path in found:
        if path in isomers:
            r = isomers[path]
            entry = {'energy': float(r['energy'])}
            if e_bulk is not None:
                N = len(r['atoms'])
                entry['excess_energy'] = float((r['energy'] - N*e_bulk)/N**(2/3))
            res.setdefault(int(m.group(2)), {})[m.group(1)] = entry
    for size, shapes in res.items():
        lowest = min(e['energy'] for e in shapes.values())
        for e in shapes.values():
            e['gap_to_lowest'] = e['energy'] - lowest
    if res:
        out.reference['isomers'] = dict(sorted(res.items()))

    # dimers: binding curve E - 2 E_iso
    found = _files(os.path.join(ref, 'dimers'), rf'{q}_dimer_[\d.]+\.pwo')
    dimers = out.read('dimers', [p for _, p in found])
    if dimers:
        d = np.array([r['atoms'].get_distance(0, 1) for r in dimers.values()])
        E = np.array([r['energy'] for r in dimers.values()]) - (2*E_iso if E_iso is not None else 0.)
        order = np.argsort(d)
        key = 'binding_energy' if E_iso is not None else 'energy'
        i = int(np.argmin(E))
        out.reference['dimers'] = {'distance_min': float(d[i]), f'{key}_min': float(E[i])}
        out.curves['dimers'] = {'distance': [float(x) for x in d[order]], key: [float(x) for x in E[order]]}

    # phonons: forces of all displaced supercells -> force constants, band structure
    folder = os.path.join(ref, 'phonons')
    found = _files(folder, rf'{q}_phonopy_structure_(\d+)\.pwo')
    if found:
        found.sort(key=lambda mp: int(mp[0].group(1)))  # 2 before 10
        try:
            out.reference['phonons'] = _parse_phonons(s, folder, [p for _, p in found], out)
        except ImportError as e:
            out.warn(f'phonons: {e}')
    return E_iso


def _parse_phonons(s, folder, files, out):
    from phonopy import load
    phonon = load(os.path.join(folder, f'{s}_phonopy.yaml'))
    if len(files) != len(phonon.supercells_with_displacements):
        out.warn(f'phonons: {len(files)} outputs for {len(phonon.supercells_with_displacements)} displacements, not parsed')
        return {}
    results = out.read('phonons', files)
    forces = [results[p]['forces'] for p in files if p in results]
    if len(forces) < len(files) or any(f is None for f in forces):
        out.warn('phonons: forces missing for some displacements (ASE must read them), not parsed')
        return {}
    phonon.forces = forces
    phonon.produce_force_constants()
    params, bands = os.path.join(folder, 'phonopy_params.yaml'), os.path.join(folder, 'band.yaml')
    phonon.save(params, settings={'force_constants': True})
    phonon.auto_band_structure(write_yaml=True, filename=bands)  # plot: phonopy-bandplot band.yaml
    return {'phonopy_params': params, 'band_structure': bands}


CONVERGENCE_FILES = {  # scan -> (file pattern, parameter names from the groups)
    'ecutwfc':       (r'{s}_bulk_ecut_([\d.]+)\.pwo', ['ecutwfc']),
    'dual':          (r'{s}_bulk_dual_([\d.]+)\.pwo', ['dual']),
    'kpts_smearing': (r'{s}_bulk_kpts_(\d+)x\d+x\d+_smearing_([\d.eE+-]+)eV\.pwo', ['kpts', 'degauss_eV']),
    'isolated_atom': (r'{s}_iso_vacuum_([\d.]+)\.pwo', ['vacuum']),
}


def _parse_convergence(s, conv, out):
    """Each scan: energy per atom, total force, pressure; differences from the most
    converged point (largest value; for kpts_smearing, largest k at each smearing)."""
    for scan, (pattern, names) in CONVERGENCE_FILES.items():
        found = _files(os.path.join(conv, scan), pattern.format(s=re.escape(s)))
        results = out.read(scan, [p for _, p in found])
        rows = []
        for m, path in found:
            if path in results:
                r = results[path]
                rows.append([_number(g) for g in m.groups()] +
                            [r['energy']/len(r['atoms']), r['total_force'], r['pressure']])
        if not rows:
            continue
        rows.sort()
        groups = {}  # rows sharing all parameters but the first (kpts_smearing: same smearing)
        for row in rows:
            groups.setdefault(tuple(row[1:len(names)]), []).append(row)
        curves, res = {}, {}
        for key, rs in groups.items():
            ref = rs[-1]
            label = f'degauss_eV={key[0]}' if key else None  # only kpts_smearing has groups
            curves[label] = {names[0]: [r[0] for r in rs],
                             'energy_per_atom': [r[len(names)] for r in rs],
                             'dE_meV_per_atom': [(r[len(names)] - ref[len(names)])*1e3 for r in rs],
                             'total_force': [r[len(names)+1] for r in rs],
                             'pressure_GPa': [r[len(names)+2] for r in rs]}
            if len(rs) > 1:  # change between the two most converged points
                res[label] = {'last_dE_meV_per_atom': (rs[-2][len(names)] - ref[len(names)])*1e3,
                              f'last_{names[0]}': ref[0]}
        out.convergence[scan] = res.get(None, res)
        out.curves.setdefault('convergence', {})[scan] = curves.get(None, curves)


def _number(text):
    return int(text) if re.fullmatch(r'\d+', text) else float(text)


def parse_outputs(config):
    """Parse every pw.x output found under <output_folder>/reference and
    <output_folder>/convergence (current naming conventions) and write
    <output_folder>/parsed.yaml: benchmark keys first, then the scalars of each
    calculation, warnings and failed files, and all lists (curves) at the end."""
    s, folder = config['symbol'], config.get('output_folder', DEFAULTS['output_folder'])
    out = _Parsed()
    E_iso = _parse_reference(s, os.path.join(folder, 'reference'), out)
    _parse_convergence(s, os.path.join(folder, 'convergence'), out)

    eos, surf = out.reference.get('eos', {}), out.reference.get('surfaces', {})
    benchmark = {'symbol': s, 'E_iso': E_iso,                      # names used by benchmark_setup.yaml
                 'fcc_lattice_constant': eos.get('a0_eos'), 'cohesive_energy': eos.get('ecoh_eos'),
                 'Bulk_modulus': eos.get('Bulk_modulus')}
    for facet in ('111', '110', '100'):
        benchmark[f'{facet}_surface_energy'] = surf.get(facet, {}).get('surface_energy')
    parsed = {**benchmark, 'reference': out.reference, 'convergence': out.convergence,
              'warnings': out.warnings, 'failed': out.failed, 'curves': out.curves}
    path = output_path(folder, 'parsed.yaml')
    with open(path, 'w') as f:
        f.write('# units: eV, Angstrom, GPa, J/m^2 (surface energies); E_iso, energies: total, eV\n')
        yaml.safe_dump(_plain(parsed), f, sort_keys=False)
    return parsed


def _plain(obj):
    """numpy scalars and tuples -> plain Python, for yaml.safe_dump."""
    if isinstance(obj, dict):
        return {(str(k) if not isinstance(k, (str, int)) else k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def plot_references(symbol, in_path=None, directory='.'):
    """
    A function to plot all kinds of reference values in one place after running parse_qe_results and parse_phonons
    """

    import matplotlib.pyplot as plt

    #First, load all data

    #get parsed data
    if in_path is None:
        in_path = f"{symbol}_reference_data.yaml"

    with open(in_path, 'r') as f:
        parsed_data = yaml.safe_load(f)

    #EOS
    try:
        alats_eos, energies_eos = np.loadtxt(parsed_data.get('eos_file'), unpack=True)
        eos=True
    except Exception as e:
        print(f'Did not work with {symbol}_eos.dat: {e}')
        eos=False
    
    #surface energies vs layers curves
    try:
        layers_111, energies_111 = np.loadtxt(parsed_data.get("111_surface_energy_file"), unpack=True)
        layers_110, energies_110 = np.loadtxt(parsed_data.get("110_surface_energy_file"), unpack=True)
        layers_100, energies_100 = np.loadtxt(parsed_data.get("100_surface_energy_file"), unpack=True)
        surf = True
    except Exception as e:
        print(f'Did not work with {parsed_data.get("111_surface_energy_file")} & co.: {e}')
        surf = False

    #plot
    fig, axs = plt.subplots(2,2)

    #eos
    if eos:
        axs[0,0].plot(alats_eos, energies_eos)
        axs[0,0].set_title('Equation of state')
        eos_text = f"ecoh: {parsed_data.get('cohesive_energy'):.3d} eV\nalat: {parsed_data.get('a0_eos'):.3d} Ang.\n   B: {parsed_data.get('Bulk_modulus'):.3d} GPa."
        x_text = (alats_eos[0] + alats_eos[-1])/2.
        y_text = energies_eos[0]
        axs[0,0].text(x_text,y_text,eos_text)

    if surf:
        axs[0,1].plot(layers_100, energies_100, label='100')
        axs[0,1].plot(layers_110, energies_110, label='110')
        axs[0,1].plot(layers_111, energies_111, label='111')

        axs[0,1].legend()

        axs[0,1].set_title('Surface energies')
    
    plt.show()
    

#################
### main code ###
#################


def cli(argv=None):
    """mlpu_reference dft_parameters.yaml --input_ref | --input_conv | --parse"""
    parser = argparse.ArgumentParser(prog='mlpu_reference',
                                     description='Quantum ESPRESSO inputs and parsing for DFT reference data.')
    parser.add_argument('parameters', help='YAML file, e.g. workflows_examples/dft_parameters.yaml')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--input_ref', action='store_true', help='reference calculations')
    mode.add_argument('--input_conv', action='store_true', help='convergence scans')
    mode.add_argument('--parse', action='store_true', help='parse outputs into <output_folder>/parsed.yaml')
    args = parser.parse_args(argv)
    if args.parse:
        config = load_parameters(args.parameters)
        parsed = parse_outputs(config)
        print(f"parsed {len(parsed['reference'])} reference calculations and {len(parsed['convergence'])} "
              f"convergence scans into {os.path.join(config.get('output_folder', './'), 'parsed.yaml')}")
        for name, files in parsed['failed'].items():
            print(f'{name}: {len(files)} files not usable (see parsed.yaml)')
        return
    section = 'reference' if args.input_ref else 'convergence'
    manifest = write_inputs(load_parameters(args.parameters), section)
    for name, entry in manifest.items():
        print(f'{section}.{name}: ' + (f"{len(entry['files'])} files" if 'files' in entry else f"skipped ({entry['skipped']})"))


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[1] == 'plot':  # deprecated, to be restructured
        plot_references(sys.argv[2])
    else:
        cli()
