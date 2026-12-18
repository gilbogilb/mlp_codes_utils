"""Parser checks on stub pw.x outputs: the lines pw.x prints, with EMT energies
of the geometry in the matching .pwi."""
from pathlib import Path
import importlib.util
import numpy as np
import pytest, yaml
from ase.calculators.emt import EMT
from ase.eos import EquationOfState
from ase.io import read, write
from ase.build import bulk
from ase import units
from ase.units import Bohr, Rydberg as ry
from mlputils import reference_dft_maker as d
ROOT = Path(__file__).resolve().parents[1]


def config(**updates):
    cfg = yaml.safe_load((ROOT/'workflows_examples/dft_parameters.yaml').read_text())
    cfg.update(output_folder='output', a0_relax=3.6, **updates)
    cfg['reference']['phonons']['enabled'] = False
    return cfg


def emt_energy(pwi):
    atoms = read(pwi, format='espresso-in')
    atoms.calc = EMT()
    return atoms.get_potential_energy()


def stub(pwi, energy=None, volume=None, converged=True, relaxed=None):
    """Write <name>.pwo next to <name>.pwi with the lines the parser reads."""
    pwi = Path(pwi)
    energy = emt_energy(pwi) if energy is None else energy
    volume = read(pwi, format='espresso-in').get_volume() if volume is None else volume
    relaxed = pwi.stem.endswith('relax') if relaxed is None else relaxed
    text = (f'     unit-cell volume          =     {volume/Bohr**3:.6f} (a.u.)^3\n'
            '     atom    1 (R=0.198)  charge= 10.9188  magn= 1.0000\n'   # recent-QE magnetization line
            f'!    total energy              =     {energy/ry:.10f} Ry\n'
            '     Total force =     0.010000     Total SCF correction =     0.000000\n'
            '          total   stress  (Ry/bohr**3)                   (kbar)     P=       -5.00\n')
    if not converged:
        text += '     convergence NOT achieved after 100 iterations: stopping\n'
    if relaxed:
        text += '     bfgs converged in   3 scf cycles and   2 bfgs steps\n'
    pwi.with_suffix('.pwo').write_text(text)


def stub_all(folder):
    for pwi in Path(folder).rglob('*.pwi'):
        stub(pwi)


@pytest.fixture
def parsed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    d.write_inputs(config(), 'reference')
    stub_all('output/reference')
    return d.parse_outputs(config())


def test_reference_values_match_emt(parsed):
    E_iso = emt_energy('output/reference/isolated_atom/Cu_iso.pwi')
    assert np.isclose(parsed['E_iso'], E_iso)
    files = sorted(Path('output/reference/eos').glob('*.pwi'))
    V = [read(f, format='espresso-in').get_volume() for f in files]
    v0, e0, B = EquationOfState(V, [emt_energy(f) for f in files], eos='murnaghan').fit()
    assert np.isclose(parsed['fcc_lattice_constant'], (v0)**(1/3), rtol=1e-6)
    assert np.isclose(parsed['cohesive_energy'], e0/4 - E_iso, rtol=1e-6)
    assert 100 < parsed['Bulk_modulus'] < 200
    for facet in ('111', '110', '100'):
        assert 0.5 < parsed[f'{facet}_surface_energy'] < 3
    assert parsed['reference']['surfaces']['111']['layers'] == 7
    isomers = parsed['reference']['isomers']
    assert set(isomers) == {55, 147} and all(len(v) == 3 for v in isomers.values())
    for shapes in isomers.values():
        assert min(e['gap_to_lowest'] for e in shapes.values()) == 0
        assert all(e['excess_energy'] > 0 for e in shapes.values())
    assert parsed['reference']['dimers']['binding_energy_min'] < 0
    assert parsed['failed'] == {}
    assert parsed['warnings'] and all('read from the pw.x text' in w for w in parsed['warnings'])  # stubs: ASE fails


def test_read_pwo_ase_and_text_fallback(tmp_path):
    from ase.test.fio.test_espresso import pw_output_text  # real pw.x output shipped with ASE
    pwo = tmp_path/'sample.pwo'
    pwo.write_text(pw_output_text)
    ref = read(pwo, format='espresso-out', index=-1)
    r = d.read_pwo(str(pwo))
    assert r['reader'] == 'ase' and np.isclose(r['energy'], ref.get_potential_energy())
    assert np.isclose(r['total_force'], np.linalg.norm(ref.get_forces()))
    assert np.isclose(r['pressure'], -ref.get_stress()[:3].mean()/units.GPa)
    assert len(r['atoms']) == len(ref) and r['forces'].shape == (len(ref), 3)
    # ASE cannot read a stub: energy from the '!' line, geometry from the .pwi
    pwi = tmp_path/'Cu.pwi'
    write(pwi, bulk('Cu', cubic=True), format='espresso-in', pseudopotentials={'Cu': 'Cu.UPF'})
    stub(pwi, energy=-10.0)
    r = d.read_pwo(str(tmp_path/'Cu.pwo'))
    assert r['reader'].startswith('text') and np.isclose(r['energy'], -10.0) and r['forces'] is None
    assert np.isclose(r['pressure'], -0.5) and len(r['atoms']) == 4


def test_parsed_yaml_layout(parsed):
    text = Path('output/parsed.yaml').read_text()
    data = yaml.safe_load(text)
    keys = list(data)
    assert keys[:9] == ['symbol', 'E_iso', 'fcc_lattice_constant', 'cohesive_energy', 'Bulk_modulus',
                        '111_surface_energy', '110_surface_energy', '100_surface_energy', 'reference']
    assert keys[-1] == 'curves' and text.startswith('# units')
    assert len(data['curves']['eos']['a0']) == 10


def test_relax_volume_unconverged_and_thickest_slab(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = config()
    d.write_inputs(cfg, 'reference')
    cfg['reference']['surfaces']['size'] = [2, 2, 5]
    d.write_inputs(cfg, 'reference')
    stub_all('output/reference')
    stub('output/reference/bulk_relax/Cu_fcc_relax.pwi', volume=3.61**3)       # cell changed in vc-relax
    stub(sorted(Path('output/reference/eos').glob('*.pwi'))[0], converged=False)
    stub('output/reference/isomers/Cu_Ih_55_relax.pwi', relaxed=False)
    with pytest.warns(UserWarning, match='using the thickest'):
        parsed = d.parse_outputs(cfg)
    assert np.isclose(parsed['reference']['bulk_relax']['a0_relax'], 3.61)
    assert list(parsed['failed']['eos'].values()) == ['scf not converged']
    assert parsed['failed']['isomers'] == {'Cu_Ih_55_relax.pwo': 'relaxation not converged'}
    assert len(parsed['curves']['eos']['a0']) == 9 and 'Ih' not in parsed['reference']['isomers'][55]
    assert parsed['reference']['surfaces']['111']['layers'] == 7
    assert parsed['curves']['surfaces']['111']['layers'] == [5, 7]


def test_missing_isolated_atom(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    d.write_inputs(config(), 'reference')
    stub_all('output/reference')
    Path('output/reference/isolated_atom/Cu_iso.pwo').unlink()
    parsed = d.parse_outputs(config())
    assert parsed['E_iso'] is None and parsed['cohesive_energy'] is None
    assert parsed['fcc_lattice_constant'] is not None and parsed['111_surface_energy'] is not None
    assert parsed['failed']['isolated_atom'] == {'Cu_iso.pwo': 'missing'}
    assert 'energy_min' in parsed['reference']['dimers']


def test_outputs_not_yet_run_are_reported_missing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    d.write_inputs(config(), 'reference')
    stub_all('output/reference')
    Path('output/reference/dimers/Cu_dimer_1.642.pwo').unlink()
    parsed = d.parse_outputs(config())
    assert parsed['failed'] == {'dimers': {'Cu_dimer_1.642.pwo': 'missing'}}
    assert len(parsed['curves']['dimers']['distance']) == 9


def test_convergence_scans(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    d.write_inputs(config(), 'convergence')
    for pwi in Path('output/convergence').rglob('*.pwi'):  # fake cutoff dependence: E(ecut) -> E + 1/ecut
        ecut = float(pwi.read_text().split('ecutwfc          = ')[1].split()[0])
        stub(pwi, energy=emt_energy(pwi) + 4/ecut)
    parsed = d.parse_outputs(config())
    conv, curves = parsed['convergence'], parsed['curves']['convergence']
    assert set(conv) == {'ecutwfc', 'dual', 'kpts_smearing', 'isolated_atom'}
    assert np.isclose(conv['ecutwfc']['last_dE_meV_per_atom'], (1/100 - 1/120)*1e3)
    assert conv['ecutwfc']['last_ecutwfc'] == 120
    assert curves['ecutwfc']['dE_meV_per_atom'][-1] == 0 and len(curves['ecutwfc']['ecutwfc']) == 11
    assert len(curves['kpts_smearing']) == 6 and curves['kpts_smearing']['degauss_eV=0.5']['kpts'][-1] == 22
    assert curves['isolated_atom']['vacuum'] == [8, 10, 12, 15]
    assert curves['ecutwfc']['pressure_GPa'][0] == -0.5


@pytest.mark.skipif(importlib.util.find_spec('phonopy') is None, reason='phonopy not installed')
def test_phonons(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = config()
    cfg['reference']['phonons'].update(enabled=True, supercell=2)
    d.write_inputs(cfg, 'reference')
    stub_all('output/reference')

    def fake_read(path, format=None, **kw):  # 'ASE reads the outputs': EMT on the .pwi geometry
        if format != 'espresso-out':
            return read(path, format=format, **kw)
        atoms = read(str(path)[:-4] + '.pwi', format='espresso-in')
        atoms.calc = EMT()
        atoms.get_forces()
        return atoms
    monkeypatch.setattr(d, 'read', fake_read)
    parsed = d.parse_outputs(cfg)
    assert Path(parsed['reference']['phonons']['band_structure']).exists()


def test_cli_parse(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    d.write_inputs(config(), 'reference')
    stub_all('output/reference')
    Path('p.yaml').write_text(yaml.safe_dump(config()))
    d.cli(['p.yaml', '--parse'])
    assert 'parsed.yaml' in capsys.readouterr().out and Path('output/parsed.yaml').exists()
