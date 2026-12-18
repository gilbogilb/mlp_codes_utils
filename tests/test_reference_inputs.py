from pathlib import Path
import importlib.util
import numpy as np
import pytest, yaml
from ase.io import read
from mlputils import reference_dft_maker as d
ROOT = Path(__file__).resolve().parents[1]
HAS_PHONOPY = importlib.util.find_spec('phonopy') is not None


def config(**updates):
    cfg = yaml.safe_load((ROOT/'workflows_examples/dft_parameters.yaml').read_text())
    cfg.update(output_folder='output', **updates)
    cfg['reference']['phonons']['enabled'] = HAS_PHONOPY  # phonopy is optional
    return cfg


def kpoints(path):
    text = Path(path).read_text()
    if 'K_POINTS gamma' in text:
        return 'gamma'
    return list(map(int, text.split('K_POINTS automatic\n')[1].splitlines()[0].split()))


@pytest.mark.parametrize('symbol,a0', [('Cu', 3.572), ('Al', 4.015), ('Au', 4.099)])
@pytest.mark.parametrize('kpts', ['gamma', 8])
def test_reference_inputs_in_subfolders(tmp_path, monkeypatch, symbol, a0, kpts):
    monkeypatch.chdir(tmp_path)
    cfg = config(symbol=symbol, a0_tentative=a0, a0_relax=a0, kpts_per_conv=kpts, pseudos={symbol: f'{symbol}.UPF'})
    cfg['reference']['phonons']['supercell'] = 2
    manifest = d.write_inputs(cfg, 'reference')
    counts = {name: len(entry['files']) for name, entry in manifest.items() if 'files' in entry}
    expected = dict(isolated_atom=1, eos=10, bulk_relax=1, surfaces=3, isomers=6, dimers=10, phonons=2)
    if not HAS_PHONOPY:
        expected.pop('phonons')
    assert counts == expected
    assert Path(f'output/reference/isolated_atom/{symbol}_iso.pwi').exists()
    assert Path('output/reference/manifest.yaml').exists() and not list(tmp_path.glob('*.pwi'))
    for path in Path('output/reference').rglob('*.pwi'):
        k = kpoints(path)
        if kpts == 'gamma' or path.parent.name in ('isolated_atom', 'isomers', 'dimers'):
            assert k == 'gamma', path
        else:
            assert len(k) == 6 and min(k[:3]) >= 1 and k[3:] == [0, 0, 0], path


def test_missing_lattice_constants_skip_dependent_calculations(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.warns(UserWarning, match='a0_tentative'):
        manifest = d.write_inputs(config(a0_tentative=None), 'reference')
    assert set(n for n, e in manifest.items() if 'files' in e) == {'isolated_atom'}
    assert manifest['surfaces']['skipped'] == 'needs a0_relax, which is not set'
    with pytest.warns(UserWarning):
        manifest = d.write_inputs(config(a0_tentative=None), 'convergence')
    assert set(n for n, e in manifest.items() if 'files' in e) == {'isolated_atom'}


def test_isolated_atom_and_dimers_are_spin_polarized_with_smearing_divider(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = config(degauss_eV=0.2)
    cfg['reference']['isolated_atom']['smearing_divider'] = 100
    d.write_inputs(cfg, 'reference')
    iso = Path('output/reference/isolated_atom/Cu_iso.pwi').read_text()
    dimer = next(Path('output/reference/dimers').glob('*.pwi')).read_text()
    for text in (iso, dimer):
        assert 'nspin            = 2' in text and 'starting_magnetization(1) = 1.0' in text
    degauss = lambda t: float(t.split('degauss          = ')[1].split()[0])
    assert np.isclose(degauss(iso)*100, degauss(dimer))


def test_surfaces_fixed_layers_and_relax_suffix(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = config(a0_relax=3.6, kpts_per_conv=8)
    d.write_inputs(cfg, 'reference')
    text = Path('output/reference/surfaces/Cu_surf_111_2x2x7_relax.pwi').read_text()
    rows = [line.split() for line in text.split('ATOMIC_POSITIONS angstrom\n')[1].strip().splitlines()]
    z = [round(float(r[3]), 3) for r in rows]
    fixed_z = sorted({zi for zi, r in zip(z, rows) if r[4:] == ['0', '0', '0']})
    assert fixed_z == sorted(set(z))[2:5]  # the 3 central of 7 layers
    assert kpoints('output/reference/surfaces/Cu_surf_111_2x2x7_relax.pwi')[2] == 1
    cfg['reference']['surfaces']['relax'] = False
    d.write_inputs(cfg, 'reference')
    text = Path('output/reference/surfaces/Cu_surf_100_2x2x7.pwi').read_text()
    assert "calculation      = 'scf'" in text


def test_convergence_scans_use_yaml_parameters(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = config(kpts_per_conv=8, smearing='gaussian', mixing_beta=0.3)
    manifest = d.write_inputs(cfg, 'convergence')
    assert {n: len(e['files']) for n, e in manifest.items() if 'files' in e} == dict(ecutwfc=11, dual=4, kpts_smearing=42, isolated_atom=4)
    text = Path('output/convergence/ecutwfc/Cu_bulk_ecut_40.pwi').read_text()
    assert "smearing         = 'gaussian'" in text and 'mixing_beta      = 0.3' in text
    conv_thr = float(text.split('conv_thr         = ')[1].split()[0])
    assert np.isclose(conv_thr, cfg['econv_eV_peratom']/d.ry*4)  # scales with the 4 atoms
    a = read('output/convergence/kpts_smearing/Cu_bulk_kpts_6x6x6_smearing_0.5eV.pwi')
    d.write_inputs(cfg, 'convergence')  # same seed, same rattle
    b = read('output/convergence/kpts_smearing/Cu_bulk_kpts_6x6x6_smearing_0.5eV.pwi')
    assert np.allclose(a.positions, b.positions)


def test_unknown_keys_are_rejected(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = config()
    cfg['reference']['surfaces']['fixed_layer'] = 2
    with pytest.raises(ValueError, match='fixed_layer'):
        d.write_inputs(cfg, 'reference')
    with pytest.raises(ValueError, match='latticeconstant'):
        d.write_inputs(config(latticeconstant={'Cu': 3.6}), 'reference')
    assert not Path('output').exists()  # nothing written before the error


def test_required_keys_and_nspin_default(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = config()
    del cfg['vacuum']
    with pytest.raises(ValueError, match='vacuum'):
        d.write_inputs(cfg, 'reference')
    cfg = config()
    del cfg['convergence']['dual']['values']
    with pytest.raises(ValueError, match='convergence.dual'):
        d.write_inputs(cfg, 'convergence')
    cfg['convergence']['dual']['enabled'] = False
    assert d.write_inputs(cfg, 'convergence')['dual'] == {'skipped': 'disabled'}
    cfg = config(koffset=None)  # null is a valid (unshifted) value
    del cfg['reference']['isolated_atom']['nspin']
    d.write_inputs(cfg, 'reference')
    for path in ['isolated_atom/Cu_iso.pwi', 'bulk_relax/Cu_fcc_relax.pwi']:
        assert 'nspin            = 1' in Path('output/reference', path).read_text()


def test_cli(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    Path('p.yaml').write_text(yaml.safe_dump(config()))
    with pytest.warns(UserWarning):
        d.cli(['p.yaml', '--input_ref'])
    assert 'reference.surfaces: skipped' in capsys.readouterr().out
    with pytest.raises(SystemExit):
        d.cli(['p.yaml'])


def test_rescaled_mesh_stays_positive_and_rounds():
    assert d.kpts_equiv(100, 8, 3.572) == 1
    assert d.kpts_equiv(4, 8, 4, floor=False) == 8
    assert d.kpts_equiv(3, 8, 4, floor=False) == 11


def test_koffset_is_applied(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    d.write_inputs(config(kpts_per_conv=8, koffset=[1, 0, 1]), 'reference')
    assert kpoints('output/reference/bulk_relax/Cu_fcc_relax.pwi') == [8, 8, 8, 1, 0, 1]
