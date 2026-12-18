#code and functions to benchmark the performance of machine learning potentials
#with ASE + a series of codes. Some of this code (fcc bulk fit and surface energies)
#is a modified version of a code given to me by D. Alimonti @ unimi (Thank you!)
#a setup file example is in ./benchmark_setup.yaml
#author: gilberto.nardi@unimi.it

import yaml
import numpy as np
import sys
from pathlib import Path
from hashlib import sha256
from mlputils._outputs import output_path
import time

from ase import Atoms
from ase.units import kJ, fs
from ase.lattice.cubic import FaceCenteredCubic as fcc
from ase.build import fcc100,fcc111,fcc110, add_adsorbate
from ase.cluster import Icosahedron as ih, Octahedron as oh, Decahedron as dh
from ase.io import write, read
from ase.eos import EquationOfState as eos
from ase.optimize import LBFGS
from ase.md.langevin import Langevin
from ase.constraints import FixAtoms

#calculators are imported later on, depending on your chosen calc in the yaml setup file

#TODO
#add output folder
#try su stresses
#extend to more than one chemical specie

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, desc=""):
        return iterable


def eos_fcc_fit(symbol, calc, alat, E_iso_model=None, pmppercent=3.0, output_folder='./', unc_model=None):
    """
    Compute fcc bulk energy as a function of volume and fit the equation of state.
    A first tentative calculation around alat to find the calculator-predicted minimum
    is followed by a second, more precise one around alat +- pmpercent*alat/100.0 to
    fit more precisely bulk modulus and cohesive energy.

    Returns a dictionary with computed bulk properties (lattice constant, cohesive energy, bulk modulus)
    and writes a file with the V-E(V) curve ('eos.dat').
    With an uncertainty model (mlputils.uncertainty), also 'e0_std': std of the energy
    per atom of the fcc cell at a0 (the isolated-atom energy adds no uncertainty).
    """


    bulk_properties = dict({})
    if E_iso_model is None:
        #different potentials have different conventions (return or not the ab-initio isolated atom energy)
        iso_atom = Atoms([symbol],[[0.,0.,0.]], pbc=False)
        iso_atom.calc = calc
        iso_atom.center(vacuum=10.0) #needed for lammps 
        E_iso_model = get_isolated_atom_energy(calc, symbol)

    volumes, energies = [], []
    bounds = [alat-10*alat/100., alat+10*alat/100] # a tentative alats range. more precise calculation follows after a first rough estimate
    alats  = np.linspace(bounds[0] , bounds[1], 15)

    #compute energy over a range of latice constants around the putative minimum
    for a_lat in alats:
        atoms      = fcc(size=(1,1,1), latticeconstant=a_lat, symbol=symbol, pbc=(1,1,1))
        atoms.calc = calc
        poten    = atoms.get_potential_energy()
        vol      = atoms.get_volume()
        energies.append(poten)
        volumes.append(vol)

    #fit equation of state
    v0, e0, B = eos(volumes, energies, eos='murnaghan').fit()


    #recompute with better precision:
    volumes, energies = [], []
    alat_precise      = (v0/len(atoms)*4. )**(1.0 / 3.0)
    bounds            = [alat_precise - pmppercent*alat_precise/100., alat_precise+pmppercent*alat_precise/100.]
    alats             = np.linspace(bounds[0] , bounds[1], 20)

    for a_lat in alats:
        atoms      = fcc(size=(1,1,1), latticeconstant=a_lat, symbol=symbol, pbc=(1,1,1))
        atoms.calc = calc
        poten    = atoms.get_potential_energy()
        vol      = atoms.get_volume()
        energies.append(poten)
        volumes.append(vol)

    #fit equation of state
    v0, e0, B = eos(volumes,energies,eos='murnaghan').fit()

    B  = (B/kJ * 1.0e24)      #bulk modulus - eV/A**3 to GPa conversion
    a0 = (v0/len(atoms)*4. )**(1 / 3.0)  #lattice constant from the volume (normalize per conventional cells)
    e0 = e0/len(atoms) - E_iso_model    #potential energy per atom
    bulk_properties["fcc_bulk"]       = dict({})
    bulk_properties["fcc_bulk"]['B']  = float(B)
    bulk_properties["fcc_bulk"]['a0'] = float(a0)
    bulk_properties["fcc_bulk"]['e0'] = float(e0)
    if unc_model is not None:
        from mlputils.uncertainty import compute_unc_config
        cell = _bulk_cell(symbol, a0)
        bulk_properties["fcc_bulk"]['e0_std'] = compute_unc_config(unc_model, cell)["energy_std"] / len(cell)

    #write eos data
    with open(output_path(output_folder, 'eos.dat'),'w') as f:
        for a, e in zip(alats, energies):
            f.write(str(a)+" "+str(e/len(atoms))+" \n")

    return bulk_properties

def low_index_surfen(symbol, calc, lattice_constant, ecohesive=None, size=(1,1,8), vacuum=6.5, relax=True, relax_layers=2, fmax=1e-5, E_iso_model=None, output_folder='./', unc_model=None):
    """
    Compute surface energy of fcc low index surfaces (111) (110) (100).
    
    Parameters:
    symbol:
        Chemical symbol for the system
    calc:
        ase calculator to perform computations
    lattice_constant:
        lattice constant to create the slabs. Part of the system can be relaxed (see relax, relax_layers), while others are fixed to the
        value initialized according to this variable
    ecohesive:
        decide if you want to pass your precomputed cohesive energy. It is better to leave this to default None and let the function recompute it
        for a more stable estimation of surface energy wrt eg number of layers.
    size:
        size of the slab models (in atoms along x,y,z)
    vacuum:
        vacuum on each side of the slab, to match your reference DFT calculations
    relax:
        True (default) if the structure should be relaxed. Only the first relax_layers on each side are relaxed, the rest of the atoms are kept fixed.
    relax_layers:
        number of layers to be relaxed, starting on each side. The remaining ones will be fixed in place
    fmax:
        force tolerance for optimization. default to 1e-5 in ase units.
    unc_model:
        optional uncertainty model (mlputils.uncertainty). If given, adds 'gamma_std' (J/m^2),
        with the slab-bulk correlation included; the bulk reference is the fcc cell at lattice_constant.

    Returns a dictionary with the computed properties.
    """

    surface_properties = {}
    surfactories = {"fcc100": fcc100,
                     "fcc110": fcc110,
                     "fcc111": fcc111}
    
    if E_iso_model is None:
        E_iso_model = get_isolated_atom_energy(calc, symbol)

    if ecohesive is not None:
        e_bulk = E_iso_model + ecohesive
    
    else:
        e_bulk = E_iso_model + get_cohesive_energy_relax(calc, symbol, lattice_constant, relax, E_iso_model=E_iso_model, output_folder=output_folder)

    for surfact, surfname in zip(surfactories.values(), surfactories.keys()):

        #create structure
        surf = surfact(symbol=symbol, size=size, a = lattice_constant)
        surf.center(vacuum=vacuum, axis=2)

        #initialize calculator
        surf.calc = calc

        if relax:
            #fix deep bulk atoms
            layers_ids = surf.get_tags()
            min_id, max_id = 1, max(layers_ids)
            min_id_fix, max_id_fix = min_id + relax_layers, max_id - relax_layers
            mask = [True if (lay_id>=min_id_fix and lay_id<=max_id_fix) else False for lay_id in layers_ids ]
            c = FixAtoms(mask=mask)
            surf.set_constraint(c)

            #relax the structure(s)
            dyn = LBFGS(surf,logfile=output_path(output_folder, "bfgs.log"))
            dyn.run(fmax=fmax)

        #compute surface energy
        cell    = surf.get_cell()
        surface = np.linalg.norm(np.cross(cell[0],cell[1]))
        poten   = surf.get_potential_energy()
        surfen  = (poten - e_bulk*len(surf))/(2.*surface)*16.0218  #eV/A^2 -> J/m^2
        surface_properties[surfname]={"gamma":float(surfen), "slab_energy": float(poten)}
        if unc_model is not None:
            from mlputils.uncertainty import compute_unc_surf_energy
            bulk = _bulk_cell(symbol, lattice_constant)
            surface_properties[surfname]["gamma_std"] = compute_unc_surf_energy(unc_model, surf, bulk)*16.0218

    surface_properties['ecoh_for_surface_energy'] = e_bulk
    return surface_properties

def eos_fcc_large_test(symbol, calc, alat, pmppercent=100.):
    """
    Only computes and returns lattice constant vs energy for a FCC system. Can be used to look at performance over a wide range
    of lattice constants to look at what happens when you're far from the minimum
    (e.g. to check for ghost holes in your potential).
    computes energy for FCC over a range of lattice constants going from alat - pmpercent/2./100.*alat to alat + pmpercent*alat/100.
    """

    lattices, energies = [], []
    bounds = [alat-pmppercent*alat/100./2., alat+pmppercent*alat/100./2.]
    alats  = np.linspace(bounds[0] , bounds[1], 40)

    for alat in alats:
        atoms      = fcc(size=(1,1,1), latticeconstant=alat, symbol=symbol, pbc=(1,1,1))
        atoms.calc = calc
        poten    = atoms.get_potential_energy()
        vol      = atoms.get_volume()
        energies.append(poten)
        lattices.append((vol/len(atoms)*4. )**(1 / 3.0))

    return lattices, energies

def adsorbate_curve(symbol, calc, npoints=20, range=(1.,6.)):
    """
    Computes the energy and forces on a particle close to a 111 surface at different distances.
    The idea is to check for poorly sampled areas (e.g. far from the surface) where a potential
    might show unphysical behaviour (e.g. large ghost potential holes)
    
    :param symbol: chemical symbol
    :param calc: ASE calculator
    :param npoints: number of points to sample the range of atom-surface distances

    returns atom-surface distances and corresponding system energies
    """

    distances = np.linspace(range[0], range[1], npoints)
    energies  = []

    for d in distances:

        #create system: surface with adsorbate
        slab = fcc111(symbol, size = (4,4,7))
        add_adsorbate(slab, symbol, d, 'ontop')
        slab.center(vacuum=10.0, axis=2)

        #calculators and stuff
        slab.calc = calc
        energies.append( slab.get_potential_energy() )
    
    return distances, energies

def dimer_curve(symbol, calc, npoints=30, range=(1.,6.)):
    """
    Computes the energy and forces in a dimer molecule at different distances.
    The idea is to check for poorly sampled areas (e.g. large atoms separations) where a potential
    might show unphysical behaviour (e.g. large ghost potential holes)
    
    :param symbol: chemical symbol
    :param calc: ASE calculator
    :param npoints: number of points to sample the range of atom-atom distances

    returns atom-atom distances and corresponding system energies
    """

    distances = np.linspace(range[0], range[1], npoints)
    energies  = []

    for d in distances:
        dimer = Atoms(symbol+symbol, positions=[(0,0,0),(0,0,d)])
        dimer.center(vacuum=20.0) #large vacuum might help dimnishing lost atoms problems?
        dimer.calc   = calc
        energies.append( dimer.get_potential_energy() )

    return distances, energies

def get_isolated_atom_energy(calc, symbol, vacuum=10.0):
    """Compute the potential energy of a single isolated atom.

    Uses a non-periodic cell with ``vacuum`` A of padding on all sides.
    LAMMPS with ``keep_alive=True`` reuses the same instance, so call this
    *before* any bulk / slab calculations to avoid box-transition issues.
    """
    atom = Atoms([symbol], [[0., 0., 0.]], pbc=False)
    atom.calc = calc
    atom.center(vacuum=vacuum)
    return atom.get_potential_energy()


def get_cohesive_energy_relax(calc, symbol, lattice_constant, relax=True, fmax=1e-5, E_iso_model=None, output_folder='./'):
    """Compute cohesive energy per atom = E_bulk / N - E_iso.

    Builds an FCC unit cell at the given ``lattice_constant``,
    optionally relaxes it with LBFGS, and subtracts the isolated-atom energy.
    """
    if lattice_constant is None:
        raise ValueError("lattice_constant is required for get_cohesive_energy_relax")

    bulk = fcc(size=(1, 1, 1), latticeconstant=lattice_constant, symbol=symbol)
    bulk.calc = calc
    if relax:
        LBFGS(bulk, logfile=output_path(output_folder, "bfgs.log")).run(fmax=fmax)
    e_bulk_per_atom = bulk.get_potential_energy() / len(bulk)
    if E_iso_model is None:
        E_iso_model = get_isolated_atom_energy(calc, symbol)
    return e_bulk_per_atom - E_iso_model


def compute_test_errors(calc, test_set_files, E_iso_ref, E_iso_model, use_norm=True, err_method='mae', out_folder='./', tqdm_extra_string=""):

    """
    Compute mae/mav on a test set. NB: energies are per atom.

    calc: an ASE calculator
    test_set_files: a string with your xyzs test set configurations (and ab-initio data for energies, forces, stresses) or a list of test sets files, or a mapping of dataset names to ASE Atoms sequences
    E_iso_ref: reference isolated-atom energy (from DFT, removed from dft results)
    E_iso_model: model-predicted isolated-atom energy (removed from model predictions)
    use_norm: compute errors on norm of forces and stresses (invariant wrt rotations) VS on the single components (use_norm=False)

    returns a list of dicts with mae and mav of energy per atom, force, stress
    writes files for parity plots (dft vs predicted value for energy, forces, stresses) and an errors.dat file
    with errors per test set config to check if any configuration is contributing disproportionally to the MAEs
   """
    
    if err_method not in ('mae', 'rmse'):
        raise ValueError(f'error: method {err_method} not implemented.')
    
    # def error(difference, err_method):
    #     #experimental
    #     difference = np.array(difference)
    #     if err_method == 'mae':
    #         return np.abs(difference)
    #     elif err_method == 'rmse':
    #         return np.sqrt(difference**2)
    
    if type(test_set_files)==str:
        test_set_files = [test_set_files]

    results = []

    for test_set_file in test_set_files:

        if isinstance(test_set_files, dict):
            test_set = []
            for reference in test_set_files[test_set_file]:
                conf = reference.copy()
                conf.calc = reference.calc
                test_set.append(conf)
        else:
            test_set = read(test_set_file, index=':')

        e_at_err, f_err, s_err = 0., 0., 0.
        e_at_mav, f_mav, s_mav = 0., 0., 0.
        s_count = 0

        this_test = {}

        output_dir = Path(out_folder).expanduser()
        output_dir.mkdir(parents=True, exist_ok=True)
        output_name = Path(test_set_file).name
        # Distinguish datasets with the same filename from different directories.
        if sum(Path(name).name == output_name for name in test_set_files) > 1:
            suffix = sha256(str(test_set_file).encode()).hexdigest()[:12]
            output_name += '_' + suffix
        output_prefix = output_dir / ('_' + output_name + '_')

        with open(str(output_prefix) + 'errors.dat', 'w') as errors_file, \
             open(str(output_prefix) + 'e-parity.dat', 'w') as parity_e, \
             open(str(output_prefix) + 'f-parity.dat', 'w') as parity_f, \
             open(str(output_prefix) + 's-parity.dat', 'w') as parity_s:

            errors_file.write(f'# conf_id e_{err_method} e_mav f_{err_method} f_mav s_{err_method} s_mav\n')

            for itconf, conf in enumerate(tqdm(test_set, desc=f"{tqdm_extra_string} - computing model predictions and errors...")):

                #store dft values
                e_at_dft = conf.get_potential_energy()/float(len(conf)) - E_iso_ref
                f_dft    = conf.get_forces()
                #check stress
                stress_available = True
                try:
                    s_dft = conf.get_stress(voigt=False)
                except Exception:
                    stress_available = False

                #compute values with new calculator
                conf.calc = calc

                #store calc values
                e_at_model = conf.get_potential_energy()/float(len(conf)) - E_iso_model
                f_model    = conf.get_forces()
                # Check model stress
                if stress_available:
                    try:
                        s_model = conf.get_stress(voigt=False)
                    except Exception:
                        stress_available = False

                if not stress_available:
                    print(f"Warning: stresses not available for frame {itconf} in {test_set_file}. Skipping stress errors.")
                else:
                    s_count +=1

                #compute mavs (from reference data)
                e_at_mav += np.abs(e_at_dft)
                if use_norm:
                    f_dft_norms    = [np.linalg.norm(f) for f in f_dft]
                    f_model_norms  = [np.linalg.norm(f) for f in f_model]
                    f_mav         += np.average(f_dft_norms)
                    if stress_available:
                        s_dft_norm    = np.linalg.norm(s_dft)
                        s_model_norm  = np.linalg.norm(s_model)
                        s_mav        += s_dft_norm
                else: #components-wise
                    f_mav += np.average( np.ravel( np.abs(f_dft )))
                    if stress_available:
                        s_mav += np.average( np.ravel( np.abs(s_dft )))

                #compute error
                de = (e_at_dft-e_at_model)
                if err_method=='mae':
                    de = np.abs(de)
                elif err_method=='rmse':
                    de = de**2.
                e_at_err += de

                if use_norm:
                    f_dist_norms = [np.linalg.norm(f_d-f_f) for f_d, f_f in zip(f_dft, f_model)]

                    if err_method == 'mae':
                        pass
                    elif err_method == 'rmse':
                        f_dist_norms = [ forc**2. for forc in f_dist_norms]

                    f_err += np.average(f_dist_norms) #2-norm

                    if stress_available:
                        s_dist_norm  = np.linalg.norm( s_dft-s_model ) #Frobenius norm

                        if err_method == 'mae':
                            pass
                        elif err_method == 'rmse':
                            s_dist_norm = s_dist_norm **2.
                        
                        s_err += s_dist_norm
                
                else: #compontents-wise
                    f_dist = np.ravel( np.abs(f_dft - f_model) )

                    if err_method == 'mae':
                        pass
                    elif err_method == 'rmse':
                        f_dist = [forc**2 for forc in f_dist]

                    f_err += np.average( f_dist )

                    if stress_available:
                        s_dist = np.ravel( np.abs(s_dft - s_model) )

                        if err_method == 'mae':
                            pass
                        elif err_method == 'rmse':
                            s_dist = s_dist **2.                    

                        s_err += np.average( s_dist )

                #write to output
                if use_norm:
                    f_dft_print  = np.average(f_dft_norms)
                    f_dist_print = np.average(f_dist_norms)
                    if stress_available:
                        s_dft_print  = s_dft_norm
                        s_dist_print = s_dist_norm
                else:
                    f_dft_print  = np.average( np.ravel(f_dft) )
                    f_dist_print = np.average( np.ravel(f_dist) )
                    if stress_available:
                        s_dft_print  = np.average( np.ravel(s_dft) )
                        s_dist_print = np.average( np.ravel(s_dist) )

                errors_file.write(
                    f"{itconf} "
                    f"{np.abs(e_at_dft - e_at_model):.3g} "
                    f"{np.abs(e_at_dft):.3g} "
                    f"{f_dist_print:.3g} "
                    f"{f_dft_print:.3g} "
                )
                if stress_available:
                    errors_file.write(
                        f"{s_dist_print:.3g} "
                        f"{s_dft_print:.3g}"
                    )
                errors_file.write("\n")

                parity_e.write(f"{e_at_dft} {e_at_model}\n")

                if use_norm:
                    for fd, fm in zip(f_dft_norms, f_model_norms):
                        parity_f.write(f"{fd} {fm}\n")
                    if stress_available:
                        parity_s.write(f"{s_dft_norm} {s_model_norm}\n")
                else:
                    for fd, fm in zip(np.ravel(f_dft), np.ravel(f_model)):
                        parity_f.write(f"{fd} {fm}\n")
                    if stress_available:
                        for sd, sm in zip(np.ravel(s_dft), np.ravel(s_model)):
                            parity_s.write(f"{sd} {sm}\n")

        #normalize
        nconf = float(len(test_set))

        e_at_mav /= nconf
        f_mav    /= nconf
        if s_count > 0:
            s_mav /= s_count

        e_at_err  /= nconf
        f_err     /= nconf
        if s_count > 0:
            s_err /= s_count

        if err_method == 'rmse':
            e_at_err = np.sqrt(e_at_err)
            f_err    = np.sqrt(f_err)
            s_err    = np.sqrt(s_err)

        this_test[test_set_file] = {
            'energy_per_atom': {},
            'forces': {},
            'stress': {}
            }
        
        this_test[test_set_file]['energy_per_atom'][err_method] = float(e_at_err)
        this_test[test_set_file]['energy_per_atom']['mav'] = float(e_at_mav)
        this_test[test_set_file]['energy_per_atom']['ratio_x100'] = float(e_at_err/e_at_mav*100)

        this_test[test_set_file]['forces'][err_method] = float(f_err)
        this_test[test_set_file]['forces']['mav'] = float(f_mav)
        this_test[test_set_file]['forces']['ratio_x100'] = float(f_err/f_mav*100)

        if s_count > 0:
            this_test[test_set_file]['stress'][err_method] = float(s_err)
            this_test[test_set_file]['stress']['mav'] = float(s_mav)
            this_test[test_set_file]['stress']['ratio_x100'] = float(s_err/s_mav*100)
        else:
            this_test[test_set_file]['stress'] = None

        results.append(this_test)

    return results

def clusters_excess_energy(symbol, calc, alat, ecoh, max_size=800, ico=True, octa=True, deca=True, f_thresh=1e-7, E_iso_model=None, output_folder='./'):
    """
    Compute excess energy for a range of clusters sizes and structures.
    Can be thought of as some kind of "physical-style" evaluation (we more or less know
    what to expect).
    Can't be done parallel! So it's pretty slow. probably ok with gpus.

    directly writes to file the excess energy
    """

    icos = []
    octas = []
    decas = []

    geometries = []
    names = []

    #####################
    #generate structures#
    #####################

    if ico:
        ico_iter = 2
        curr_ico = ih(symbol, ico_iter, alat)
        while(len(curr_ico)<max_size):
            icos.append(curr_ico)
            ico_iter +=1
            curr_ico = ih(symbol, ico_iter, alat)
        names.append('ico')
        ico_sizes  = [len(ico) for ico in icos]
        geometries += [icos]
        print(f'Built {len(icos)} icos with up to {max(ico_sizes)} atoms') 

    if deca:
        deca_iter = 2
        curr_deca = dh(symbol, deca_iter, deca_iter, 0, alat)
        while(len(curr_deca)<max_size):
            decas.append(curr_deca)
            for i in [-1, 0, 1]:
                for j in range(2):
                    curr_deca = dh(symbol, deca_iter, deca_iter+i, j, alat)
                    if(len(curr_deca)<max_size):
                        decas.append(curr_deca)
            deca_iter +=1
            curr_deca = dh(symbol, deca_iter, deca_iter, 0, alat)
        names.append('deca')
        deca_sizes = [len(deca) for deca in decas]
        geometries += [decas]
        print(f'Built {len(decas)} decas with up to {max(deca_sizes)} atoms') 


    if octa:
        octa_iter = 3
        curr_octa = oh(symbol, octa_iter, 1, alat) #regular truncated octahedron: l = 2*cut+1 
        while(len(curr_octa)<max_size):
            octas.append(curr_octa)
            curr_octa = oh(symbol, octa_iter, int((octa_iter-1)/3), alat) #cuboctahedron: l = 3*cut + 1 (not always possible)
            if(len(curr_octa)<max_size):
                octas.append(curr_octa)
            octa_iter +=1
            curr_octa = oh(symbol, octa_iter, int((octa_iter-1)/2), alat)
        names.append('octa')
        octa_sizes  = [len(octa) for octa in octas]
        geometries += [octas]
        print(f'Built {len(octas)} octas with up to {max(octa_sizes)} atoms') 



#    print('Built structures:', len(icos), 'icos,', len(octas), 'octas,',len(decas),'decas')
#    print(f'Max ico  size: {max(ico_sizes)}')
#    print(f'Max octa size: {max(octa_sizes)}')
#    print(f'Max deca size: {max(deca_sizes)}')
    
#    geometries = [icos, octas, decas]
#    names = ['ico', 'octa', 'deca']

    #####################
    #Optimize structures#
    #####################

    if E_iso_model is None:
        E_iso_model = get_isolated_atom_energy(calc, symbol)

    for geom, name in zip(geometries, names):

        print('minimizing',name+'s')
        with open(output_path(output_folder, name+'-exc.dat'), 'w') as stream:
            for c in tqdm(geom, desc="warning - this won't be linear"):

                c.center(vacuum=6.5)
                c.calc = calc

                #relax the structure
                dyn = LBFGS(c, logfile=output_path(output_folder, "bfgs.log"))
                dyn.run(fmax=f_thresh)

                #compute excess energy
                N = len(c)
                pot_ene = c.get_potential_energy()
                excess = (pot_ene - N*(ecoh+E_iso_model))/(N**(2./3.))
                stream.write(f"{N} {pot_ene} {excess}\n")

    return

def MD_performance(atoms, calc, steps=1000, temperature_K=1000):
    """
    Run a few MD steps to compute the performance (katom step/s) (NB on one processor with ASE).
    leave calc=none if your atoms object already have a calculator attached to it.
    """

    atoms.calc = calc
    atoms.center(vacuum=6.5)
    dyn = Langevin(atoms, 0.5*fs, temperature_K=temperature_K, friction=1e-2)

    tic = time.time()
    dyn.run(steps)
    run_time = time.time()-tic
    
    print(f'finished running MD in {run_time/60.} minutes')

    return len(atoms)*steps/run_time

def perc_diff(reference, value):
    return (value-reference)/reference*100.

def predict_configs(calc, e_iso_ref, files_to_predict, symbol, ref_cohesive_energy=None, E_iso_model=None, lattice_constant=None, output_folder='./', unc_model=None):
    """
    use calc to predict on configurations read from files. Notice: only the last config from each file is read and used for testing prediction.
    Only comparing energies for now. returning a dictionary that can be appended to the produced benchmark file.
    dft_bulk_energy should be passed if one wants to compute percentage errors on the excess energy as well
    With an uncertainty model (mlputils.uncertainty), also 'energy_std' and 'excess_energy_std'
    (the latter with the config-bulk correlation included; bulk = fcc cell at lattice_constant).
    """
    if unc_model is not None:
        from mlputils.uncertainty import compute_unc_config, compute_unc_LC

    results = {}

    if E_iso_model is None:
        E_iso_model = get_isolated_atom_energy(calc, symbol)

    for f in files_to_predict:

        dict_key = Path(f).name
        results[dict_key] = {}
        atoms = read(f)
        
        ref_energy = float(atoms.get_potential_energy() - len(atoms)*e_iso_ref)
        # ref_forces = atoms.get_forces()
        # try:
        #     ref_stress = atoms.get_stress()
        # except:
        #     print(f'could not get reference stress for config in file {f}')

        atoms.calc = calc

        model_energy = float(atoms.get_potential_energy() - len(atoms)*E_iso_model)

        if ref_cohesive_energy is not None:
            if lattice_constant is None:
                raise ValueError("lattice_constant is required when ref_cohesive_energy is given")
            ecoh_model = get_cohesive_energy_relax(calc, symbol, lattice_constant, E_iso_model=E_iso_model, output_folder=output_folder)

            n = len(atoms)
            ref_ee   = ( ref_energy - ref_cohesive_energy*n )/(n**(2./3.))
            model_ee = ( model_energy - ecoh_model*n)/(n**(2./3.))
            diff_ee  = perc_diff(ref_ee, model_ee)

        difference = perc_diff(ref_energy, model_energy)
        results[dict_key]['energy'] = model_energy
        results[dict_key]['ref_energy'] = float(ref_energy)
        results[dict_key]['perc_diff'] = difference
        results[dict_key]['energy_per_atom_error'] = (model_energy-ref_energy)/len(atoms)
    
        if ref_cohesive_energy is not None:
            results[dict_key]['excess_energy'] = float(model_ee)
            results[dict_key]['ref_excess_energy'] = float(ref_ee)
            results[dict_key]['perc_dif_ee']   = float(diff_ee)

        if unc_model is not None:
            results[dict_key]['energy_std'] = compute_unc_config(unc_model, atoms)["energy_std"]
            if ref_cohesive_energy is not None:
                bulk = _bulk_cell(symbol, lattice_constant)
                coeffs = [1/n**(2./3.), -n/len(bulk)/n**(2./3.)]  #(E - n*E_bulk/N_bulk)/n^(2/3)
                results[dict_key]['excess_energy_std'] = compute_unc_LC(unc_model, [atoms, bulk], coeffs)

    return results


def make_energy_differences_matrix(calc, e_iso_ref, dataset, E_iso_model=None):

    configs = read(dataset, index=':')

    ref_energies   = np.zeros(len(configs))
    model_energies = np.zeros(len(configs))

    if E_iso_model is None:
        symbol = configs[0].get_chemical_symbols()[0]
        E_iso_model = get_isolated_atom_energy(calc, symbol)

    for i, atoms in enumerate(configs):
        
        ref_energies[i] = float(atoms.get_potential_energy() - len(atoms)*e_iso_ref)
        
        atoms.calc = calc

        model_energies[i] = float(atoms.get_potential_energy() - len(atoms)*E_iso_model)

    # Pairwise differences
    ref_diff = ref_energies[:, None] - ref_energies[None, :]

    model_diff = model_energies[:, None] - model_energies[None, :]

    # Difference between the two matrices
    diff_error = ref_diff - model_diff

    return diff_error, ref_diff, model_diff


def energy_levels_crossings(file, calc, symbol, alat, cohesive_energy, E_iso=None, fictitious_temperature=None, k_B = 8.617333262e-5, use_excess_energy=True):
    """
    Compare energy ordering of isomers between reference data and calculator.

    For each isomer in the file, the reference energy is read and the
    calculator energy is computed.  The number of "crossings" (inversions)
    between the reference ordering and the calculator ordering is returned.

    By default, unnormalized excess energies are used:
        excess_energy = (E_total - N * cohesive_energy) / N^(2/3)
    where the DFT reference uses the provided cohesive_energy and the
    calculator's cohesive energy is computed by relaxing a bulk FCC crystal.
    This removes the trivial N-dependent energy offset and compares
    structural energy differences. Set use_excess_energy=False to compare
    raw total energies instead.

    Parameters
    ----------
    file : str
        Path to a file containing isomers (readable by ase.io.read).
    calc : ASE calculator
        Calculator used to compute the energy of each isomer.
    symbol : str
        Chemical symbol (e.g. 'Cu'). Used to compute the calculator's
        cohesive energy from a relaxed bulk FCC crystal.
    alat : float
        Approximate lattice constant in Angstrom. Used to build the
        bulk FCC structure for the calculator's cohesive energy.
    cohesive_energy : float
        DFT cohesive energy per atom (in eV) of the bulk phase.
    E_iso : float or None
        if your dft/reference data has an isolated atom energy term, pass this value as E_iso
        to have it removed from the total energy when computing excess energy or total energies.
    fictitious_temperature : float or None
        Optional fictitious temperature for Boltzmann-weighted
        comparisons via KL divergence (requires pysnow).
    k_B : float, default to Boltzmann constant in eV/K
        boltzmann constant to compute the boltzmann distribution. It is defaulted to
        eV/K but can be modified according to your needs.
    use_excess_energy : bool, default True
        If True, compute excess energies (E - N*cohesive_energy) for both
        reference and calculator before comparing orderings.

    Returns
    -------
    np.array
        reference energies (or excess energies if use_excess_energy=True)
    np.array
        calculator energies (or excess energies if use_excess_energy=True)
    int
        Number of inversions (line crossings) between the two orderings.
    float or None
        KL divergence between Boltzmann-weighted distributions at
        temperature T, or None if fictitious_temperature is not given.
    """
    if use_excess_energy:
        iso_atom = Atoms([symbol], [[0., 0., 0.]], pbc=False)
        iso_atom.calc = calc
        iso_atom.center(vacuum=10.0)
        e_iso_model = iso_atom.get_potential_energy()

        bulkfcc = fcc(symbol, latticeconstant=alat, pbc=(1, 1, 1))
        bulkfcc.calc = calc
        dyn = LBFGS(bulkfcc, logfile="bfgs.log")
        dyn.run(fmax=1e-5)
        ecoh_model = bulkfcc.get_potential_energy() / len(bulkfcc) - e_iso_model

    isomers = read(file, index=':')

    ref_energies = []
    calc_energies = []

    for atoms in isomers:
        ref_e = atoms.get_potential_energy()
        if E_iso is not None:
            ref_e -= E_iso*len(atoms)

        atoms.calc = calc
        calc_e = atoms.get_potential_energy()

        if use_excess_energy:
            n = len(atoms)
            surf_term = n**(2./3.)
            ref_e = ( ref_e - n * cohesive_energy ) / surf_term
            calc_e = ( calc_e - n * ecoh_model ) / surf_term

        ref_energies.append(ref_e)
        calc_energies.append(calc_e)

    pairs = list(zip(ref_energies, calc_energies))
    pairs.sort(key=lambda x: x[0])

    sorted_calc = [p[1] for p in pairs]

    inversions = 0
    n = len(sorted_calc)
    for i in range(n):
        for j in range(i + 1, n):
            if sorted_calc[i] > sorted_calc[j]:
                inversions += 1

    if fictitious_temperature is not None:
        from snow.descriptors.utils import kl_div

        beta = 1.0 / (k_B * fictitious_temperature)

        ref_arr = np.array(ref_energies)
        calc_arr = np.array(calc_energies)

        ref_probs = np.exp(-beta * (ref_arr - ref_arr.min()))
        ref_probs /= ref_probs.sum()

        calc_probs = np.exp(-beta * (calc_arr - calc_arr.min()))
        calc_probs /= calc_probs.sum()

        kl = kl_div(ref_probs, calc_probs)
        return np.array(ref_energies, dtype=float), np.array(calc_energies, dtype=float), inversions, kl
    else:
        return np.array(ref_energies, dtype=float), np.array(calc_energies, dtype=float), inversions


def compute_phonons(calc,
                    displacement_distance=0.02,
                    phonon_file_in=None, 
                    ase_crystal=None, #primitive cell! atoms object
                    out_file_phonon_name='phonon_mlp.yaml', 
                    out_file_bands_name='bands_mlp.yaml',
                    **argv):
    """
    create a phonopy object by either reading it from file or generating it from zero.
    Then, use the provided calculator to compute phonons. the phonon object and the bands are written to the provided output files"""

    if phonon_file_in is None and ase_crystal is None:
        print('will generate the ase crystal starting from scratch, using the argv arguments')

    from phonopy import Phonopy, load
    from phonopy.structure.atoms import PhonopyAtoms


    if phonon_file_in is not None:
        phonon = load(phonon_file_in)

    elif ase_crystal is not None:
        phcell = PhonopyAtoms(cell=ase_crystal.get_cell(), positions=ase_crystal.get_positions(), numbers=ase_crystal.get_atomic_numbers())
        phonon = Phonopy(phcell, supercell_matrix=np.eye(3)*4)

    else:
        raise ValueError('generating our own phonon file is not implemented yet.')
    
    phonon.generate_displacements(distance = displacement_distance)
    forces = []

    for i, supercell in enumerate(phonon.supercells_with_displacements):
        atoms = Atoms(cell=supercell.cell, numbers=supercell.numbers, positions=supercell.positions, pbc=True) #ase atoms
        atoms.calc = calc
        forces.append(atoms.get_forces()) #computes forces along the way

    phonon.forces = forces
    phonon.produce_force_constants()
    phonon.save(out_file_phonon_name, settings={"force_constants": True})
    phonon.auto_band_structure(write_yaml=True, filename=out_file_bands_name) #to plot: phonopy-bandplot bands.yaml

    return

def get_calc(config):

    calc_style = config.get("calculator")
    model_file = config.get("model_file")

    if calc_style == "flare_lammps":
        from lammps import lammps as lmp
        from ase.calculators.lammpslib import LAMMPSlib #ideally, for all potentials, in fact, use direct calculators
        #lammps+flare commands
        cmds= ["pair_style flare",
            "pair_coeff * * "+model_file]
        #a common calculator for the entire program - some things don't work otherwise
        calc = LAMMPSlib(lmpcmds=cmds, log_file=output_path(config.get("output_folder", "./"), "test.log"), keep_alive=True)
    
    elif calc_style == "flare":
        #sparse GP from the model JSON (slower than flare_lammps, but gives uncertainties)
        from flare.bffs.sgp.calculator import SGP_Calculator
        calc, kernels = SGP_Calculator.from_file(model_file)
        calc.kernels = kernels                  #the C++ kernels must stay alive with the calc
        calc.gp_model.variance_type = "local"   #cheapest variance computed with each prediction

    elif calc_style == "mace":
        from mace.calculators import MACECalculator
        calc = MACECalculator(model_path=model_file, device='cpu') #hard-coded device for now
    
    elif calc_style == "mace_mp":
        from mace.calculators import mace_mp
        calc = mace_mp()

    elif calc_style == "nequip":
        raise NotImplementedError("nequip calculator not implemented yet")
    
    else:
        raise ValueError(calc_style+" is not a known calc type")
    
    return calc


def get_unc_model(config, calc):
    """Uncertainty backend (see mlputils.uncertainty) or None.
    On by default for calculator "flare"; turn off with compute_uncertainty: False."""
    if config.get("calculator") != "flare" or not config.get("compute_uncertainty", True):
        return None
    from mlputils.uncertainty import FlareUncertainty
    return FlareUncertainty(calc, calc.kernels)


def _bulk_cell(symbol, lattice_constant):
    """Conventional fcc cell, as used for the model's bulk energy."""
    return fcc(size=(1, 1, 1), latticeconstant=lattice_constant, symbol=symbol, pbc=(1, 1, 1))


def main(config_file):

    #load config.yml settings 
    with open(config_file,'r') as f:
        setup = yaml.safe_load(f)
    
    output_folder = setup.get('output_folder', './')

    #get ab-initio data and physical system data
    #chemical symbol - single specie only (for now)
    symbol = setup['symbol']

    #dft references - can we also get it from the potential?
    E_iso_ref = setup['E_iso']

    a_ref = setup['fcc_lattice_constant']
    e_ref = setup['cohesive_energy']
    B_ref = setup['Bulk_modulus']

    dft111 = setup['111_surface_energy']
    dft110 = setup['110_surface_energy']
    dft100 = setup['100_surface_energy']

    test_set_files=setup.get('test_set_file', None)

    phonon_ref_file = setup.get('phonon_file', None)

    #two optional longer tests
    compute_performance   = setup.get('compute_performance', False)
    compute_excess_energy = setup.get('compute_exces_energy', False)

    #init calculator
    calc = get_calc(setup)
    unc_model = get_unc_model(setup, calc)  #None unless calculator is flare

    #error metric
    err_method = setup.get('err_method', 'mae') #default to mae

    #compute isolated-atom energy on a fresh calculator before any bulk/slab
    #work pollutes the LAMMPS instance (avoids "Lost atoms via change_box" errors)
    E_iso_model = get_isolated_atom_energy(calc, symbol)

    #compute bulk&surface values
    print('computing dft properties')
    bulk_properties = eos_fcc_fit(symbol, calc, a_ref, E_iso_model=E_iso_model, output_folder=output_folder, unc_model=unc_model)
    surf_properties = low_index_surfen(symbol, calc, bulk_properties['fcc_bulk']['a0'], E_iso_model=E_iso_model, output_folder=output_folder, unc_model=unc_model)
    properties = {**surf_properties, **bulk_properties}

    #compare with known dft values, compute and store percentage errors
    a_p = perc_diff(a_ref, properties['fcc_bulk']['a0'])
    e_p = perc_diff(e_ref, properties['fcc_bulk']['e0'])
    B_p = perc_diff(B_ref, properties['fcc_bulk']['B'])
    g1_p = perc_diff(dft111, properties['fcc111']['gamma'])
    g2_p = perc_diff(dft110, properties['fcc110']['gamma'])
    g3_p = perc_diff(dft100, properties['fcc100']['gamma'])

    properties['fcc_bulk']['a0_rel_error'] = a_p
    properties['fcc_bulk']['e0_rel_error'] = e_p
    properties['fcc_bulk']['B_rel_error']  = B_p
    properties['fcc111']['rel_error'] = g1_p
    properties['fcc110']['rel_error'] = g2_p
    properties['fcc100']['rel_error'] = g3_p       

    #phonons
    if phonon_ref_file is not None:
        compute_phonons(calc, phonon_file_in=phonon_ref_file, out_file_phonon_name=output_path(output_folder, 'phonon_mlp.yaml'), out_file_bands_name=output_path(output_folder, 'bands_mlp.yaml'))

    #MAE, MAV on test set
    if test_set_files is not None:
        print('computing test set errors')

        results = compute_test_errors(calc, test_set_files, E_iso_ref, E_iso_model, err_method=err_method, out_folder=output_folder)

        for dic in results:
            properties.update(dic)

    #try computing special configurations (if present)
    files_to_predict_on = setup.get('special_configs',[])
    files_to_predict_folder = setup.get('special_configs_folder','./')
    files_to_predict_full = [files_to_predict_folder+file for file in files_to_predict_on]
    if files_to_predict_on:
        results = predict_configs(calc, E_iso_ref, files_to_predict_full, symbol, ref_cohesive_energy=e_ref, E_iso_model=E_iso_model, lattice_constant=a_ref, output_folder=output_folder, unc_model=unc_model)
        properties['special_configs'] = {}
        properties['special_configs'].update(results)

    #COMPUTE MD Computational PERFORMANCE
    if compute_performance:
        print('computing performance')
        ico = ih(symbol, 4, a_ref)
        properties["performance_atom_step_s"] = MD_performance(ico, calc, steps=500)

    # print(yaml.dump(properties, sort_keys=False, default_flow_style=False, indent=4))

    # # fresh calculator for small-system calculations (dimer, adsorbate, EOS sweep)
    # # avoids "Lost atoms via change_box" from stale LAMMPS state left by bulk/slab runs
    # calc = get_calc(setup)

    # #ADSORBATE/DIMER: CHECK FOR INSTABILITIES
    # d, e = dimer_curve(symbol,calc)
    # with open('dimer_curve.dat','w') as f:
    #     for dd, ee in zip(d, e):
    #         f.write(str(dd)+' '+str(ee)+'\n')

    # d, e = eos_fcc_large_test(symbol, calc, properties['fcc_bulk']['a0'])
    # with open('large_eos_curve.dat','w') as f:
    #     for dd, ee in zip(d, e):
    #         f.write(str(dd)+' '+str(ee)+'\n')

    # print('computing distant atom curves')
    # d, e = adsorbate_curve(symbol,calc)
    # with open('adsorbate_curve.dat','w') as f:
    #     for dd, ee in zip(d, e):
    #         f.write(str(dd)+' '+str(ee)+'\n')



    #EXCESS ENERGIES
    if compute_excess_energy:
        print('computing excess energies')
        clusters_excess_energy(symbol,calc, properties['fcc_bulk']['a0'], properties['fcc_bulk']['e0'], max_size=500, output_folder=output_folder)

    #save to file
    with open(output_path(output_folder, setup["calculator"]+"_benchmark.yaml"),'w') as f:
        yaml.dump(properties, f)


def cli():
    if len(sys.argv) < 2:
        print('usage:', sys.argv[0], ' <setup_file>')
        sys.exit(1)
    main(sys.argv[1])
    print("Done.")


if __name__ == '__main__':
    cli()
