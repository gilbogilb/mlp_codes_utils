#some code by davide alimonti (thanks!)
#extensions: #add stress in ase2flare?
#add stress error
#take care with randomness - here, np.random is used, should set the seed in np as well;

import numpy as np
from scipy.optimize import minimize
from scipy.special import huber

import sys
import yaml
from datetime import datetime
from mlputils._outputs import output_path, in_output_folder

from ase.io import write

from mlputils.makesets import make_sets
from mlputils.benchmark import compute_test_errors, get_isolated_atom_energy

from flare.atoms import FLARE_Atoms
from flare.scripts.otf_train import get_sgp_calc

DATEFORMAT = "%d/%m/%Y %H:%M:%S"


def log_errors(errors, file_maes_e, file_maes_f, step):
    #only one test set here
    metrics = next(iter(errors[0].values()))
    str_e = f"{step}\t{metrics['energy_per_atom']['mae']}\n"
    str_f = f"{step}\t{metrics['forces']['mae']}\n"
    file_maes_e.write(str_e)
    file_maes_f.write(str_f)
    file_maes_e.flush()
    file_maes_f.flush()

    return

def compute_negative_likelihood_grad_stable(
    hyperparameters, sparse_gp, precomputed=False):
    """
    Compute the negative log likelihood and gradient with respect to the
    hyperparameters.
    """

    assert len(hyperparameters) == len(sparse_gp.hyperparameters)

    sparse_gp.set_hyperparameters(hyperparameters)

    negative_likelihood = -sparse_gp.compute_likelihood_gradient_stable(precomputed)
    negative_likelihood_gradient = -sparse_gp.likelihood_gradient

    return negative_likelihood, negative_likelihood_gradient

class _NonFiniteLoss(Exception):
    """Raised when the hyperparameter loss or its gradient is not finite."""


def optimize_hyps(gp_model,
                opt_method,
                minhyps,
                maxhyps,
                max_iterations,
                gtol,
                loss_function_config):

    """
    Finds optimal hyperparameters for the gp_model, using its current hyps as starting guess.
    If the found hyps are outside the defined minhyps,maxhyps, it will return rollback=True - signalling a failure,
    otherwise it will return rollback=False and set new hyps to the model. Rollback preserves training
    structures and sparse environments, and rebuilds matrices at the restored hyps.
    Bounds retain the existing strict minhyps < abs(hyps) < maxhyps convention.

    Returns (rollback, neglik):
      neglik is the negative log marginal likelihood at the hyperparameters
      finally stored in the model.  Only the negative_likelihood loss evaluates
      it, so neglik is None for the huber loss and the caller must compute the
      likelihood itself if it needs to log it.
    """
    rollback = False
    neglik = None

    old_hyps = np.array(gp_model.hyperparameters, copy=True)
    initial_guess = old_hyps.copy()
    if loss_function_config["name"] == "negative_likelihood":
        loss_function = compute_negative_likelihood_grad_stable
        arguments = (gp_model, True)
        gp_model.precompute_KnK()
        jac = True
    elif loss_function_config["name"] == "huber" :
        loss_function = huber_loss
        arguments = (gp_model,loss_function_config["weights"])
        jac = "2-points"

    # Never hand non-finite hyperparameters to the C++ SparseGP (that
    # segfaults), and stop as soon as the loss or its gradient is not finite:
    # the optimization is then treated as failed and rolled back below.
    def guarded_loss(hyps, *args):
        if not np.all(np.isfinite(hyps)):
            raise _NonFiniteLoss
        out = loss_function(hyps, *args)
        values = out if isinstance(out, tuple) else (out,)
        if not all(np.all(np.isfinite(v)) for v in values):
            raise _NonFiniteLoss
        return out

    try:
        optimization_result = minimize(
                    guarded_loss,
                    initial_guess,
                    arguments,
                    method=opt_method,
                    jac=jac,
                    options={
                        "gtol": gtol ,
                        "maxiter": max_iterations,
                        "eps" : np.array([1e-3,1e-4,1e-4,1e-5])
                    }
                )
        candidate = np.abs(optimization_result.x)
    except _NonFiniteLoss:
        print("optimization produced a non-finite loss or gradient; rolling back.")
        candidate = np.full_like(initial_guess, np.nan)

    # Assign likelihood gradient, if it didn't explode
    if np.all(np.isfinite(candidate)) and np.all(candidate < maxhyps) and np.all(candidate > minhyps):
        # Optimization succedeed, so set new hyps
        gp_model.set_hyperparameters(candidate)
        gp_model.update_matrices_QR()
        if loss_function_config["name"] == "negative_likelihood":
            gp_model.likelihood_gradient = -optimization_result.jac
            gp_model.log_marginal_likelihood = -optimization_result.fun
            neglik = optimization_result.fun
    else:
        # Optimization failed. Flag this, and reset old hyps.
        gp_model.set_hyperparameters(old_hyps)
        gp_model.update_matrices_QR()
        if loss_function_config["name"] == "negative_likelihood":
            neglik, gradient = compute_negative_likelihood_grad_stable(
                old_hyps, gp_model, precomputed=False
            )
            gp_model.likelihood_gradient = -gradient
            gp_model.log_marginal_likelihood = -neglik

        rollback = True


    return rollback, neglik

def huber_loss(hyperparameters,gp_model,weights):
    """
    Compute huber loss of the model on its training set given some hyperparameters
    Losses on energies,forces and stresses are then multiplied by weights
    """

    # Residuals on energies,forces and stresses
    # Initialize empty arrays

    delta_e = 0.05
    delta_f = 0.05
    delta_s = 0.001

    omega_e,omega_f , omega_s = weights

    e_residuals = np.empty(0)
    f_residuals = np.empty(0)
    s_residuals = np.empty(0)
    gp_model.set_hyperparameters(hyperparameters)
    gp_model.update_matrices_QR()

    n_forces = 0
    n_structs = len(gp_model.training_structures)

    for train_struct in gp_model.training_structures:
        nat = len(train_struct.species)
        n_forces += nat*3
        gp_model.predict_local_uncertainties(train_struct)
        prediction = train_struct.mean_efs
        e_residuals = np.hstack((e_residuals,(train_struct.energy - prediction[0])/nat))
        f_residuals = np.hstack((f_residuals,(train_struct.forces - prediction[1:-6])))
        #s_residuals = np.hstack((s_residuals,(train_struct.stress - prediction[-6:])))

    e_loss = huber(delta_e, e_residuals).sum()
    f_loss = huber(delta_f, f_residuals).sum()
    #s_loss = huber(delta_s, s_residuals)


    loss = omega_e * e_loss / n_structs + omega_f * f_loss / n_forces # + omega_s * s_loss / n_structs*6
    hyps_lasso = 1.
    omega_h = 1e-7
    for hyp in hyperparameters[1:3]:
        print(hyp)
        hyps_lasso *= 1/abs(hyp)
    print(hyps_lasso)
    loss += omega_h * hyps_lasso
    print(loss)

    return loss

def get_dft_data(conf):
    """"
    get data in the right format for flare training from an ase atoms object
    """

    #get DFT data in the proper format
    dft_energy = conf.get_potential_energy()
    dft_forces = conf.get_forces()
    try:
        dft_stress = conf.get_stress()
    except Exception as e:
        print(f'Could not get stresses from this config: {e}')
        dft_stress = None

    # Convert ASE stress (xx, yy, zz, yz, xz, xy) to FLARE stress
    # (xx, xy, xz, yy, yz, zz).
    flare_stress = None
    if dft_stress is not None:
        flare_stress = -np.array(
            [
                dft_stress[0],
                dft_stress[5],
                dft_stress[4],
                dft_stress[1],
                dft_stress[3],
                dft_stress[2],
            ]
        )

    return dft_energy, dft_forces, flare_stress

def init_log(output_folder, files_prefix, train_set, test_set):

    file_log    = open(output_path(output_folder, f"training_{files_prefix}.log"),'w')
    file_hyps   = open(output_path(output_folder, f"hyps_{files_prefix}.dat"),'w')
    file_lik    = open(output_path(output_folder, f"lik_{files_prefix}.dat"),'w')
    file_maes_e = open(output_path(output_folder, f"e_maes_{files_prefix}.dat"),'w')
    file_maes_f = open(output_path(output_folder, f"f_maes_{files_prefix}.dat"),'w')

    #log initial stuff
    file_log.write("You are running Offline Learner version 14-112-2026\n")
    file_log.write("Author : G. Nardi, nanoMLMS @ University of Milan\n")

    now = datetime.now()

    file_log.write(f"Execution started at {now.strftime(DATEFORMAT)}\n")
    file_log.write(" * * * * * * * \n")

    file_log.write("DATASET DETAILS\n")
    file_log.write(f'train set has {len(train_set)} files.\n')
    file_log.write(f'test set has {len(test_set)} files.\n')

    print(f"Running with files_prefix {files_prefix}")
    file_maes_e.write("# Begin here\n")
    file_maes_f.write("# Begin here\n")

    return file_log, file_hyps, file_lik, file_maes_e, file_maes_f

def train_offline(config, train_set, test_set):


    if "seed" in config:
        np.random.seed(config["seed"])

    #initialize variables and objects

    rollback_mode = config.get("when_rollback", "accept")
    if rollback_mode not in ("accept", "discard"):
        raise ValueError("when_rollback must be 'accept' or 'discard'")

    #use function from flare package
    #set stress_training in the config file, eventually
    flare_calc, kernels = get_sgp_calc(config["flare_calc"])
    #returns a flare ASE calculator and the kernels

    optimize_every = config.get("optimize_every", 1)
    min_optimize   = config["min_optimize"]
    max_optimize   = config["max_optimize"]

    call_threshold = config["call_threshold"]
    add_threshold  = config["add_threshold"]

    nr_initial_envs   = config.get("nr_initial_envs", None)         #can be None if percentage_initial_envs is set
    perc_initial_envs = config.get("percentage_initial_envs", None) #one of the two has to be set

    compute_errors_every = config.get('compute_errors_every', 0) #0 means do not compute them

    iso_energies = config["flare_calc"]["single_atom_energies"] #for convenience. A list with all the single-atom energies for the species in the system

    files_prefix = config.get("files_prefix", 'flare_')
    output_folder = config.get("output_folder", "./")

    oracle_calls = 1
    # For discard mode: keep a replayable record of accepted additions so we
    # can rebuild a clean GP without relying on C++ object snapshotting.
    accepted_additions = []  # list of dicts: {conf, forces, energy, stress, indices}
    rejected_additions = []

    file_log, file_hyps, file_lik, file_maes_e, file_maes_f = init_log(output_folder, files_prefix, train_set, test_set)
    # Cache the model-predicted isolated-atom energy the first time test errors
    # are actually computed (FLARE cannot predict it before the GP has data).
    E_iso_model = None

    #start training
    file_log.write('Training starts...')
    print("Training...")
    

    ######
    #main loop
    ######

    print(f'{len(train_set)} training configurations, {len(test_set)} testing configurations')
    #for conf in tqdm(train_set):
    for i, conf in enumerate(train_set):
        file_log.write(f"   - Frame nr {i} \n")

        flare_conf      = FLARE_Atoms.from_ase_atoms(conf, copy_calc_results=True)#FLARE_Atoms.from_ase_atoms(conf)#ase2flare(struct, species_code, isolated_energies) #or FLARE_Atoms.from_ase_atoms()?
        flare_conf.calc = flare_calc
        sgp = flare_calc.gp_model#.sparse_gp

        energy, forces, stress = get_dft_data(conf)

        #initial step
        if i==0:
        
            #choose at random the indices for sgp initialization
            #currently perc_initial_envs overwrites nr_initial_envs
            if perc_initial_envs is not None:
                nr_initial_envs = int(len(conf)*perc_initial_envs)
            elif nr_initial_envs is None:
                print('specify either nr_initial_envs or percentage_initial_envs to start the gp model.')
                sys.exit(0)


            indices = np.random.choice(len(conf), nr_initial_envs, replace=False)
            sgp.update_db(flare_conf, forces=forces, energy=energy, stress=stress, custom_range=indices)
    
            #log / store info
            conf.info["sparse_set"] = np.array(indices)
            accepted_additions.append({
                "conf": conf, "forces": forces, "energy": energy, "stress": stress,
                "indices": np.array(indices, copy=True),
            })
            file_log.write('initialized gp with random environments: atoms' + np.array2string(indices) + '\n')
            file_log.flush()

            continue

        else:

            #compute uncertainties
            flare_conf.calc.calculate(atoms=flare_conf, properties='stds')
            stds = flare_conf.calc.results.get("stds")
            if stds is None:
                file_log.write(f"Warning: no uncertainties returned for frame {i}\n")
                continue

            # Reduce 2D (nat, 3) to 1D (nat,): max per atom. FLARE returns
            # negative stds to flag negative (numerically broken) variances;
            # like FLARE's own OTF, those never trigger a call, and trigger
            # and selection use the same signed values, so a call always adds
            # at least one environment.
            stds_per_atom = np.nanmax(np.asarray(stds), axis=1)
            n_negative = int(np.sum(stds_per_atom < 0))
            if n_negative:
                file_log.write(f"Warning: {n_negative} negative variances in frame {i}\n")

            if np.max(stds_per_atom) > call_threshold:
                oracle_calls +=1

                #get high uncertainty configs
                indices = np.flatnonzero(stds_per_atom > add_threshold)
                # In discard mode we can rebuild from the accepted-additions
                # record, so no C++ GP snapshot is needed (and keeping two live
                # SparseGP C++ objects around can segfault in FLARE).
                sgp.update_db(flare_conf, forces=forces, energy=energy, stress=stress, custom_range=indices) #different from davide, but as in flare-otf. Could it be differnt for the full set?
                conf.info["sparse_set"] = np.array(indices)

                #log
                file_log.write("Added environments: \n" + np.array2string(indices) + '\nUncertainties: \n' + np.array2string(stds_per_atom[indices]) +'\n')

                #should we optimize?
                # neglik is computed during optimization and reused for the
                # learning-curve log. Only recompute it when optimization was
                # skipped or when the Huber loss was used (which does not
                # evaluate the likelihood).
                neglik = None
                if oracle_calls > min_optimize and oracle_calls < max_optimize and oracle_calls%optimize_every == 0:

                    file_log.write(f"optimizing call #{oracle_calls}...")
                    print('optimizing hyperparameters...')
                    #train hyperparameters
                    rollback, neglik = optimize_hyps(sgp.sparse_gp, **config["optimizer_options"])

                    if rollback:
                        if rollback_mode == "discard":
                            # Reset the C++ sparse GP in place and replay only the
                            # additions accepted before this frame.  Rebinding the
                            # whole SGP_Calculator/SGP_Wrapper makes later FLARE
                            # uncertainty predictions segfault; replacing just the
                            # sparse_gp on the existing wrapper avoids that.
                            from flare.bffs.sgp._C_flare import SparseGP
                            old_hyps = np.array(sgp.sparse_gp.hyperparameters, copy=True)
                            old_jitter = sgp.sparse_gp.Kuu_jitter
                            kernels = sgp.sparse_gp.kernels
                            sgp.sparse_gp = SparseGP(kernels, *old_hyps[-3:])
                            sgp.sparse_gp.Kuu_jitter = old_jitter
                            # The wrapper keeps one entry per training structure
                            # in these lists; update_db appends to them again below.
                            sgp.atom_indices = []
                            sgp.rel_efs_noise = []
                            for rec in accepted_additions:
                                sgp.update_db(
                                    FLARE_Atoms.from_ase_atoms(rec["conf"], copy_calc_results=True),
                                    forces=rec["forces"], energy=rec["energy"],
                                    stress=rec["stress"], custom_range=rec["indices"],
                                )
                            conf.info.pop("sparse_set", None)
                            oracle_calls -= 1
                            file_log.write(
                                'optimization rejected: restored previous hyperparameters '
                                'and discarded the newly added environments (discard mode).\n'
                            )
                            file_log.flush()
                            rejected_additions.append(conf.copy())
                            # Skip lik/MAE logging for this frame: the add was undone.
                            continue
                        else:
                            file_log.write(
                                'optimization rejected: restored previous hyperparameters; '
                                'kept the newly added environments (accept mode).\n'
                            )
                    else:
                        file_log.write('optimization accepted.\n')
                    # Record the actual parameters in use, including restored values.
                    file_hyps.write(f"{i}\t{' '.join(map(str, sgp.sparse_gp.hyperparameters))}\n")
                    file_hyps.flush()

                # This addition stands (no optimization this call, optimization
                # accepted, or rollback in accept mode): record it, so a later
                # discard rollback replays every structure in the model.
                accepted_additions.append({
                    "conf": conf, "forces": forces, "energy": energy, "stress": stress,
                    "indices": np.array(indices, copy=True),
                })

                if neglik is None:
                    neglik, _ = compute_negative_likelihood_grad_stable(
                        sgp.sparse_gp.hyperparameters, sgp.sparse_gp, precomputed=False
                    )

                #log_errors(sgp.sparse_gp, test_set) TODO - for backwards compatibility
                #check errors for the learning curve
                if compute_errors_every!=0:
                    if i%compute_errors_every==0:
                        E_iso = iso_energies[0] #TODO: extend to multi-specie
                        if E_iso_model is None:
                            E_iso_model = get_isolated_atom_energy(
                                flare_calc, conf.get_chemical_symbols()[0]
                            )
                        errors = compute_test_errors(flare_calc, {'offline_test': test_set}, E_iso, E_iso_model, use_norm=False, out_folder=output_folder, tqdm_extra_string=f'step={i}')
                        log_errors(errors, file_maes_e, file_maes_f, i)

                file_lik.write(f"{i}\t{neglik}\t{sgp.sparse_gp.n_sparse}\n")
                file_lik.flush()

                file_log.flush()

            if (i+1)%10==0:
                print(f'step {i+1} completed - added {len([conf for conf in train_set if "sparse_set" in conf.info])} structures, {sgp.sparse_gp.n_sparse} envs')

    ########
    #end of main loop
    ########

    #build map and write model - only here?
    #this is equivalent to old write_to_json function 
    with in_output_folder(output_folder):
        flare_calc.build_map()
    flare_calc.write_model(output_path(output_folder, config['files_prefix']+'_model.json')) #this way is missing some stuff? like results? could have to be fixed

    # Frames that received sparse environments were marked with "sparse_set"
    # above; FLARE itself owns the training structures and sparse-indices state.
    added_structures = [conf for conf in train_set if "sparse_set" in conf.info]
    write(output_path(output_folder, 'added_structures.xyz'), added_structures)
    if len(rejected_additions) != 0:
        write(output_path(output_folder, 'rejected_structures.xyz'), rejected_additions)

    print(f'{len(added_structures)} structures were added to the full set')

    #end logging
    now = datetime.now()
    file_log.write(" * * * * * * * \n")
    file_log.write(f"Execution ended at {now.strftime(DATEFORMAT)}\n")

    #close logging files
    file_log.close()
    file_hyps.close()
    file_lik.close()
    file_maes_e.close()
    file_maes_f.close()

    return

def model_from_json_dict(json_dict_file):
    from flare.bffs.sgp.calculator import SGP_Calculator

    flare_calc, _kernels = SGP_Calculator.from_file(json_dict_file)
    return flare_calc, _kernels

def main(config_file):

    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)

    train, test = make_sets(config)
    train_offline(config, train, test)


def cli():
    if len(sys.argv) < 2:
        print('usage:', sys.argv[0], ' <config_file>')
        sys.exit(1)
    main(sys.argv[1])
    print('Done.')


if __name__ == '__main__':
    cli()


##################
### DEPRECATED ###
##################

# def check_mae(gp_model, train_struct):
#     """
#     Returns the error on energy/per atom and the array of forces errors incurred by the gp_model on a FLARE structure train_struct
#     """
#     force_components_errors =[]
#     nat=len(train_struct.species)
#     gp_model.predict_local_uncertainties(train_struct)
#     energy_error = (train_struct.energy -  train_struct.mean_efs[0]) / nat
#     force_components_errors = (train_struct.forces - train_struct.mean_efs[1:-6]).tolist()
#     return energy_error, np.array(force_components_errors)

# def log_errors(gp_model, testsets, file_maes_e, file_maes_f, step):
#     """
#     Measures the error incurred by the potential on a collection of testsets (made of FLARE structures)
#     """
#     file_maes_e.write(f"{step}\t")
#     file_maes_f.write(f"{step}\t")
#     for testset in testsets:
#         enerrs, fcerrs = np.empty(0), np.empty(0)
#         for test_struct in testset:
#             enerr, fcerr = check_mae(gp_model, test_struct)
#             enerrs  = np.concatenate((enerrs, enerr))
#             fcerrs  = np.concatenate((fcerrs, fcerr))
#         mae_e = np.mean(np.abs(enerrs))
#         mae_f = np.mean(np.abs(fcerrs))
#         file_maes_e.write(f"{mae_e:.5f}\t")
#         file_maes_f.write(f"{mae_f:.5f}\t")
#     file_maes_e.write("\n")
#     file_maes_f.write("\n")
#     file_maes_e.flush()
#     file_maes_f.flush()
#     return

# def write_to_json(gp_model, power, radial_basis_type,
#                   cutoff_function, cutoff, nspecies, nmax, lmax,
#                   opt_method, variance_type, max_iterations,
#                   minhyps, maxhyps, bounds,
#                   sigma_e, sigma_f, sigma_s, sigma,
#                   isolated_energies_mapped, descriptor_type, gtol,
#                   loss_function_config,
#                   sparse_indices, training_structures, species_code, files_prefix,
#                   author='user'):
    
#     """
#     Returns a JSON of the model including all necessary data to retrain it.
#     It also produces the maps of the model
#     """

#     hyperlist = np.array(gp_model.hyperparameters).tolist()
#     #log_errors(gp_model,testsets)
#     gp_model.write_mapping_coefficients("lmp.flare", author, 0)
#     gp_model.write_sparse_descriptors("sparse_desc_lmp.flare", author)
#     gp_model.write_L_inverse("L_inv_lmp.flare", author)
#     gpmodeldict = {"sparse_indices": [sparse_indices], "training_structures": training_structures}
#     gpmodeldict["cutoff"] = cutoff
#     gpmodeldict["species_map"] = species_code
#     gpmodeldict["variance_type"] = variance_type
#     gpmodeldict["single_atom_energies"] = isolated_energies_mapped
#     gpmodeldict["energy_training"] = True
#     gpmodeldict["force_training"] = True
#     gpmodeldict["stresses_training"] = False
#     gpmodeldict["descriptor_calculators"] = [{'type': descriptor_type, 'radial_basis': radial_basis_type, 'cutoff_function': cutoff_function, 'radial_hyps': [0.0, cutoff], 'cutoff_hyps': [], 'descriptor_settings': [power, nmax, lmax], 'cutoffs': [[cutoff]]}]
#     gpmodeldict["Kuu_jitter"] = 1e-8
#     gpmodeldict["hyps_mask"] = None
#     gpmodeldict["max_iterations"] = max_iterations
#     gpmodeldict["opt_method"] = opt_method
#     gpmodeldict["bounds"] = None
#     gpmodeldict["atom_indices"] = [[-1] for _ in range(len(training_structures))]
#     gpmodeldict["rel_efs_noise"] = [[1, 1, 1] for _ in range(len(training_structures))]
#     gpmodeldict["hyps"] = hyperlist
#     gpmodeldict["kernels"] = [['NormalizedDotProduct', hyperlist[0], 2.0]]
#     gpmodeldict["hyp_labels"] = ['Hyp0', 'Hyp1', 'Hyp2', 'Hyp3']
#     gpmodeldict["sgp_var_flag"] = "new"

#     finaldict = {
#         "gp_model": gpmodeldict,
#         "results": {},
#         "parameters": {},
#         "_directory": ".",
#         "prefix": None,
#         "name": "sgp_calculator",
#         "use_mapping": True,
#         "mgp_model": None,
#         "class": "SGP_Calculator"
#     }

#     with open(f"offline_{files_prefix}.json", 'w') as f:
#         json.dump(finaldict, f)

# def initialize_gp(
#         sigma, power, radial_basis_type, cutoff_function, cutoff,
#         nspecies, nmax, lmax,
#         sigma_e, sigma_f, sigma_s) :
#     """
#     Create an empty model with working kernels.
#     Also creates the kernel and descriptor objects.
#     """
#     from flare.bffs.sgp._C_flare import B2, NormalizedDotProduct, SparseGP

#     kernels = [ NormalizedDotProduct(sigma , power) ]
#     descriptors = [ B2(radial_basis_type,cutoff_function,[0,cutoff],[] , [nspecies , nmax, lmax]) ]
#     gp_model_init = SparseGP( kernels, sigma_e , sigma_f, sigma_s)
#     return gp_model_init, descriptors, kernels
