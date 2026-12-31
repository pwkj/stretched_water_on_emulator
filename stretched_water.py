import numpy as np
import matplotlib.pyplot as plt
import json
import os
import pyscf
from pyscf import scf, mcscf
import slowquant.SlowQuant as sq
import quantum_computing_methods as Q_com
from pathlib import Path

HERE = Path(__file__).resolve().parent


def stretch_water(delta_r):
    """
    Stretch the O-H bonds while preserving the H-O-H angle.

    delta_r = 0 -> equilibrium geometry.
    """

    #equilibrium geometry.
    O  = [0.0000, 0.0000, 0.0000]
    H1 = [0.957848, 0.0000, 0.0000]
    H2 = [-0.2399872, 0.927297, 0.0000]

    # Stretch geometry.
    H1_new = [0.957848 + delta_r, 0.0000, 0.0000]

    # 2q^2 + q*(2x_eq + 2y_eq) + x_eq^2 + y_eq^2 - (x_eq + delta_r)^2 = 0
    a = 2
    b = -2*0.2399872 + 2*0.927297
    c = 0.2399872**2 + 0.927297**2 - 1.0*(0.957848 + delta_r)**2
    q_plus = (-1.0*b +  np.sqrt(b**2 - 4*a*c))/(2*a)

    H2_new = [-0.2399872+q_plus, 0.927297+q_plus, 0.0000]

    assert np.abs(np.linalg.norm(H1_new) - np.linalg.norm(H2_new)) < 1e-6, "np.abs(np.linalg.norm(H1_new) - np.linalg.norm(H2_new))"

    return H1_new, H2_new


results = {
"distance": [],
"best_energy": [],
"best_thetas": [],
"best_MO": [],
"total_shots_used": [], 
"total_paulis_evaluated": [],
"energies": [],
"histories": [],
"HF_energy": [],
"AS_MP2_energy": [],
"AS_ooMP2_energy": [],
"AS_CCSD_energy": [],
"AS_ooCCSD_energy": [],
"CASCI_energy": [],
"CASCI_MO": [],
"CASSCF_energy": []}


def save_results():
    # Keep a readable checkpoint even if a later geometry fails.
    tmp = filename.with_suffix(".json.tmp")
    with tmp.open("w") as f:
        json.dump(results, f, allow_nan=False)
    tmp.replace(filename)


DO_IDEAL = True #True
DO_SHOTNOISE = False #False
DO_CLASSICAL = False #False

USE_CUSTOM_MOS = True
sampler_type = "aer"#"aer" #"mqss"
backend_name = "QLM"  # "QLM" or "EQE1"
mqss_token = ""

PES_datapoints = np.arange(-0.1,0.1,0.02)
#PES_datapoints = [-0.1,-0.08,-0.06]
n_layers = 1
runs = 0
shots = 5000
tol = 0.05
active_space = (4, 4) #(num_elec, num_orbs)

#filename = Path(f"H2O_4_4_aug-cc-pvdz_pptUPS_L1_shots5000_OptimialOrbitals_BFGStol0,05_maxiter=5_{sampler_type}_history_run3.json")
filename = Path(f"H2O_4_4_aug-cc-pvdz_pptUPS_L1_ideal_OptimialOrbitals_BFGStol0,05_maxiter=5_{sampler_type}.json")
#filename = Path(f"H2O_4_4_aug-cc-pvdz_ideal_VQE_tUPS_L=1_WithOptimialOrbitals_tol=1e-2_maxiter=10.json")

for delta_r in PES_datapoints:
    H1_new, H2_new = stretch_water(delta_r)

    mol = pyscf.gto.M()
    mol.atom = [
        ['O', [0., 0., 0.]],
        ['H', H1_new],
        ['H', H2_new],
        ]

    mol.basis = "aug-cc-pvdz"
    mol.unit="angstrom"
    mol.build()

    if DO_IDEAL == True:
        #### Ideal ####

        if USE_CUSTOM_MOS:

            custom_file = "starting_orbitals/H2O_4_4_aug-cc-pvdz_ideal_VQE_pptUPS_L=1_OptimalOrbitals_tol=1e-6_maxiter=100.json"
            with (HERE / custom_file).open() as f:
                custom_data = json.load(f)

            assert len(custom_data["best_MO"]) == len(custom_data["distance"]), \
                "MO is missing or incomplete in this file"

            # key on the rounded distance, so 1.3877787807814457e-17 and 0.0 match
            custom_mos = {round(d, 8): mo for d, mo in zip(custom_data["distance"], custom_data["best_MO"])}

            custom = {"orbitals": custom_mos[round(delta_r, 8)]}
            flags = dict(use_hf=False, use_mp2=False, use_uhf=False,
                         use_casscf_hf=False, use_casscf_mp2=False, use_casscf_uhf=False)
        else:
            custom = None
            flags = dict(use_hf=True, use_mp2=True, use_uhf=True,
                         use_casscf_hf=True, use_casscf_mp2=True, use_casscf_uhf=True)


        best_energy, best_energies, best_thetas, best_mo = Q_com.ideal_simulator(mol,
        wf = "tUPS", active_space = active_space, n_layers = n_layers, random_runs=runs, tol = tol,
        custom_mos=custom, **flags)

        results["distance"].append(delta_r)
        results["energies"].append(best_energies)
        results["best_energy"].append(best_energy)
        results["best_thetas"].append(best_thetas)
        results["best_MO"].append(np.asarray(best_mo).tolist())

    if DO_SHOTNOISE == True:
        #### Shotnoise ####

        USE_CUSTOM_MOS = USE_CUSTOM_MOS

        if USE_CUSTOM_MOS:

            custom_file = "starting_orbitals/H2O_4_4_aug-cc-pvdz_ideal_VQE_pptUPS_L=1_OptimalOrbitals_tol=1e-6_maxiter=100.json"
            with (HERE / custom_file).open() as f:
                custom_data = json.load(f)

            assert len(custom_data["best_MO"]) == len(custom_data["distance"]), \
                "MO is missing or incomplete in this file"

            # key on the rounded distance, so 1.3877787807814457e-17 and 0.0 match
            custom_mos = {round(d, 8): mo for d, mo in zip(custom_data["distance"], custom_data["best_MO"])}

            custom = custom_mos[round(delta_r, 8)]      # a single matrix, not a dict
        else:
            custom = None                               # RHF orbitals


        vqe_history = []
        (
            final_energy,
            final_thetas,
            total_shots,
            total_pauli_evaluations,
            energy_history,
        ) = Q_com.shot_noise_simulator(
            mol,
            wf="tUPS",
            n_layers=n_layers,
            active_space=active_space,
            shots=shots,
            distance=delta_r,
            do_oo=False,
            tol=tol,
            custom_mos=custom,
            sampler_type=sampler_type,
            mqss_token=mqss_token,
            history=vqe_history,
            backend_name=backend_name,
        )

        results["distance"].append(delta_r)
        results["best_energy"].append(final_energy)
        results["best_thetas"].append(final_thetas)
        results["total_shots_used"].append(total_shots)
        results["total_paulis_evaluated"].append(total_pauli_evaluations)
        results["energies"].append(energy_history)
        results["histories"].append(vqe_history)

        print("#### INFO FOR EACH RUN ####")
        print("distance", delta_r)
        print("final_energy", final_energy)
        print("total_shots", total_shots)
        print("total_pauli_evaluations", total_pauli_evaluations, "\n")

    if DO_CLASSICAL == True:
        import quantum_chemistry_methods as Q_chem
        results["distance"].append(delta_r)
        results["HF_energy"].append(Q_chem.HF(mol=mol))
        #results["AS_MP2_energy"].append(Q_chem.ooMP2(mol=mol, active_space=active_space, random_runs=runs, do_oo=False))
        #results["AS_ooMP2_energy"].append(Q_chem.ooMP2(mol=mol, active_space=active_space, random_runs=runs, do_oo=True))
        #results["AS_CCSD_energy"].append(Q_chem.ooCCSD(mol=mol, active_space=active_space, random_runs=runs, do_oo=False))
        #results["AS_ooCCSD_energy"].append(Q_chem.ooCCSD(mol=mol, active_space=active_space, random_runs=runs, do_oo=True))
        e_casci, mo_casci = Q_chem.CASCI(mol=mol, active_space=active_space, random_runs=runs)
        results["CASCI_energy"].append(e_casci)
        results["CASCI_MO"].append(np.asarray(mo_casci).tolist())
        #results["CASSCF_energy"].append(Q_chem.CASSCF(mol=mol, active_space=active_space, random_runs=runs, norb = True))

    save_results()
    print("Saved", len(results["distance"]), "geometries to", filename)
