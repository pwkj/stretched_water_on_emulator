import numpy as np
import matplotlib.pyplot as plt
import json
import os
import pyscf
from pyscf import scf, mcscf
import slowquant.SlowQuant as sq
import simulator
import classical_methods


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
"energies": [],
"thetas": [],
"min_energy": [],
"best_thetas": [],
"total_shots_used": [], 
"total_paulis_evaluated": [],
"HF_energy_classical_method": []}

#filename = "H2O_4_4_aug-cc-pvdz_classical_methods_HFstartorbs.json"
filename = "H2O_4_4_aug-cc-pvdz_tUPS_HFstartorbs_L=1_ideal_tol=1e-3_maxiter=100.json"
#filename = "H2O_4_4_aug-cc-pvdz_tUPS_BestSolutionStartorbs_L=1_ideal_tol=1e-8_maxiter=100_runs25.json"
#filename = "H2O_4_4_aug-cc-pvdz_tUPS_HFstartorbs_L=1_shots1000_tol=1e-3_maxiter=100_2run.json"

DO_IDEAL = True #True
DO_SHOTNOISE = False #False
DO_CLASSICAL = False #False

PES_datapoints = np.arange(-0.1,0.1,0.02)
#PES_datapoints = [-0.1,-0.09]
n_layers = 1
runs = 0
shots = 1000
active_space = (4, 4) #(num_elec, num_orbs)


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
		ideal_simulator = simulator.ideal_simulator(mol, 
		wf = "tUPS", active_space = active_space, n_layers = n_layers, runs = runs)

		results["distance"].append(delta_r)
		results["energies"].append(ideal_simulator[0])
		results["thetas"].append(ideal_simulator[1])
		results["min_energy"].append(ideal_simulator[2])
		results["best_thetas"].append(ideal_simulator[3])

		print("#### INFO FOR EACH RUN ####")
		print("distance", delta_r)
		print("min_energy", ideal_simulator[2], "\n")

	if DO_SHOTNOISE == True:	
		#### Shotnoise ####
		shot_noise = simulator.shot_noise_simulator(mol,  wf = "tUPS", n_layers = n_layers,
		active_space = active_space, shots = shots, runs=runs)

		results["distance"].append(delta_r)
		results["energies"].append(shot_noise[0])
		results["thetas"].append(shot_noise[1])
		results["min_energy"].append(shot_noise[2])
		results["best_thetas"].append(shot_noise[3])
		results["total_shots_used"].append(shot_noise[4])
		results["total_paulis_evaluated"].append(shot_noise[5])

		print("#### INFO FOR EACH RUN ####")
		print("distance", delta_r)
		print("min_energy", shot_noise[2])
		print('total_shots_used', shot_noise[4])
		print('total_paulis_evaluated', shot_noise[5], "\n")

	if DO_CLASSICAL == True:
		HF_energy = classical_methods.HF(mol=mol)
		results["distance"].append(delta_r)
		results["HF_energy_classical_method"].append(HF_energy)


with open(filename, "w") as f:
	f.write(json.dumps(results))
