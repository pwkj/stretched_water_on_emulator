#https://github.com/HQC2/SQ_tutorials
import numpy as np
import numba as nb
import matplotlib.pyplot as plt
import sys
import contextlib
import re
from scipy.linalg import expm
import os

import pyscf
from pyscf import scf, mcscf, mp

import slowquant.SlowQuant as sq
from slowquant.unitary_coupled_cluster.ups_wavefunction import WaveFunctionUPS
from slowquant.qiskit_interface.interface import QuantumInterface
from slowquant.qiskit_interface.circuit_wavefunction import WaveFunctionCircuit

from qiskit_aer.primitives import SamplerV2
from qiskit.primitives import BackendSamplerV2
from qiskit_nature.second_q.mappers import JordanWignerMapper
from qiskit.circuit import QuantumCircuit, Gate

def count_qubit_gates(circuit):
    # Step 1: Decompose as much as possible
    decomposed = circuit.decompose(reps=10)

    # Step 2: Count gates
    one_qubit_gate_count = 0
    two_qubit_gate_count = 0
    for instr, qargs, cargs in decomposed.data:
        if len(qargs) == 1:
            one_qubit_gate_count += 1
        if len(qargs) == 2:
            two_qubit_gate_count += 1


    return one_qubit_gate_count, two_qubit_gate_count


class _Tee:
    """Copy stdout and optionally process each line as it is printed."""
    def __init__(self, stream, on_line=None):
        self.stream = stream
        self.chunks = []
        self.on_line = on_line
        self.pending = ""

    def write(self, s):
        self.stream.write(s)
        self.chunks.append(s)
        if self.on_line is not None:
            lines = (self.pending + s).split("\n")
            self.pending = lines.pop()
            for line in lines:
                self.on_line(line)
        return len(s)

    def flush(self):
        self.stream.flush()

    def text(self):
        return "".join(self.chunks)


def _energy_history(text, e_nuc):
    """Total energy at each optimizer iteration, from rows like
    '--------     1      |        22.49       |     -86.2481478194699349    | ...'
    (3rd column = electronic energy)."""
    history = []
    for line in text.splitlines():
        if re.match(r"^-+\s*\d+\s*\|", line):
            parts = line.split("|")
            try:
                history.append(float(parts[2]) + e_nuc)
            except (IndexError, ValueError):
                pass
    return history


def ideal_simulator(mol, wf, active_space, n_layers, tol, do_oo=False,
                    use_hf=True, use_mp2=False, use_uhf=False,
                    use_casscf_hf=False, use_casscf_mp2=False, use_casscf_uhf=False,
                    random_runs=0, noise=0.01, seed=None, custom_mos=None, thetas=None):
    """
    Returns (min_energy, best_thetas, best_energies, best_mo) for the starting orbital
    set that gave the lowest energy:
        min_energy    : lowest final energy over all starting orbital sets
        best_thetas   : optimized thetas of that run
        best_energies : energy at each optimizer iteration of that run
        best_mo       : molecular orbitals (n_AO, n_MO) used in that run

    custom_mos : your own starting orbitals. Can be
        - a single matrix (nested list, flat list or ndarray) of shape (n_AO, n_MO),
          where a flat list is reshaped row by row,
        - a list of such matrices, labelled "custom MOs #0", "#1", ...
        - a dict {label: matrix}
    The columns must be ordered core, active, virtual, and the orbitals must belong
    to the geometry of `mol`. If random_runs > 0, random orbitals near each custom
    set are added too, as for the other starting sets.

    thetas : initial ansatz angles (a 1D list or array, one value per ansatz parameter,
        e.g. the best_thetas saved from an earlier run). The same angles are used as the
        start of every starting orbital set. If None (default), all angles start at zero.
    """

    print("4 threads")
    nb.set_num_threads(4)

    rng = np.random.default_rng(seed)
    nelecas, ncas = active_space

    # PySCF
    rhf = pyscf.scf.RHF(mol).run()
    mo_hf = rhf.mo_coeff
    nmo = mo_hf.shape[1]
    ncore = (mol.nelectron - nelecas) // 2
    integral_generator = mol
    e_nuc = mol.energy_nuc()

    print("### Number of orbitals ###", nmo)

    # ---- Initial thetas ------------------------------------------
    thetas_start = None
    if thetas is not None:
        thetas_start = np.asarray(thetas, dtype=float)
        if thetas_start.ndim != 1:
            raise ValueError(f"thetas must be a 1D list/array of angles, got shape {thetas_start.shape}. "
                             "Pass a single set of angles, e.g. best_thetas of one distance.")

    # ---- Orbital perturbation -------------------
    # 0 = core, 1 = active, 2 = virtual. Rotations within one subspace are removed.
    space = np.zeros(nmo, dtype=int)
    space[ncore:ncore + ncas] = 1
    space[ncore + ncas:] = 2
    same_space = space[:, None] == space[None, :]

    def perturb(mo_ref):
        kappa = noise * rng.standard_normal((nmo, nmo))
        kappa = kappa - kappa.T          # antisymmetric, so exp(kappa) is orthogonal
        kappa[same_space] = 0.0
        return mo_ref @ expm(kappa)

    def run_casscf(mo_guess):
        mc = mcscf.CASSCF(rhf, ncas=ncas, nelecas=nelecas)
        mc.kernel(mo_guess)
        return mc.mo_coeff, mc.converged

    # ---- Build the starting orbital sets -----
    starting_orbitals = []   # list of (label, mo_coeff)

    def add_orbitals(label, mo):
        starting_orbitals.append((label, mo))
        for i in range(random_runs):
            starting_orbitals.append((f"random near {label} #{i}", perturb(mo)))

    if use_hf:
        add_orbitals("HF orbitals", mo_hf)

    mo_mp2 = None
    if use_mp2 or use_casscf_mp2:
        mymp = mp.MP2(rhf).run()
        noons, mo_mp2 = mcscf.addons.make_natural_orbitals(mymp)
        if use_mp2:
            add_orbitals("MP2 natural orbitals", mo_mp2)

    mo_uno = None
    if use_uhf or use_casscf_uhf:
        uhf = pyscf.scf.UHF(mol).run()
        noons, mo_uno = mcscf.addons.make_natural_orbitals(uhf)
        if use_uhf:
            add_orbitals("UHF natural orbitals", mo_uno)

    if use_casscf_hf:
        mo_c, conv = run_casscf(mo_hf)
        if conv:
            add_orbitals("CASSCF orbitals (HF start)", mo_c)
        else:
            print("Warning: CASSCF from HF did not converge, skipping")

    if use_casscf_mp2:
        mo_c, conv = run_casscf(mo_mp2)
        if conv:
            add_orbitals("CASSCF orbitals (MP2 start)", mo_c)
        else:
            print("Warning: CASSCF from MP2 did not converge, skipping")

    if use_casscf_uhf:
        mo_c, conv = run_casscf(mo_uno)
        if conv:
            add_orbitals("CASSCF orbitals (UHF start)", mo_c)
        else:
            print("Warning: CASSCF from UHF did not converge, skipping")

    # ---- Custom orbitals ----------------------------------------
    def to_mo_array(mo, label="custom MOs"):
        """list / nested list / flat list / ndarray -> checked (n_AO, n_MO) float array"""
        arr = np.asarray(mo, dtype=float)

        if arr.ndim == 1:                              # flat list: reshape row by row
            if arr.size != mo_hf.size:
                raise ValueError(f"'{label}': flat list has {arr.size} numbers, "
                                 f"expected {mo_hf.size} for shape {mo_hf.shape}")
            arr = arr.reshape(mo_hf.shape)

        if arr.shape != mo_hf.shape:
            raise ValueError(f"'{label}' has shape {arr.shape}, expected {mo_hf.shape}")

        S = mol.intor("int1e_ovlp")
        ortho_err = np.max(np.abs(arr.T @ S @ arr - np.eye(arr.shape[1])))
        if ortho_err > 1e-6:
            raise ValueError(f"'{label}' is not orthonormal (max |C^T S C - 1| = {ortho_err:.1e})")
        return arr

    if custom_mos is not None:
        if isinstance(custom_mos, dict):                       # {label: matrix}
            items = list(custom_mos.items())
        else:
            arr = np.asarray(custom_mos, dtype=float)
            if arr.ndim == 3:                                  # list of matrices
                items = [(f"custom MOs #{k}", m) for k, m in enumerate(arr)]
            else:                                              # one matrix (nested or flat list)
                items = [("custom MOs", arr)]

        for label, mo in items:
            add_orbitals(label, to_mo_array(mo, label))

    if len(starting_orbitals) == 0:
        raise ValueError("No starting orbitals: enable at least one use_* flag or pass custom_mos")

    # ---- Wavefunction -------------------------------------------
    def create_wavefunction(mo_coeff, include_active_kappa):

        return WaveFunctionUPS(
            active_space,  # active space (num_elec, num_orbs)
            mo_coeff,
            integral_generator,
            wf,  # Ansatz
            ansatz_options={"do_pp": True, "n_layers": n_layers, "skip_last_singles": True,},
            include_active_kappa=include_active_kappa,)

    # ---- Run VQE once from every starting orbital set ----
    # Thetas start at zero, unless `thetas` is given.
    # Only the best run is kept; the others are only summarized in the printout.
    summary = []                       # (label, energy), for printing only
    best_label = None
    best_energy = np.inf
    best_thetas = None
    best_energies = None
    best_mo = None

    for orb_label, mo_start in starting_orbitals:

        print(f"### Starting orbitals: {orb_label} ###")

        wavefunction = create_wavefunction(mo_start, include_active_kappa=do_oo)

        if thetas_start is not None:
            n_params = len(wavefunction.thetas)
            if thetas_start.size != n_params:
                raise ValueError(f"thetas has {thetas_start.size} values, but the ansatz has "
                                 f"{n_params} parameters")
            wavefunction.thetas = thetas_start.tolist()    # fresh copy for every run
            print("### Starting thetas ###", thetas_start.tolist())

        tee = _Tee(sys.stdout)         # shows the output as usual, and keeps a copy
        with contextlib.redirect_stdout(tee):
            wavefunction.run_wf_optimization_2step(
                "BFGS",
                orbital_optimization=do_oo,
                tol=tol,
                maxiter=5,)

        energy = float(wavefunction.energy_elec + e_nuc)
        summary.append((orb_label, energy))
        print("### Energy ###", energy)

        if energy < best_energy:
            history = _energy_history(tee.text(), e_nuc)
            # a run with 0 iterations prints no rows, so make sure the final energy is included
            if len(history) == 0 or abs(history[-1] - energy) > 1e-8:
                history.append(energy)

            # orbitals used in this run
            mo_used = np.array(mo_start)
            if do_oo:                  # orbitals were optimized: try to read them back
                for attr in ("c_trans", "c_mo"):
                    if hasattr(wavefunction, attr):
                        mo_used = np.array(getattr(wavefunction, attr))
                        break
                else:
                    print("Warning: could not read optimized orbitals, returning the starting orbitals")

            best_label = orb_label
            best_energy = energy
            best_thetas = wavefunction.thetas
            best_energies = history
            best_mo = mo_used

    print("### Summary ###")
    for lab, e in summary:
        print(f"{lab:45s} {e:.10f}")
    print(f"### Best: {best_label} ###")

    return best_energy, best_energies, best_thetas, best_mo 


def _make_sampler(sampler_type="aer", mqss_token=None, backend_name="QLM"):

    sampler_type = sampler_type.lower()

    if sampler_type == "aer":
        print("### Sampler: Qiskit Aer ###")
        return SamplerV2(), {"optimization_level": 3}

    if sampler_type == "mqss":
        from mqss.qiskit_adapter import MQSSQiskitAdapter
        from mqss_client import rest_client

        rest_client.REQUEST_TIMEOUT = None

        token = mqss_token if mqss_token is not None else os.environ.get("MQSS_TOKEN", "")
        adapter = MQSSQiskitAdapter(token=token)

        # Select backend
        [backend] = adapter.backends(name=backend_name)

        print(f"### Sampler: MQSS backend {backend.name} ###")

        return BackendSamplerV2(backend=backend), {"backend": backend, "optimization_level": 3}

    raise ValueError(f"sampler_type must be 'aer' or 'mqss', got {sampler_type!r}")


def _shot_iteration(line, e_nuc):
    """Return one printed total energy and Std(H), both in Hartree."""
    if not re.match(r"^-+\s*\d+\s*\|", line):
        return None
    columns = line.split("|")
    try:
        energy = float(columns[2]) + e_nuc
    except (ValueError, IndexError):
        return None
    try:
        std_h = float(columns[4])
        if not np.isfinite(std_h) or std_h < 0:
            std_h = None
    except (ValueError, IndexError):
        std_h = None
    return energy, std_h


def shot_noise_simulator(
    mol, wf, n_layers, active_space, shots, distance,
    do_oo=True, tol=1e-3, maxiter=5, custom_mos=None,
    sampler_type="aer", mqss_token=None, history=None, backend_name="QLM"):
    """
    Perform a VQE optimization using finite-shot measurements
    for a given molecular geometry.

    The circuit parameters (thetas) are optimized using BFGS.
    The energy and gradients are estimated using the specified
    number of measurement shots.

    Pass history=[] to collect the O-H displacement in angstroms, the
    iterations and the final state. Each snapshot holds total energy and
    std_h in Hartree, circuit angles and cumulative measurement counts.
    std_h is None when no matching uncertainty was reported.

    Returns (final_energy, final_thetas, total_shots, total_pauli_evaluations,
    energy_history). Both counts are one-element lists for compatibility.
    energy_history holds the total energy at each recorded iteration, or
    the final energy if no iterations were printed.
    """

    # PySCF
    rhf = pyscf.scf.RHF(mol).run()
    mo_coeff = rhf.mo_coeff
    integral_generator = mol
    e_nuc = mol.energy_nuc()

    # ---- Custom starting orbitals --------------------------------
    def prepare_custom_mo(custom):
        """list / nested list / flat list / ndarray -> checked (n_AO, n_MO) float array"""
        if isinstance(custom, dict):
            raise ValueError("custom_mos must be a single matrix: this function uses one set of "
                             "starting orbitals per call. Call it once per set.")
        arr = np.asarray(custom, dtype=float)

        if arr.ndim == 3:
            raise ValueError("custom_mos holds several matrices: this function uses one set of "
                             "starting orbitals per call. Call it once per set.")
        if arr.ndim == 1:                              # flat list: reshape row by row
            if arr.size != rhf.mo_coeff.size:
                raise ValueError(f"custom_mos: flat list has {arr.size} numbers, "
                                 f"expected {rhf.mo_coeff.size} for shape {rhf.mo_coeff.shape}")
            arr = arr.reshape(rhf.mo_coeff.shape)

        if arr.shape != rhf.mo_coeff.shape:
            raise ValueError(f"custom_mos has shape {arr.shape}, expected {rhf.mo_coeff.shape}")

        S = mol.intor("int1e_ovlp")
        ortho_err = np.max(np.abs(arr.T @ S @ arr - np.eye(arr.shape[1])))
        if ortho_err > 1e-6:
            raise ValueError(f"custom_mos is not orthonormal (max |C^T S C - 1| = {ortho_err:.1e})")
        return arr

    if custom_mos is not None:
        mo_coeff = prepare_custom_mo(custom_mos)
        print("### Starting orbitals: custom MOs ###")
    else:
        print("### Starting orbitals: RHF orbitals ###")

    # Define the sampler
    sampler, pass_manager_options = _make_sampler(
        sampler_type=sampler_type,
        mqss_token=mqss_token,
        backend_name=backend_name,
    )

    # Define the mapper for fermionic-to-qubit operators
    mapper = JordanWignerMapper()

    ansatz_options = {"do_pp": True, "n_layers": n_layers, "skip_last_singles": True}

    QI = QuantumInterface(
        sampler, wf, mapper,
        pass_manager_options=pass_manager_options,
        ansatz_options=ansatz_options,
        shots=shots,
    )

    QI._save_paulis = True
    QI._do_cliques = True

    print("### QI info ###")
    QI.get_info()

    def optimize(qWF):
        """Run the optimization and return the energy at each iteration."""
        iterations = []

        def snapshot(energy, std_h=None):
            return {
                "energy": float(energy),
                "std_h": std_h,
                "thetas": np.asarray(qWF.thetas, dtype=float).tolist(),
                "total_paulis_evaluated": int(qWF.QI.total_paulis_evaluated),
                "total_shots_used": int(qWF.QI.total_shots_used),
            }

        def record_iteration(line):
            row = _shot_iteration(line, e_nuc)
            if row is not None:
                iterations.append(snapshot(*row))

        tee = _Tee(sys.stdout, on_line=record_iteration if history is not None else None)
        with contextlib.redirect_stdout(tee):
            qWF.run_wf_optimization_2step(
                "BFGS",
                orbital_optimization=do_oo,
                tol=tol,
                maxiter=maxiter,
                print_std=True,
            )
        if history is not None:
            if tee.pending:
                record_iteration(tee.pending)
            final = snapshot(qWF.energy_elec + e_nuc)
            # Do not measure again. Only reuse uncertainty for a matching
            # recorded state. BFGS can stop before its first callback.
            if iterations:
                last = iterations[-1]
                if (
                    last["thetas"] == final["thetas"]
                    and np.isclose(last["energy"], final["energy"], rtol=0, atol=1e-12)
                ):
                    final["std_h"] = last["std_h"]
            history.append({
                "distance": float(distance),
                "iterations": iterations,
                "final": final,
            })
            energy_history = [step["energy"] for step in iterations]
        else:
            energy_history = _energy_history(tee.text(), e_nuc)
        return energy_history or [float(qWF.energy_elec + e_nuc)]

    qWF = WaveFunctionCircuit(
        active_space,
        mo_coeff,
        integral_generator,
        QI,
        include_active_kappa=do_oo,
    )

    print("### Total one-qubit gates ###", count_qubit_gates(circuit=qWF.QI.circuit)[0] + active_space[0],)
    print("### Total two-qubit gates ###", count_qubit_gates(circuit=qWF.QI.circuit)[1],)
    print("### Circuit depth ###", qWF.QI.circuit.depth())
    print("### Circuit width (#qubits) ###", qWF.QI.circuit.width())

    large_font = {"fontsize": 20, "subfontsize": 8}
    qWF.QI.circuit.decompose().decompose().decompose().draw(
        output="mpl",
        fold=50,
        style=large_font,
    )
    plt.savefig("non_transpiled_circuit.png")

    energy_history = optimize(qWF)

    final_energy = float(qWF.energy_elec + e_nuc)
    final_thetas = np.asarray(qWF.thetas, dtype=float).tolist()
    total_shots = [int(qWF.QI.total_shots_used)]
    total_pauli_evaluations = [int(qWF.QI.total_paulis_evaluated)]

    print("### Total shots used ###", total_shots[0])
    print("### Total Paulis evaluated ###", total_pauli_evaluations[0])
    print("### Energy ###", final_energy)

    return final_energy, final_thetas, total_shots, total_pauli_evaluations, energy_history
