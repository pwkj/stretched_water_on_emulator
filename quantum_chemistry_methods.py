import numpy as np
from scipy.linalg import expm

import pyscf
from pyscf import scf, mcscf, mp, cc

def HF(mol):
    mf = mol.RHF().run()
    return mf.e_tot


def ooCCSD(mol, active_space, random_runs, do_oo=True):

    rhf = scf.RHF(mol).run()
    mo_init_guess = rhf.mo_coeff

    class OOCCSD(object):

        def kernel(self, h1, h2, norb, nelec, ci0=None, ecore=0, **kwargs):
            # Build fake molecule using current orbital-optimized integrals
            fakemol = pyscf.M(verbose=0)
            fakemol.nelectron = sum(nelec)
            fake_hf = fakemol.RHF()
            fake_hf._eri = h2
            fake_hf.get_hcore = lambda *args: h1
            fake_hf.get_ovlp = lambda *args: np.eye(norb)

            # Orbitals are already optimized by CASSCF
            fake_hf.mo_coeff = np.eye(norb)
            fake_hf.mo_occ = np.zeros(norb)
            fake_hf.mo_occ[:fakemol.nelectron // 2] = 2

            # Run CCSD
            mycc = cc.CCSD(fake_hf)
            mycc.conv_tol = 1e-8
            mycc.max_cycle = 100
            ecc = mycc.kernel()
            self.cc = mycc
            self.t1 = mycc.t1
            self.t2 = mycc.t2
            return self.cc.e_tot + ecore, self

        def make_rdm1(self, ci, norb, nelec):
            return ci.cc.make_rdm1(t1=ci.t1, t2=ci.t2)

        def make_rdm12(self, ci, norb, nelec):
            dm1 = ci.cc.make_rdm1(t1=ci.t1, t2=ci.t2)
            dm2 = ci.cc.make_rdm2(t1=ci.t1, t2=ci.t2)
            return dm1, dm2

    # No orbital optimization: plain CCSD in the active space with RHF orbitals
    if not do_oo:
        ccsd_only = mcscf.CASCI(rhf, ncas=active_space[1], nelecas=active_space[0])
        ccsd_only.fcisolver = OOCCSD()
        e_tot, e_cas, ci, mo_coeff, mo_energy = ccsd_only.kernel()
        return e_tot

    # Initial orbital optimization
    energies = []

    ooccsd = mcscf.CASSCF(rhf,ncas=active_space[1], nelecas=active_space[0])
    ooccsd.fcisolver = OOCCSD()
    ooccsd.internal_rotation = False
    e_tot, e_cas, ci, mo_coeff, mo_energy = ooccsd.kernel()
    energies.append(e_tot)

    for i in range(random_runs):
        # Put in the active space all orbitals of the system
        ooccsd = mcscf.CASSCF(rhf,ncas=active_space[1], nelecas=active_space[0])
        ooccsd.fcisolver = OOCCSD()
        # Internal rotation inside the active space needs to be enabled
        ooccsd.internal_rotation = False
        #construct M close to identity
        epsilon = 1e-2
        MO_HF = scf.RHF(mol).run().mo_coeff
        A = np.random.randn(len(MO_HF), len(MO_HF))
        M = np.eye(len(MO_HF)) + epsilon * A
        random_orbs = M@MO_HF        
        mo_random_orbs = mcscf.project_init_guess(ooccsd, random_orbs)
        e_tot, e_cas, ci, mo_coeff, mo_energy = ooccsd.kernel(mo_random_orbs)
        energies.append(e_tot)

    #print("OOCCSD", e_tot)

    return min(energies)


def ooMP2(mol, active_space, random_runs, do_oo=True):
    rhf = pyscf.scf.RHF(mol).run()
    mo_init_guess = rhf.mo_coeff

    class OOMP2:
        def kernel(self, h1, h2, norb, nelec, cio=None, ecore=0, **kwargs):
            fakemol = pyscf.M(verbose=0)
            fakemol.nelectron = sum(nelec)

            fake_hf = fakemol.RHF()
            fake_hf._eri = h2
            fake_hf.get_hcore = lambda *args: h1
            fake_hf.get_ovlp = lambda *args: np.eye(norb)

            fake_hf.mo_coeff = np.eye(norb)
            fake_hf.mo_occ = np.zeros(norb)
            fake_hf.mo_occ[: fakemol.nelectron // 2] = 2

            self.mp2 = fake_hf.MP2().run()
            return self.mp2.e_tot + ecore, self.mp2.t2

        def make_rdm1(self, ci, norb, nelec):
            return self.mp2.make_rdm1(t2=ci)

        def make_rdm12(self, ci, norb, nelec):
            dm1 = self.mp2.make_rdm1(t2=ci)
            dm2 = self.mp2.make_rdm2(t2=ci)
            return dm1, dm2

    energies = []

    # CASSCF optimizes orbitals; CASCI keeps them fixed
    solver_class = mcscf.CASSCF if do_oo else mcscf.CASCI

    for i in range(random_runs):
        solver = solver_class(
            rhf,
            ncas=active_space[1],
            nelecas=active_space[0],
        )
        solver.fcisolver = OOMP2()

        if do_oo:
            solver.internal_rotation = True

        random_orbs = np.random.rand(
            len(mo_init_guess),
            len(mo_init_guess),
        )
        mo_guess = mcscf.project_init_guess(solver, random_orbs)

        try:
            e_tot, e_cas, ci, mo_coeff, mo_energy = solver.kernel(mo_guess)
        except np.linalg.LinAlgError as error:
            print(f"Skipping random guess {i + 1}: {error}")
            continue

        energies.append(e_tot)

    if not energies:
        raise RuntimeError("All MP2 starting guesses failed.")

    return min(energies)



def CASSCF(mol, active_space, random_runs, norb = False):
    rhf = pyscf.scf.RHF(mol).run()
    mo_init_guess = rhf.mo_coeff

    # Use MP2 natural orbitals for CASSCF calculation
    mymp = mp.MP2(rhf).run()
    noons, natorbs = mcscf.addons.make_natural_orbitals(mymp)

    energies = []

    #RHF starting guess
    casscf_rhf = pyscf.mcscf.CASSCF(rhf, ncas = active_space[1], nelecas = active_space[0])
    casscf_rhf.internal_rotation = True
    mo = mcscf.project_init_guess(casscf_rhf, mo_init_guess)
    casscf_rhf_e_tot, casscf_rhf_e_cas, casscf_rhf_ci, casscf_rhf_mo_coeff, casscf_rhf_mo_energy =  casscf_rhf.kernel(mo)
    energies.append(casscf_rhf_e_tot)

    if norb:    
        #Natural orbitals starting guess
        casscf_natorbs = pyscf.mcscf.CASSCF(rhf, ncas = active_space[1], nelecas = active_space[0])
        casscf_natorbs.internal_rotation = True
        mo_natorbs = mcscf.project_init_guess(casscf_natorbs, natorbs)
        casscf_natorbs_e_tot, casscf_natorbs_e_cas, casscf_natorbs_ci, casscf_natorbs_mo_coeff, casscf_natorbs_mo_energy =  casscf_natorbs.kernel(mo_natorbs)
        energies.append(casscf_natorbs_e_tot)

    #Random starting guess
    for i in range(random_runs):
        casscf_randomorbs = pyscf.mcscf.CASSCF(rhf, ncas = active_space[1], nelecas = active_space[0])
        casscf_randomorbs.internal_rotation = True
        random_orbs = np.random.rand(len(mo_init_guess),len(mo_init_guess))
        mo_random_orbs = mcscf.project_init_guess(casscf_randomorbs, random_orbs)
        casscf_random_e_tot, casscf_random_e_cas, casscf_random_ci, casscf_random_mo_coeff, casscf_random_mo_energy =  casscf_randomorbs.kernel(mo_random_orbs)
        energies.append(casscf_random_e_tot)

    #print("CASSCF",energies)

    return min(energies)




def CASCI(mol, active_space, noise=0.01, random_runs=1, casscf=True, seed=None, verbose=True):

    rng = np.random.default_rng(seed)
    nelecas, ncas = active_space

    rhf = pyscf.scf.RHF(mol).run()
    mo_hf = rhf.mo_coeff
    nmo = mo_hf.shape[1]
    ncore = (mol.nelectron - nelecas) // 2

    mymp = mp.MP2(rhf).run()
    noons, mo_mp2 = mcscf.addons.make_natural_orbitals(mymp)

    uhf = pyscf.scf.UHF(mol).run()
    noons, mo_uno = mcscf.addons.make_natural_orbitals(uhf)

    # Label each orbital: 0 = core, 1 = active, 2 = virtual.
    # Rotations within one subspace do not change the CASCI energy, so they are removed.
    space = np.zeros(nmo, dtype=int)
    space[ncore:ncore + ncas] = 1
    space[ncore + ncas:] = 2
    same_space = space[:, None] == space[None, :]

    def perturb(mo_ref):
        kappa = noise * rng.standard_normal((nmo, nmo))
        kappa = kappa - kappa.T          # antisymmetric, so exp(kappa) is orthogonal
        kappa[same_space] = 0.0
        return mo_ref @ expm(kappa)

    def run_casci(mo_guess):
        casci = mcscf.CASCI(rhf, ncas=ncas, nelecas=nelecas)
        mo = mcscf.project_init_guess(casci, mo_guess)
        e_tot, e_cas, ci, mo_coeff, mo_energy = casci.kernel(mo)
        return e_tot, mo_coeff           # energy and the orbitals used

    def run_casscf(mo_guess):
        mc = mcscf.CASSCF(rhf, ncas=ncas, nelecas=nelecas)
        mc.kernel(mo_guess)
        return mc.mo_coeff, mc.converged

    energies, mos, labels = [], [], []

    def add(label, mo_guess):
        e, mo = run_casci(mo_guess)
        energies.append(e);  mos.append(mo);  labels.append(label)

    # HF orbitals: exact, then random nearby
    add("HF orbitals", mo_hf)
    for i in range(random_runs):
        add(f"random near HF #{i}", perturb(mo_hf))

    # MP2 natural orbitals: exact, then random nearby
    add("MP2 natural orbitals", mo_mp2)
    for i in range(random_runs):
        add(f"random near MP2 #{i}", perturb(mo_mp2))

    # UHF natural orbitals: exact, then random nearby
    add("UHF natural orbitals", mo_uno)
    for i in range(random_runs):
        add(f"random near UHF #{i}", perturb(mo_uno))

    if casscf:
        # CASSCF orbitals (started from HF): exact, then random nearby
        mo_casscf_hf, conv = run_casscf(mo_hf)
        if conv:
            add("CASSCF orbitals (HF start)", mo_casscf_hf)
            for i in range(random_runs):
                add(f"random near CASSCF (HF start) #{i}", perturb(mo_casscf_hf))

        # CASSCF orbitals (started from MP2 NOs): exact, then random nearby
        mo_casscf_mp2, conv = run_casscf(mo_mp2)
        if conv:
            add("CASSCF orbitals (MP2 start)", mo_casscf_mp2)
            for i in range(random_runs):
                add(f"random near CASSCF (MP2 start) #{i}", perturb(mo_casscf_mp2))

        # CASSCF orbitals (started from UHF NOs): exact, then random nearby
        mo_casscf_uno, conv = run_casscf(mo_uno)
        if conv:
            add("CASSCF orbitals (UHF start)", mo_casscf_uno)
            for i in range(random_runs):
                add(f"random near CASSCF (UHF start) #{i}", perturb(mo_casscf_uno))

    if verbose:
        for lab, e in zip(labels, energies):
            print(f"{lab:35s} {e:.10f}")

    i_min = int(np.argmin(energies))
    if verbose:
        print(f"Lowest energy: {labels[i_min]}")

    return energies[i_min], mos[i_min]