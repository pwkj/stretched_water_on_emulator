import numpy as np

import pyscf
from pyscf import scf, mcscf, mp, cc

def HF(mol):
    mf = mol.RHF().run()
    return mf.e_tot


def ooCCSD(mol, active_space, random_runs):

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
            return self.cc.e_tot + ecore, (self.t1, self.t2)

        def make_rdm12(self, ci, norb, nelec):
            t1, t2 = ci
            dm1 = self.cc.make_rdm1(t1=t1,t2=t2)
            dm2 = self.cc.make_rdm2(t1=t1,t2=t2)

            return dm1, dm2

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


def ooMP2(mol, active_space, random_runs):

    rhf = pyscf.scf.RHF(mol).run()
    mo_init_guess = rhf.mo_coeff
    
    class OOMP2(object):
        def kernel(self, h1, h2, norb, nelec, cio=None, ecore=0, **kwargs):
            # Kernel takes the set of integrals from the current set of orbitals
            fakemol = pyscf.M(verbose=0)
            fakemol.nelectron = sum(nelec)
            fake_hf = fakemol.RHF()
            fake_hf._eri = h2
            fake_hf.get_hcore = lambda *args: h1
            fake_hf.get_ovlp = lambda *args: np.eye(norb)
            
            # Build an SCF object fake_hf without SCF iterations to perform MP2
            fake_hf.mo_coeff = np.eye(norb)
            fake_hf.mo_occ = np.zeros(norb)
            fake_hf.mo_occ[:fakemol.nelectron//2] = 2
            self.mp2 = fake_hf.MP2().run()
            return self.mp2.e_tot + ecore, self.mp2.t2
        
        def make_rdm12(self, t2, norb, nelec):
            dm1 = self.mp2.make_rdm1(t2)
            dm2 = self.mp2.make_rdm2(t2)
            return dm1, dm2
    
    energies = []
    
    # Put in the active space all orbitals of the system
    oomp2 = pyscf.mcscf.CASSCF(rhf, ncas = active_space[1], nelecas = active_space[0])
    oomp2.fcisolver = OOMP2()
    # Internal rotation inside the active space needs to be enabled
    oomp2.internal_rotation = True
    #oomp2.kernel()
    oomp2_e_tot, oomp2_e_cas, oomp2_ci, oomp2_mo_coeff, oomp2_mo_energy = oomp2.kernel()
    energies.append(oomp2_e_tot)

    for i in range(random_runs):
        # Put in the active space all orbitals of the system
        oomp2 = pyscf.mcscf.CASSCF(rhf, ncas = active_space[1], nelecas = active_space[0])
        oomp2.fcisolver = OOMP2()
        # Internal rotation inside the active space needs to be enabled
        oomp2.internal_rotation = True
        #oomp2.kernel()
        random_orbs = np.random.rand(len(mo_init_guess),len(mo_init_guess))
        mo_random_orbs = mcscf.project_init_guess(oomp2, random_orbs)
        oomp2_e_tot, oomp2_e_cas, oomp2_ci, oomp2_mo_coeff, oomp2_mo_energy = oomp2.kernel(mo_random_orbs)
        energies.append(oomp2_e_tot)

    #print("ooMP2",[float(energies[i]) for i in range(len(energies))])

    return min(energies)


def CASSCF(mol, active_space, random_runs):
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




