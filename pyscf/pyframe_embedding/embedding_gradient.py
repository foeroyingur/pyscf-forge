#!/usr/bin/env python
# Copyright 2026 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Authors: Jonas Vester
#          Jógvan Magnus Olsen
#

'''
Analytical nuclear gradients for polarizable and electrostatic embedding.
'''

from __future__ import annotations

from functools import reduce

import numpy as np

from pyscf import lib
from pyscf.lib import logger
from pyscf import scf
from pyscf.pyframe_embedding._attach_embedding import (
    _Embedding, _add_embedding_response, _is_uhf_response, CASCIWithEmbedding,
    CASSCFWithEmbedding, PostSCFWithEmbedding, TDSCFWithEmbedding)
from pyscf.pyframe_embedding.embedding import _total_density
from pyscf.grad import rhf as rhf_grad
from pyscf.grad import tdrks as tdrks_grad
from pyscf.grad import tduks as tduks_grad
from pyscf.scf import cphf, ucphf


def make_grad_object(grad_method):
    '''Create a nuclear gradients object including the embedding contributions.

    Args:
        grad_method : the gradients object of an embedding-attached method, or
            the embedding-attached method itself.

    The energy of an SCF or a CASSCF is stationary in everything the
    environment depends on, so its gradient is the gradient of the method in
    the potential plus that of the embedding energy at the converged density,
    whichever the model. The other methods are not stationary in the orbitals,
    and their gradients are taken where the potential does not depend on their
    density -- see FixedPotentialEmbeddingGrad -- and for an excitation, on the
    ground state's density alone -- see TDSCFEmbeddingGrad.
    '''
    if isinstance(grad_method, rhf_grad.GradientsBase):
        base_method = grad_method.base
    else:
        # For symmetry with pyscf.solvent, whose make_grad_object takes the
        # method rather than its gradients object.
        base_method = grad_method
    if not isinstance(base_method, _Embedding):
        raise TypeError('%s does not carry an embedding potential.' % base_method)

    if isinstance(base_method, (scf.hf.SCF, CASSCFWithEmbedding)):
        mixin = EmbeddingGrad
    elif isinstance(base_method, TDSCFWithEmbedding):
        _check_implemented(base_method)
        mixin = TDSCFEmbeddingGrad
    elif isinstance(base_method, (PostSCFWithEmbedding, CASCIWithEmbedding)):
        _check_implemented(base_method)
        mixin = FixedPotentialEmbeddingGrad
    else:
        raise NotImplementedError(
            'Embedding gradients are not implemented for %s.'
            % base_method.__class__.__name__)

    # Build the gradients in vacuum from the bare method, so that any other
    # dynamic corrections on base_method are preserved, then point it back at
    # the embedding-attached method.
    vac_grad = base_method.undo_embedding().Gradients()
    vac_grad.base = base_method
    name = base_method.with_embedding.__class__.__name__ + vac_grad.__class__.__name__
    return lib.set_class(mixin(vac_grad), (mixin, vac_grad.__class__), name)


def _check_implemented(base_method):
    '''Refuse a method whose gradient FixedPotentialEmbeddingGrad cannot give.

    That is one in a potential that follows its own density: a polarizable
    environment that is not frozen. The energy of a correlated method or of
    CASCI is not stationary in the orbitals, so the gradient carries the
    derivative of the density the environment was polarized by, the response
    of the unrelaxed density, which the Z-vector equations of pyscf's
    gradients do not include.

    An excitation is the exception, where the environment is the ground
    state's alone (environment_response off): it follows the ground state
    density, whose response the Z-vector equations do include, and
    TDSCFEmbeddingGrad adds the environment's share. Over RHF, RKS, UHF and UKS, whose grad_elec it
    copies; not over ROHF or ROKS, which have no TDSCF gradients.
    '''
    # The potential is the SCF's: that of a TDSCF method is a copy carrying
    # its own environment_response, and that of a post-SCF method is the
    # SCF's by construction. A CASCI may have been given one of its own, see
    # below.
    with_embedding = getattr(base_method._scf, 'with_embedding', None)
    if with_embedding is None:
        # Only a CASCI can get here: the other attachments refuse a bare SCF.
        raise NotImplementedError(
            'Nuclear gradients of a CASCI in an embedding potential need the '
            'potential on its SCF too, so that the orbitals are those of the '
            'SCF in the potential. Build it as mf.CASCI(...) from the '
            'embedded SCF.')
    if base_method.with_embedding.model is not with_embedding.model:
        raise NotImplementedError(
            'Nuclear gradients of %s need the potential it sees to be the one '
            'its SCF was converged in, as mf.%s(...) makes it.'
            % (base_method.__class__.__name__,
               'CASCI' if isinstance(base_method, CASCIWithEmbedding) else 'TDA'))
    if not _relaxed_ground_state(with_embedding):
        return
    if isinstance(base_method, TDSCFWithEmbedding):
        if base_method.with_embedding.environment_response:
            raise NotImplementedError(
                'Nuclear gradients of an excitation with environment_response '
                'are not implemented: the environment responding to the '
                'transition density adds the derivative of that response, which '
                'the gradient does not carry yet.')
        mf = base_method._scf
        # ROHF and ROKS are RHF to isinstance
        if (not isinstance(mf, (scf.hf.RHF, scf.uhf.UHF))
                or isinstance(mf, scf.rohf.ROHF)):
            raise NotImplementedError(
                'Nuclear gradients of an excitation in a relaxed polarizable '
                'environment are implemented over RHF, RKS, UHF and UKS, not '
                'over %s.' % mf.undo_embedding().__class__.__name__)
        return
    raise NotImplementedError(
        'Nuclear gradients of %s are implemented only in a potential that '
        'does not follow its density: ElectrostaticEmbedding, or a frozen '
        'one. In a relaxed polarizable environment the energy is not '
        'stationary in the density the environment is polarized by, and '
        'the gradient carries its response, which is not implemented.'
        % base_method.__class__.__name__)


def _has_run(method):
    '''Whether a correlated, CASCI or TDSCF method holds a solution.

    Each gradient runs its method when it has none, and that must not happen
    inside FixedPotentialEmbeddingGrad.kernel, where the gradients see the bare
    method: it would be run without the embedding's own kernel, and into a
    view that is thrown away afterwards.
    '''
    for attr in ('t2', 'ci', 'xy'):
        if hasattr(method, attr):
            return getattr(method, attr) is not None
    return True


class EmbeddingGrad:
    _keys = {'de_classical_subsystem', 'de_quantum_subsystem'}

    def __init__(self, grad_method):
        self.__dict__.update(grad_method.__dict__)
        self.de_classical_subsystem = None
        self.de_quantum_subsystem = None

    def undo_embedding(self):
        '''Revert to the gradients of the bare method.'''
        cls = self.__class__
        name_mixin = self.base.with_embedding.__class__.__name__
        obj = lib.view(self, lib.drop_class(cls, EmbeddingGrad, name_mixin))
        del obj.de_classical_subsystem
        del obj.de_quantum_subsystem
        return obj

    def to_gpu(self):
        # See SCFWithEmbedding.to_gpu.
        raise NotImplementedError(
            'Embedding has no GPU implementation. Call '
            '.undo_embedding().to_gpu() to move the bare gradients to the GPU.')

    def kernel(self, *args, dm=None, atmlst=None, **kwargs):
        '''Nuclear gradients of the embedded SCF or CASSCF energy.

        Kwargs:
            dm : the density matrix the embedding contributions are evaluated
                with. Defaults to the density matrix of the converged base
                method.
            atmlst : the atoms the gradients are computed for. Defaults to all
                atoms. Pass it as a keyword argument; the base method picks it
                up through self.atmlst.
        '''
        if dm is None:
            dm = self.base.make_rdm1(ao_repr=True)
        if atmlst is not None:
            self.atmlst = atmlst
        atmlst = self.atmlst

        # The embedding contributions are always evaluated for all atoms
        # and reduced to atmlst afterwards.
        de_classical = kernel(self.base.with_embedding, dm)
        if atmlst is not None:
            de_classical = de_classical[list(atmlst)]
        self.de_classical_subsystem = de_classical
        self.de_quantum_subsystem = super().kernel(*args, **kwargs)
        self.de = self.de_quantum_subsystem + self.de_classical_subsystem

        if self.verbose >= logger.NOTE:
            logger.note(self, '--------------- %s (+%s) gradients ---------------',
                        self.base.__class__.__name__,
                        self.base.with_embedding.__class__.__name__)
            rhf_grad._write(self, self.mol, self.de, self.atmlst)
            logger.note(self, '----------------------------------------------')
        return self.de

    def _finalize(self):
        # disable _finalize. It is called in grad_method.kernel method
        # where self.de was not yet initialized.
        pass


class FixedPotentialEmbeddingGrad:
    '''Nuclear gradients of a method that sees the potential as a fixed operator.

    For a correlated method, CASCI or TDSCF in an ElectrostaticEmbedding, or in
    a frozen one. The potential is then a one-electron operator v(R) like the
    nuclear attraction, and the embedding energy e0(R) + Tr(D v(R)): the
    gradient is that of the method with dv/dR in the derivative of the core
    Hamiltonian, contracted with whatever relaxed density the method's own
    gradient builds, and de0/dR beside the nuclear repulsion.

    pyscf's gradients of these methods take both from the gradients of the SCF
    underneath, `base._scf.nuc_grad_method()`, which is where pyscf.qmmm puts
    its point charges. So for the duration they are given the bare method,
    over a stand-in for its SCF whose gradients carry the two terms, _StandInSCF.
    The bare method rather than this one, since the CAS classes add v to the
    core Hamiltonian of their SCF, which the stand-in already carries. Building
    the relaxed density of each method here instead would repeat every one of
    them.

    The stand-in also answers for the ground state where its environment is
    relaxed, which TDSCFEmbeddingGrad builds on.
    '''

    def __init__(self, grad_method):
        self.__dict__.update(grad_method.__dict__)

    def undo_embedding(self):
        '''Revert to the gradients of the bare method.'''
        cls = self.__class__
        mixin = next(base for base in cls.__bases__
                     if issubclass(base, FixedPotentialEmbeddingGrad))
        name_mixin = self.base.with_embedding.__class__.__name__
        return lib.view(self, lib.drop_class(cls, mixin, name_mixin))

    def to_gpu(self):
        # See SCFWithEmbedding.to_gpu.
        raise NotImplementedError(
            'Embedding has no GPU implementation. Call '
            '.undo_embedding().to_gpu() to move the bare gradients to the GPU.')

    def kernel(self, *args, **kwargs):
        '''Nuclear gradients of the method's energy in the potential.

        The arguments are those of the bare method's gradients.
        '''
        base = self.base
        # again, since the potential may have been swapped or unfrozen since
        # this object was made
        _check_implemented(base)
        if not _has_run(base):
            base.kernel()
        # undo_embedding is a view: the solution is the one base holds
        bare = base.undo_embedding()
        bare._scf = _stand_in_scf(base._scf)
        with lib.temporary_env(self, base=bare):
            return super().kernel(*args, **kwargs)


class TDSCFEmbeddingGrad(FixedPotentialEmbeddingGrad):
    '''Nuclear gradients of an excitation, the ground state's environment relaxed.

    Without environment_response: the excitation sees the environment the
    ground state polarized, as a fixed operator, but the ground state itself is a functional
    of the environment's response, and the orbitals the excitation is built on
    respond to the nuclei with it. Three of the terms this adds come from the
    stand-in as they do for a fixed potential: the derivative of the potential,
    at the ground state density, in that of the core Hamiltonian; the rest of
    the ground state's embedding gradient beside the nuclear repulsion; and the
    environment's response in the orbital Hessian of the Z-vector equations.

    The fourth is not reachable from outside pyscf's grad_elec: the excitation
    energy depends on the ground state density through the environment's
    potential as it does through the Coulomb one, which puts the environment's
    response to the difference density into the right-hand side of the Z-vector
    equations and into the energy-weighted density. _tdrhf_grad_elec,
    _tdrks_grad_elec, _tduhf_grad_elec and _tduks_grad_elec are pyscf's with
    that one term added, as pyscf.solvent does for PCM; see
    _check_implemented for the references they cover.
    '''

    def grad_elec(self, xy, singlet, atmlst=None):
        # called inside kernel, where base is the bare method over the stand-in
        mf = self.base._scf
        if not _relaxed_ground_state(mf.with_embedding):
            return super().grad_elec(xy, singlet, atmlst)
        kohn_sham = isinstance(mf, scf.hf.KohnShamDFT)
        if isinstance(mf, scf.uhf.UHF):
            # an unrestricted excitation has no singlet to choose
            grad_elec = _tduks_grad_elec if kohn_sham else _tduhf_grad_elec
            return grad_elec(self, xy, atmlst, self.max_memory, self.verbose)
        grad_elec = _tdrks_grad_elec if kohn_sham else _tdrhf_grad_elec
        return grad_elec(self, xy, singlet, atmlst, self.max_memory, self.verbose)


def _relaxed_ground_state(embedding_obj):
    '''Whether the environment responds to the ground state density.'''
    return embedding_obj.polarizable and not embedding_obj.frozen


def _stand_in_scf(mf):
    '''The stand-in for an embedded SCF, see _StandInSCF.'''
    bare = mf.undo_embedding()
    name = mf.with_embedding.__class__.__name__ + bare.__class__.__name__
    return lib.set_class(_StandInSCF(bare, mf.with_embedding),
                         (_StandInSCF, bare.__class__), name)


class _StandInSCF:
    '''An embedded SCF as the gradients of the methods built on it need to see it.

    The stand-in FixedPotentialEmbeddingGrad hands a method's gradients for its
    SCF: the same orbitals and the same Fock matrix, with the potential in the
    core Hamiltonian and none in get_veff. get_veff of the embedded SCF would
    hand each response density the gradients build to the embedding's kernel,
    which stores the energy of it on the embedding.

    Its response function is that of the ground state, the environment's
    response included where there is one: the orbitals were converged with
    the environment following their density, so their response to the nuclei
    is too. That is environment_response, set on a shallow copy of the
    embedding so that the flag stays out of the SCF's, as for TDSCF. A frozen
    or electrostatic environment does not respond, and adds nothing.

    Its gradients add the derivative of the potential to that of the core
    Hamiltonian, and the gradient of the rest of the embedding energy to that
    of the nuclear repulsion. pyscf's gradients ask for a new SCF gradients
    object for each, so both are computed once and kept here.
    '''

    def __init__(self, mf, embedding_obj):
        self.__dict__.update(mf.__dict__)
        self.with_embedding = embedding_obj.copy()
        self.with_embedding.environment_response = True
        self._embedding_derivatives = None

    def get_hcore(self, mol=None):
        return super().get_hcore(mol) + self.with_embedding.v

    def gen_response(self, *args, **kwargs):
        return _add_embedding_response(
            super().gen_response(*args, **kwargs), self.with_embedding,
            _is_uhf_response(self), args, kwargs)

    def embedding_derivatives(self):
        '''(dv/dR, de0/dR), of shapes (natm, 3, nao, nao) and (natm, 3).'''
        if self._embedding_derivatives is None:
            self._embedding_derivatives = _potential_derivatives(
                self.with_embedding, self.make_rdm1())
        return self._embedding_derivatives

    def nuc_grad_method(self):
        grad = super().nuc_grad_method()
        return lib.set_class(_StandInSCFGrad(grad),
                             (_StandInSCFGrad, grad.__class__))

    Gradients = nuc_grad_method


class _StandInSCFGrad:
    '''The gradients of _StandInSCF, i.e. the hooks the methods' gradients call.'''

    def __init__(self, grad_method):
        self.__dict__.update(grad_method.__dict__)

    def hcore_generator(self, mol=None):
        hcore_deriv = super().hcore_generator(mol)
        fock_derivatives = self.base.embedding_derivatives()[0]

        def hcore_and_potential_deriv(atm_id):
            return hcore_deriv(atm_id) + fock_derivatives[atm_id]
        return hcore_and_potential_deriv

    def grad_nuc(self, mol=None, atmlst=None):
        de0 = self.base.embedding_derivatives()[1]
        if atmlst is not None:
            de0 = de0[list(atmlst)]
        return super().grad_nuc(mol, atmlst) + de0


def _potential_derivatives(embedding_obj, dm):
    '''The derivatives of the potential at the ground state density.

    Args:
        dm : the density of the SCF, closed-shell or a pair of spin blocks.

    Returns:
        dv/dR, (natm, 3, nao, nao), and de0/dR, (natm, 3), where e0 is the
        embedding energy less the interaction of the density with the
        potential, e(D) - Tr(D v): what the gradient of a method adds where its
        own contracts dv/dR with its density. Both at fixed density, D the
        ground state's -- the frozen density for a frozen model, whose energy
        is linear in D, so that e0 is the same for every D.

    The potential a frozen model holds is that of the relaxed model at the
    density it is frozen at, and so are its derivatives: PyFraME's
    fock_derivatives of a frozen model gives them whatever density it is
    handed, from the same response of the induced dipoles to the nuclei that
    the frozen gradient solves for.
    '''
    if embedding_obj.frozen:
        dm = embedding_obj.model.density_matrix
        gradient = embedding_obj.gradient(dm)
        fock_derivatives = embedding_obj.fock_derivatives()
    else:
        dm = _total_density(dm)
        gradient = embedding_obj.gradient(dm)
        fock_derivatives = embedding_obj.fock_derivatives(
            dm if embedding_obj.polarizable else None)
    return fock_derivatives, gradient - np.einsum('axij,ij->ax', fock_derivatives, dm)


def _is_hybrid_xc(ni, xc_code):
    '''NumInt.is_hybrid_xc, which the copied Kohn-Sham grad_elecs call, for pyscf 2.14 too.

    pyscf 2.15 asks the NumInt object rather than libxc whether a functional
    is a hybrid, so that a NumInt with hybrid_coeff or rsh_coeff of its own
    is answered by them (pyscf #3396). pyscf 2.14's NumInt has no
    is_hybrid_xc, but has both of those, which are all that 2.15's reads; for
    the functionals libxc knows, the answer is libxc's in either version.
    '''
    if hasattr(ni, 'is_hybrid_xc'):
        return ni.is_hybrid_xc(xc_code)
    if xc_code is None:
        return False
    return ni.rsh_coeff(xc_code) != (0, 0, 0) or ni.hybrid_coeff(xc_code) != 0


# Adapted from pyscf/grad/tdrhf.py of pyscf 2.15.1, by Qiming Sun.
def _tdrhf_grad_elec(td_grad, x_y, singlet=True, atmlst=None,
              max_memory=2000, verbose=logger.INFO):
    '''grad.tdrhf.grad_elec of pyscf 2.15, with the environment's response added.

    Copied rather than wrapped, since the term is added inside, where the
    excitation energy's dependence on the ground state density is built: next
    to the Coulomb potential of the difference density, the potential of the
    dipoles that density induces, B(D). Like the Coulomb one, it enters the
    right-hand side of the Z-vector equations and the occupied block of the
    energy-weighted density. It is the one line marked EMBEDDING; everything
    else is pyscf's, numpy written np, and is to be kept so, so that it can be
    diffed against the original. See TDSCFEmbeddingGrad for the other terms,
    which reach this through the stand-in SCF.
    '''
    log = logger.new_logger(td_grad, verbose)
    time0 = logger.process_clock(), logger.perf_counter()

    assert td_grad.base.frozen is None

    mol = td_grad.mol
    mf = td_grad.base._scf
    mo_coeff = mf.mo_coeff
    mo_energy = mf.mo_energy
    mo_occ = mf.mo_occ
    nao, nmo = mo_coeff.shape
    nocc = (mo_occ>0).sum()
    nvir = nmo - nocc
    x, y = x_y
    xpy = (x+y).reshape(nocc,nvir).T
    xmy = (x-y).reshape(nocc,nvir).T
    orbv = mo_coeff[:,nocc:]
    orbo = mo_coeff[:,:nocc]

    dvv = np.einsum('ai,bi->ab', xpy, xpy) + np.einsum('ai,bi->ab', xmy, xmy)
    doo =-np.einsum('ai,aj->ij', xpy, xpy) - np.einsum('ai,aj->ij', xmy, xmy)
    dmxpy = reduce(np.dot, (orbv, xpy, orbo.T))
    dmxmy = reduce(np.dot, (orbv, xmy, orbo.T))
    dmzoo = reduce(np.dot, (orbo, doo, orbo.T))
    dmzoo+= reduce(np.dot, (orbv, dvv, orbv.T))

    vj, vk = mf.get_jk(mol, (dmzoo, dmxpy+dmxpy.T, dmxmy-dmxmy.T), hermi=0)
    # EMBEDDING: the environment's response to the difference density, which
    # the ground state energy -- and with it this one -- is a functional of
    # through the potential, as through vj. Not to the transition densities:
    # the excitation sees the environment the ground state polarized.
    vj[0] += mf.with_embedding.response(dmzoo)
    veff0doo = vj[0] * 2 - vk[0]
    wvo = reduce(np.dot, (orbv.T, veff0doo, orbo)) * 2
    if singlet:
        veff = vj[1] * 2 - vk[1]
    else:
        veff = -vk[1]
    veff0mop = reduce(np.dot, (mo_coeff.T, veff, mo_coeff))
    wvo -= np.einsum('ki,ai->ak', veff0mop[:nocc,:nocc], xpy) * 2
    wvo += np.einsum('ac,ai->ci', veff0mop[nocc:,nocc:], xpy) * 2
    veff = -vk[2]
    veff0mom = reduce(np.dot, (mo_coeff.T, veff, mo_coeff))
    wvo -= np.einsum('ki,ai->ak', veff0mom[:nocc,:nocc], xmy) * 2
    wvo += np.einsum('ac,ai->ci', veff0mom[nocc:,nocc:], xmy) * 2

    # set singlet=None, generate function for CPHF type response kernel
    vresp = mf.gen_response(singlet=None, hermi=1,
                            with_nlc=not td_grad.base.exclude_nlc)
    def fvind(x):  # For singlet, closed shell ground state
        dm = reduce(np.dot, (orbv, x.reshape(nvir,nocc)*2, orbo.T))
        v1ao = vresp(dm+dm.T)
        return reduce(np.dot, (orbv.T, v1ao, orbo)).ravel()
    z1 = cphf.solve(fvind, mo_energy, mo_occ, wvo,
                    max_cycle=td_grad.cphf_max_cycle,
                    tol=td_grad.cphf_conv_tol)[0]
    z1 = z1.reshape(nvir,nocc)
    time1 = log.timer('Z-vector using CPHF solver', *time0)

    z1ao = reduce(np.dot, (orbv, z1, orbo.T))
    veff = vresp(z1ao+z1ao.T)

    im0 = np.zeros((nmo,nmo))
    im0[:nocc,:nocc] = reduce(np.dot, (orbo.T, veff0doo+veff, orbo))
    im0[:nocc,:nocc]+= np.einsum('ak,ai->ki', veff0mop[nocc:,:nocc], xpy)
    im0[:nocc,:nocc]+= np.einsum('ak,ai->ki', veff0mom[nocc:,:nocc], xmy)
    im0[nocc:,nocc:] = np.einsum('ci,ai->ac', veff0mop[nocc:,:nocc], xpy)
    im0[nocc:,nocc:]+= np.einsum('ci,ai->ac', veff0mom[nocc:,:nocc], xmy)
    im0[nocc:,:nocc] = np.einsum('ki,ai->ak', veff0mop[:nocc,:nocc], xpy)*2
    im0[nocc:,:nocc]+= np.einsum('ki,ai->ak', veff0mom[:nocc,:nocc], xmy)*2

    zeta = lib.direct_sum('i+j->ij', mo_energy, mo_energy) * .5
    zeta[nocc:,:nocc] = mo_energy[:nocc]
    zeta[:nocc,nocc:] = mo_energy[nocc:]
    dm1 = np.zeros((nmo,nmo))
    dm1[:nocc,:nocc] = doo
    dm1[nocc:,nocc:] = dvv
    dm1[nocc:,:nocc] = z1
    dm1[:nocc,:nocc] += np.eye(nocc)*2 # for ground state
    im0 = reduce(np.dot, (mo_coeff, im0+zeta*dm1, mo_coeff.T))

    # Initialize hcore_deriv with the underlying SCF object because some
    # extensions (e.g. QM/MM, solvent) modifies the SCF object only.
    mf_grad = td_grad.base._scf.nuc_grad_method()
    hcore_deriv = mf_grad.hcore_generator(mol)
    s1 = mf_grad.get_ovlp(mol)

    dmz1doo = z1ao + dmzoo
    oo0 = reduce(np.dot, (orbo, orbo.T))
    vj, vk = td_grad.get_jk(mol, (oo0, dmz1doo+dmz1doo.T, dmxpy+dmxpy.T,
                                  dmxmy-dmxmy.T))
    vj = vj.reshape(-1,3,nao,nao)
    vk = vk.reshape(-1,3,nao,nao)
    vhf1 = -vk
    if singlet:
        vhf1 += vj * 2
    else:
        vhf1[:2] += vj[:2]*2
    time1 = log.timer('2e AO integral derivatives', *time1)

    if atmlst is None:
        atmlst = range(mol.natm)
    offsetdic = mol.offset_nr_by_atom()
    de = np.zeros((len(atmlst),3))
    for k, ia in enumerate(atmlst):
        shl0, shl1, p0, p1 = offsetdic[ia]

        # Ground state gradients
        h1ao = hcore_deriv(ia)
        h1ao[:,p0:p1]   += vhf1[0,:,p0:p1]
        h1ao[:,:,p0:p1] += vhf1[0,:,p0:p1].transpose(0,2,1)
        # oo0*2 for doubly occupied orbitals
        de[k] = np.einsum('xpq,pq->x', h1ao, oo0) * 2
        de[k] += np.einsum('xpq,pq->x', h1ao, dmz1doo)

        de[k] -= np.einsum('xpq,pq->x', s1[:,p0:p1], im0[p0:p1])
        de[k] -= np.einsum('xqp,pq->x', s1[:,p0:p1], im0[:,p0:p1])

        de[k] += np.einsum('xij,ij->x', vhf1[1,:,p0:p1], oo0[p0:p1])
        de[k] += np.einsum('xij,ij->x', vhf1[2,:,p0:p1], dmxpy[p0:p1,:]) * 2
        de[k] += np.einsum('xij,ij->x', vhf1[3,:,p0:p1], dmxmy[p0:p1,:]) * 2
        de[k] += np.einsum('xji,ij->x', vhf1[2,:,p0:p1], dmxpy[:,p0:p1]) * 2
        de[k] -= np.einsum('xji,ij->x', vhf1[3,:,p0:p1], dmxmy[:,p0:p1]) * 2

        de[k] += td_grad.extra_force(ia, locals())

    log.timer('TDHF nuclear gradients', *time0)
    return de


# Adapted from pyscf/grad/tdrks.py of pyscf 2.15.1, by Qiming Sun.
def _tdrks_grad_elec(td_grad, x_y, singlet=True, atmlst=None,
              max_memory=2000, verbose=logger.INFO):
    '''grad.tdrks.grad_elec of pyscf 2.15, with the environment's response added.

    As _tdrhf_grad_elec, which says why it is a copy: the one term is added in
    each of the two branches, hybrid and not, next to the Coulomb potential of
    the difference density, marked EMBEDDING. Besides numpy written np,
    _contract_xc_kernel is called from where it is defined, tdrks_grad, and
    ni.is_hybrid_xc through _is_hybrid_xc, which answers for pyscf 2.14 too.
    '''
    log = logger.new_logger(td_grad, verbose)
    time0 = logger.process_clock(), logger.perf_counter()

    assert td_grad.base.frozen is None

    mol = td_grad.mol
    mf = td_grad.base._scf
    mo_coeff = mf.mo_coeff
    mo_energy = mf.mo_energy
    mo_occ = mf.mo_occ
    nao, nmo = mo_coeff.shape
    nocc = (mo_occ>0).sum()
    nvir = nmo - nocc
    x, y = x_y
    xpy = (x+y).reshape(nocc,nvir).T
    xmy = (x-y).reshape(nocc,nvir).T
    orbv = mo_coeff[:,nocc:]
    orbo = mo_coeff[:,:nocc]

    dvv = np.einsum('ai,bi->ab', xpy, xpy) + np.einsum('ai,bi->ab', xmy, xmy)
    doo =-np.einsum('ai,aj->ij', xpy, xpy) - np.einsum('ai,aj->ij', xmy, xmy)
    dmxpy = reduce(np.dot, (orbv, xpy, orbo.T))
    dmxmy = reduce(np.dot, (orbv, xmy, orbo.T))
    dmzoo = reduce(np.dot, (orbo, doo, orbo.T))
    dmzoo+= reduce(np.dot, (orbv, dvv, orbv.T))

    mem_now = lib.current_memory()[0]
    max_memory = max(2000, td_grad.max_memory*.9-mem_now)

    ni = mf._numint
    ni.libxc.test_deriv_order(mf.xc, 3, raise_error=True)
    omega, alpha, hyb = ni.rsh_and_hybrid_coeff(mf.xc, mol.spin)
    f1vo, f1oo, vxc1, k1ao = \
            tdrks_grad._contract_xc_kernel(td_grad, mf.xc, dmxpy,
                                dmzoo, True, True, singlet, max_memory)

    if _is_hybrid_xc(ni, mf.xc):
        dm = (dmzoo, dmxpy+dmxpy.T, dmxmy-dmxmy.T)
        vj, vk = mf.get_jk(mol, dm, hermi=0)
        # EMBEDDING: see _tdrhf_grad_elec.
        vj[0] += mf.with_embedding.response(dmzoo)
        vk *= hyb
        if omega != 0:
            vk += mf.get_k(mol, dm, hermi=0, omega=omega) * (alpha-hyb)
        veff0doo = vj[0] * 2 - vk[0] + f1oo[0] + k1ao[0] * 2
        wvo = reduce(np.dot, (orbv.T, veff0doo, orbo)) * 2
        if singlet:
            veff = vj[1] * 2 - vk[1] + f1vo[0] * 2
        else:
            veff = f1vo[0] - vk[1]
        veff0mop = reduce(np.dot, (mo_coeff.T, veff, mo_coeff))
        wvo -= np.einsum('ki,ai->ak', veff0mop[:nocc,:nocc], xpy) * 2
        wvo += np.einsum('ac,ai->ci', veff0mop[nocc:,nocc:], xpy) * 2
        veff = -vk[2]
        veff0mom = reduce(np.dot, (mo_coeff.T, veff, mo_coeff))
        wvo -= np.einsum('ki,ai->ak', veff0mom[:nocc,:nocc], xmy) * 2
        wvo += np.einsum('ac,ai->ci', veff0mom[nocc:,nocc:], xmy) * 2
    else:
        vj = mf.get_j(mol, (dmzoo, dmxpy+dmxpy.T), hermi=1)
        # EMBEDDING: see _tdrhf_grad_elec.
        vj[0] += mf.with_embedding.response(dmzoo)
        veff0doo = vj[0] * 2 + f1oo[0] + k1ao[0] * 2
        wvo = reduce(np.dot, (orbv.T, veff0doo, orbo)) * 2
        if singlet:
            veff = vj[1] * 2 + f1vo[0] * 2
        else:
            veff = f1vo[0]
        veff0mop = reduce(np.dot, (mo_coeff.T, veff, mo_coeff))
        wvo -= np.einsum('ki,ai->ak', veff0mop[:nocc,:nocc], xpy) * 2
        wvo += np.einsum('ac,ai->ci', veff0mop[nocc:,nocc:], xpy) * 2
        veff0mom = np.zeros((nmo,nmo))

    # set singlet=None, generate function for CPHF type response kernel
    vresp = mf.gen_response(singlet=None, hermi=1,
                            with_nlc=not td_grad.base.exclude_nlc)
    def fvind(x):
        dm = reduce(np.dot, (orbv, x.reshape(nvir,nocc)*2, orbo.T))
        v1ao = vresp(dm+dm.T)
        return reduce(np.dot, (orbv.T, v1ao, orbo)).ravel()
    z1 = cphf.solve(fvind, mo_energy, mo_occ, wvo,
                    max_cycle=td_grad.cphf_max_cycle,
                    tol=td_grad.cphf_conv_tol)[0]
    z1 = z1.reshape(nvir,nocc)
    time1 = log.timer('Z-vector using CPHF solver', *time0)

    z1ao = reduce(np.dot, (orbv, z1, orbo.T))
    veff = vresp(z1ao+z1ao.T)

    im0 = np.zeros((nmo,nmo))
    im0[:nocc,:nocc] = reduce(np.dot, (orbo.T, veff0doo+veff, orbo))
    im0[:nocc,:nocc]+= np.einsum('ak,ai->ki', veff0mop[nocc:,:nocc], xpy)
    im0[:nocc,:nocc]+= np.einsum('ak,ai->ki', veff0mom[nocc:,:nocc], xmy)
    im0[nocc:,nocc:] = np.einsum('ci,ai->ac', veff0mop[nocc:,:nocc], xpy)
    im0[nocc:,nocc:]+= np.einsum('ci,ai->ac', veff0mom[nocc:,:nocc], xmy)
    im0[nocc:,:nocc] = np.einsum('ki,ai->ak', veff0mop[:nocc,:nocc], xpy)*2
    im0[nocc:,:nocc]+= np.einsum('ki,ai->ak', veff0mom[:nocc,:nocc], xmy)*2

    zeta = lib.direct_sum('i+j->ij', mo_energy, mo_energy) * .5
    zeta[nocc:,:nocc] = mo_energy[:nocc]
    zeta[:nocc,nocc:] = mo_energy[nocc:]
    dm1 = np.zeros((nmo,nmo))
    dm1[:nocc,:nocc] = doo
    dm1[nocc:,nocc:] = dvv
    dm1[nocc:,:nocc] = z1
    dm1[:nocc,:nocc] += np.eye(nocc)*2 # for ground state
    im0 = reduce(np.dot, (mo_coeff, im0+zeta*dm1, mo_coeff.T))

    # Initialize hcore_deriv with the underlying SCF object because some
    # extensions (e.g. QM/MM, solvent) modifies the SCF object only.
    mf_grad = td_grad.base._scf.nuc_grad_method()
    hcore_deriv = mf_grad.hcore_generator(mol)
    s1 = mf_grad.get_ovlp(mol)

    dmz1doo = z1ao + dmzoo
    oo0 = reduce(np.dot, (orbo, orbo.T))
    if _is_hybrid_xc(ni, mf.xc):
        dm = (oo0, dmz1doo+dmz1doo.T, dmxpy+dmxpy.T, dmxmy-dmxmy.T)
        vj, vk = td_grad.get_jk(mol, dm)
        vk *= hyb
        if omega != 0:
            vk += td_grad.get_k(mol, dm, omega=omega) * (alpha-hyb)
        vj = vj.reshape(-1,3,nao,nao)
        vk = vk.reshape(-1,3,nao,nao)
        veff1 = -vk
        if singlet:
            veff1 += vj * 2
        else:
            veff1[:2] += vj[:2] * 2
    else:
        vj = td_grad.get_j(mol, (oo0, dmz1doo+dmz1doo.T, dmxpy+dmxpy.T))
        vj = vj.reshape(-1,3,nao,nao)
        veff1 = np.zeros((4,3,nao,nao))
        if singlet:
            veff1[:3] = vj * 2
        else:
            veff1[:2] = vj[:2] * 2

    fxcz1 = tdrks_grad._contract_xc_kernel(td_grad, mf.xc, z1ao, None,
                                False, False, True, max_memory)[0]

    veff1[0] += vxc1[1:]
    veff1[1] +=(f1oo[1:] + fxcz1[1:] + k1ao[1:]*2)*2 # *2 for dmz1doo+dmz1oo.T
    if singlet:
        veff1[2] += f1vo[1:] * 2
    else:
        veff1[2] += f1vo[1:]
    time1 = log.timer('2e AO integral derivatives', *time1)

    if atmlst is None:
        atmlst = range(mol.natm)
    offsetdic = mol.offset_nr_by_atom()
    de = np.zeros((len(atmlst),3))
    for k, ia in enumerate(atmlst):
        shl0, shl1, p0, p1 = offsetdic[ia]

        # Ground state gradients
        h1ao = hcore_deriv(ia)
        h1ao[:,p0:p1]   += veff1[0,:,p0:p1]
        h1ao[:,:,p0:p1] += veff1[0,:,p0:p1].transpose(0,2,1)
        # oo0*2 for doubly occupied orbitals
        e1  = np.einsum('xpq,pq->x', h1ao, oo0) * 2

        e1 += np.einsum('xpq,pq->x', h1ao, dmz1doo)
        e1 -= np.einsum('xpq,pq->x', s1[:,p0:p1], im0[p0:p1])
        e1 -= np.einsum('xqp,pq->x', s1[:,p0:p1], im0[:,p0:p1])

        e1 += np.einsum('xij,ij->x', veff1[1,:,p0:p1], oo0[p0:p1])
        e1 += np.einsum('xij,ij->x', veff1[2,:,p0:p1], dmxpy[p0:p1,:]) * 2
        e1 += np.einsum('xji,ij->x', veff1[2,:,p0:p1], dmxpy[:,p0:p1]) * 2
        e1 += np.einsum('xij,ij->x', veff1[3,:,p0:p1], dmxmy[p0:p1,:]) * 2
        e1 -= np.einsum('xji,ij->x', veff1[3,:,p0:p1], dmxmy[:,p0:p1]) * 2

        e1 += td_grad.extra_force(ia, locals())

        de[k] = e1

    log.timer('TDRKS nuclear gradients', *time0)
    return de


# Adapted from pyscf/grad/tduhf.py of pyscf 2.15.1, by Qiming Sun.
def _tduhf_grad_elec(td_grad, x_y, atmlst=None, max_memory=2000, verbose=logger.INFO):
    '''grad.tduhf.grad_elec of pyscf 2.15, with the environment's response added.

    As _tdrhf_grad_elec, which says why it is a copy. The term is that of the
    total difference density, alpha and beta, on the alpha block of vj, from
    where it reaches the Fock matrices of both spins, as in pyscf.solvent. It
    is the one line marked EMBEDDING; besides it, numpy is written np.
    '''
    log = logger.new_logger(td_grad, verbose)
    time0 = logger.process_clock(), logger.perf_counter()

    mol = td_grad.mol
    mf = td_grad.base._scf
    mo_coeff = mf.mo_coeff
    mo_energy = mf.mo_energy
    mo_occ = mf.mo_occ
    occidxa = np.where(mo_occ[0]>0)[0]
    occidxb = np.where(mo_occ[1]>0)[0]
    viridxa = np.where(mo_occ[0]==0)[0]
    viridxb = np.where(mo_occ[1]==0)[0]
    nocca = len(occidxa)
    noccb = len(occidxb)
    nvira = len(viridxa)
    nvirb = len(viridxb)
    orboa = mo_coeff[0][:,occidxa]
    orbob = mo_coeff[1][:,occidxb]
    orbva = mo_coeff[0][:,viridxa]
    orbvb = mo_coeff[1][:,viridxb]
    nao = mo_coeff[0].shape[0]
    nmoa = nocca + nvira
    nmob = noccb + nvirb

    (xa, xb), (ya, yb) = x_y
    xpya = (xa+ya).reshape(nocca,nvira).T
    xpyb = (xb+yb).reshape(noccb,nvirb).T
    xmya = (xa-ya).reshape(nocca,nvira).T
    xmyb = (xb-yb).reshape(noccb,nvirb).T

    dvva = np.einsum('ai,bi->ab', xpya, xpya) + np.einsum('ai,bi->ab', xmya, xmya)
    dvvb = np.einsum('ai,bi->ab', xpyb, xpyb) + np.einsum('ai,bi->ab', xmyb, xmyb)
    dooa =-np.einsum('ai,aj->ij', xpya, xpya) - np.einsum('ai,aj->ij', xmya, xmya)
    doob =-np.einsum('ai,aj->ij', xpyb, xpyb) - np.einsum('ai,aj->ij', xmyb, xmyb)
    dmxpya = reduce(np.dot, (orbva, xpya, orboa.T))
    dmxpyb = reduce(np.dot, (orbvb, xpyb, orbob.T))
    dmxmya = reduce(np.dot, (orbva, xmya, orboa.T))
    dmxmyb = reduce(np.dot, (orbvb, xmyb, orbob.T))
    dmzooa = reduce(np.dot, (orboa, dooa, orboa.T))
    dmzoob = reduce(np.dot, (orbob, doob, orbob.T))
    dmzooa+= reduce(np.dot, (orbva, dvva, orbva.T))
    dmzoob+= reduce(np.dot, (orbvb, dvvb, orbvb.T))

    vj, vk = mf.get_jk(mol, (dmzooa, dmxpya+dmxpya.T, dmxmya-dmxmya.T,
                             dmzoob, dmxpyb+dmxpyb.T, dmxmyb-dmxmyb.T), hermi=0)
    vj = vj.reshape(2,3,nao,nao)
    vk = vk.reshape(2,3,nao,nao)
    # EMBEDDING: see _tdrhf_grad_elec. The total difference density, whose
    # potential reaches both spins through vj[0,0].
    vj[0,0] += mf.with_embedding.response(dmzooa + dmzoob)
    veff0doo = vj[0,0]+vj[1,0] - vk[:,0]
    wvoa = reduce(np.dot, (orbva.T, veff0doo[0], orboa)) * 2
    wvob = reduce(np.dot, (orbvb.T, veff0doo[1], orbob)) * 2
    veff = vj[0,1]+vj[1,1] - vk[:,1]
    veff0mopa = reduce(np.dot, (mo_coeff[0].T, veff[0], mo_coeff[0]))
    veff0mopb = reduce(np.dot, (mo_coeff[1].T, veff[1], mo_coeff[1]))
    wvoa -= np.einsum('ki,ai->ak', veff0mopa[:nocca,:nocca], xpya) * 2
    wvob -= np.einsum('ki,ai->ak', veff0mopb[:noccb,:noccb], xpyb) * 2
    wvoa += np.einsum('ac,ai->ci', veff0mopa[nocca:,nocca:], xpya) * 2
    wvob += np.einsum('ac,ai->ci', veff0mopb[noccb:,noccb:], xpyb) * 2
    veff = -vk[:,2]
    veff0moma = reduce(np.dot, (mo_coeff[0].T, veff[0], mo_coeff[0]))
    veff0momb = reduce(np.dot, (mo_coeff[1].T, veff[1], mo_coeff[1]))
    wvoa -= np.einsum('ki,ai->ak', veff0moma[:nocca,:nocca], xmya) * 2
    wvob -= np.einsum('ki,ai->ak', veff0momb[:noccb,:noccb], xmyb) * 2
    wvoa += np.einsum('ac,ai->ci', veff0moma[nocca:,nocca:], xmya) * 2
    wvob += np.einsum('ac,ai->ci', veff0momb[noccb:,noccb:], xmyb) * 2

    vresp = mf.gen_response(hermi=1, with_nlc=not td_grad.base.exclude_nlc)
    def fvind(x):
        dm1 = np.empty((2,nao,nao))
        xa = x[0,:nvira*nocca].reshape(nvira,nocca)
        xb = x[0,nvira*nocca:].reshape(nvirb,noccb)
        dma = reduce(np.dot, (orbva, xa, orboa.T))
        dmb = reduce(np.dot, (orbvb, xb, orbob.T))
        dm1[0] = dma + dma.T
        dm1[1] = dmb + dmb.T
        v1 = vresp(dm1)
        v1a = reduce(np.dot, (orbva.T, v1[0], orboa))
        v1b = reduce(np.dot, (orbvb.T, v1[1], orbob))
        return np.hstack((v1a.ravel(), v1b.ravel()))
    z1a, z1b = ucphf.solve(fvind, mo_energy, mo_occ, (wvoa,wvob),
                           max_cycle=td_grad.cphf_max_cycle,
                           tol=td_grad.cphf_conv_tol)[0]
    time1 = log.timer('Z-vector using UCPHF solver', *time0)

    z1ao = np.empty((2,nao,nao))
    z1ao[0] = reduce(np.dot, (orbva, z1a, orboa.T))
    z1ao[1] = reduce(np.dot, (orbvb, z1b, orbob.T))
    veff = vresp((z1ao+z1ao.transpose(0,2,1)) * .5)

    im0a = np.zeros((nmoa,nmoa))
    im0b = np.zeros((nmob,nmob))
    im0a[:nocca,:nocca] = reduce(np.dot, (orboa.T, veff0doo[0]+veff[0], orboa)) * .5
    im0b[:noccb,:noccb] = reduce(np.dot, (orbob.T, veff0doo[1]+veff[1], orbob)) * .5
    im0a[:nocca,:nocca]+= np.einsum('ak,ai->ki', veff0mopa[nocca:,:nocca], xpya) * .5
    im0b[:noccb,:noccb]+= np.einsum('ak,ai->ki', veff0mopb[noccb:,:noccb], xpyb) * .5
    im0a[:nocca,:nocca]+= np.einsum('ak,ai->ki', veff0moma[nocca:,:nocca], xmya) * .5
    im0b[:noccb,:noccb]+= np.einsum('ak,ai->ki', veff0momb[noccb:,:noccb], xmyb) * .5
    im0a[nocca:,nocca:] = np.einsum('ci,ai->ac', veff0mopa[nocca:,:nocca], xpya) * .5
    im0b[noccb:,noccb:] = np.einsum('ci,ai->ac', veff0mopb[noccb:,:noccb], xpyb) * .5
    im0a[nocca:,nocca:]+= np.einsum('ci,ai->ac', veff0moma[nocca:,:nocca], xmya) * .5
    im0b[noccb:,noccb:]+= np.einsum('ci,ai->ac', veff0momb[noccb:,:noccb], xmyb) * .5
    im0a[nocca:,:nocca] = np.einsum('ki,ai->ak', veff0mopa[:nocca,:nocca], xpya)
    im0b[noccb:,:noccb] = np.einsum('ki,ai->ak', veff0mopb[:noccb,:noccb], xpyb)
    im0a[nocca:,:nocca]+= np.einsum('ki,ai->ak', veff0moma[:nocca,:nocca], xmya)
    im0b[noccb:,:noccb]+= np.einsum('ki,ai->ak', veff0momb[:noccb,:noccb], xmyb)

    zeta_a = (mo_energy[0][:,None] + mo_energy[0]) * .5
    zeta_b = (mo_energy[1][:,None] + mo_energy[1]) * .5
    zeta_a[nocca:,:nocca] = mo_energy[0][:nocca]
    zeta_b[noccb:,:noccb] = mo_energy[1][:noccb]
    zeta_a[:nocca,nocca:] = mo_energy[0][nocca:]
    zeta_b[:noccb,noccb:] = mo_energy[1][noccb:]
    dm1a = np.zeros((nmoa,nmoa))
    dm1b = np.zeros((nmob,nmob))
    dm1a[:nocca,:nocca] = dooa * .5
    dm1b[:noccb,:noccb] = doob * .5
    dm1a[nocca:,nocca:] = dvva * .5
    dm1b[noccb:,noccb:] = dvvb * .5
    dm1a[nocca:,:nocca] = z1a * .5
    dm1b[noccb:,:noccb] = z1b * .5
    dm1a[:nocca,:nocca] += np.eye(nocca) # for ground state
    dm1b[:noccb,:noccb] += np.eye(noccb)
    im0a = reduce(np.dot, (mo_coeff[0], im0a+zeta_a*dm1a, mo_coeff[0].T))
    im0b = reduce(np.dot, (mo_coeff[1], im0b+zeta_b*dm1b, mo_coeff[1].T))
    im0 = im0a + im0b

    # Initialize hcore_deriv with the underlying SCF object because some
    # extensions (e.g. QM/MM, solvent) modifies the SCF object only.
    mf_grad = td_grad.base._scf.nuc_grad_method()
    hcore_deriv = mf_grad.hcore_generator(mol)
    s1 = mf_grad.get_ovlp(mol)

    dmz1dooa = z1ao[0] + dmzooa
    dmz1doob = z1ao[1] + dmzoob
    oo0a = reduce(np.dot, (orboa, orboa.T))
    oo0b = reduce(np.dot, (orbob, orbob.T))
    as_dm1 = oo0a + oo0b + (dmz1dooa + dmz1doob) * .5
    vj, vk = td_grad.get_jk(mol, (oo0a, dmz1dooa+dmz1dooa.T, dmxpya+dmxpya.T, dmxmya-dmxmya.T,
                                  oo0b, dmz1doob+dmz1doob.T, dmxpyb+dmxpyb.T, dmxmyb-dmxmyb.T))
    vj = vj.reshape(2,4,3,nao,nao)
    vk = vk.reshape(2,4,3,nao,nao)
    vhf1a, vhf1b = vj[0] + vj[1] - vk
    time1 = log.timer('2e AO integral derivatives', *time1)

    if atmlst is None:
        atmlst = range(mol.natm)
    offsetdic = mol.offset_nr_by_atom()
    de = np.zeros((len(atmlst),3))
    for k, ia in enumerate(atmlst):
        shl0, shl1, p0, p1 = offsetdic[ia]

        # Ground state gradients
        h1ao = hcore_deriv(ia)
        de[k] = np.einsum('xpq,pq->x', h1ao, as_dm1)

        de[k] += np.einsum('xpq,pq->x', vhf1a[0,:,p0:p1], oo0a[p0:p1])
        de[k] += np.einsum('xpq,pq->x', vhf1b[0,:,p0:p1], oo0b[p0:p1])
        de[k] += np.einsum('xpq,qp->x', vhf1a[0,:,p0:p1], oo0a[:,p0:p1])
        de[k] += np.einsum('xpq,qp->x', vhf1b[0,:,p0:p1], oo0b[:,p0:p1])

        de[k] += np.einsum('xpq,pq->x', vhf1a[0,:,p0:p1], dmz1dooa[p0:p1]) * .5
        de[k] += np.einsum('xpq,pq->x', vhf1b[0,:,p0:p1], dmz1doob[p0:p1]) * .5
        de[k] += np.einsum('xpq,qp->x', vhf1a[0,:,p0:p1], dmz1dooa[:,p0:p1]) * .5
        de[k] += np.einsum('xpq,qp->x', vhf1b[0,:,p0:p1], dmz1doob[:,p0:p1]) * .5

        de[k] -= np.einsum('xpq,pq->x', s1[:,p0:p1], im0[p0:p1])
        de[k] -= np.einsum('xqp,pq->x', s1[:,p0:p1], im0[:,p0:p1])

        de[k] += np.einsum('xij,ij->x', vhf1a[1,:,p0:p1], oo0a[p0:p1]) * .5
        de[k] += np.einsum('xij,ij->x', vhf1b[1,:,p0:p1], oo0b[p0:p1]) * .5
        de[k] += np.einsum('xij,ij->x', vhf1a[2,:,p0:p1], dmxpya[p0:p1,:])
        de[k] += np.einsum('xij,ij->x', vhf1b[2,:,p0:p1], dmxpyb[p0:p1,:])
        de[k] += np.einsum('xij,ij->x', vhf1a[3,:,p0:p1], dmxmya[p0:p1,:])
        de[k] += np.einsum('xij,ij->x', vhf1b[3,:,p0:p1], dmxmyb[p0:p1,:])
        de[k] += np.einsum('xji,ij->x', vhf1a[2,:,p0:p1], dmxpya[:,p0:p1])
        de[k] += np.einsum('xji,ij->x', vhf1b[2,:,p0:p1], dmxpyb[:,p0:p1])
        de[k] -= np.einsum('xji,ij->x', vhf1a[3,:,p0:p1], dmxmya[:,p0:p1])
        de[k] -= np.einsum('xji,ij->x', vhf1b[3,:,p0:p1], dmxmyb[:,p0:p1])

        de[k] += td_grad.extra_force(ia, locals())

    log.timer('TDUHF nuclear gradients', *time0)
    return de


# Adapted from pyscf/grad/tduks.py of pyscf 2.15.1, by Qiming Sun.
def _tduks_grad_elec(td_grad, x_y, atmlst=None, max_memory=2000, verbose=logger.INFO):
    '''grad.tduks.grad_elec of pyscf 2.15, with the environment's response added.

    As _tduhf_grad_elec, once in each of the two branches, hybrid and not,
    marked EMBEDDING. Besides numpy written np, _contract_xc_kernel is called
    from where it is defined, tduks_grad, and ni.is_hybrid_xc through
    _is_hybrid_xc, which answers for pyscf 2.14 too.
    '''
    log = logger.new_logger(td_grad, verbose)
    time0 = logger.process_clock(), logger.perf_counter()

    mol = td_grad.mol
    mf = td_grad.base._scf
    mo_coeff = mf.mo_coeff
    mo_energy = mf.mo_energy
    mo_occ = mf.mo_occ
    occidxa = np.where(mo_occ[0]>0)[0]
    occidxb = np.where(mo_occ[1]>0)[0]
    viridxa = np.where(mo_occ[0]==0)[0]
    viridxb = np.where(mo_occ[1]==0)[0]
    nocca = len(occidxa)
    noccb = len(occidxb)
    nvira = len(viridxa)
    nvirb = len(viridxb)
    orboa = mo_coeff[0][:,occidxa]
    orbob = mo_coeff[1][:,occidxb]
    orbva = mo_coeff[0][:,viridxa]
    orbvb = mo_coeff[1][:,viridxb]
    nao = mo_coeff[0].shape[0]
    nmoa = nocca + nvira
    nmob = noccb + nvirb

    (xa, xb), (ya, yb) = x_y
    xpya = (xa+ya).reshape(nocca,nvira).T
    xpyb = (xb+yb).reshape(noccb,nvirb).T
    xmya = (xa-ya).reshape(nocca,nvira).T
    xmyb = (xb-yb).reshape(noccb,nvirb).T

    dvva = np.einsum('ai,bi->ab', xpya, xpya) + np.einsum('ai,bi->ab', xmya, xmya)
    dvvb = np.einsum('ai,bi->ab', xpyb, xpyb) + np.einsum('ai,bi->ab', xmyb, xmyb)
    dooa =-np.einsum('ai,aj->ij', xpya, xpya) - np.einsum('ai,aj->ij', xmya, xmya)
    doob =-np.einsum('ai,aj->ij', xpyb, xpyb) - np.einsum('ai,aj->ij', xmyb, xmyb)
    dmxpya = reduce(np.dot, (orbva, xpya, orboa.T))
    dmxpyb = reduce(np.dot, (orbvb, xpyb, orbob.T))
    dmxmya = reduce(np.dot, (orbva, xmya, orboa.T))
    dmxmyb = reduce(np.dot, (orbvb, xmyb, orbob.T))
    dmzooa = reduce(np.dot, (orboa, dooa, orboa.T))
    dmzoob = reduce(np.dot, (orbob, doob, orbob.T))
    dmzooa+= reduce(np.dot, (orbva, dvva, orbva.T))
    dmzoob+= reduce(np.dot, (orbvb, dvvb, orbvb.T))

    ni = mf._numint
    ni.libxc.test_deriv_order(mf.xc, 3, raise_error=True)
    omega, alpha, hyb = ni.rsh_and_hybrid_coeff(mf.xc, mol.spin)
    # dm0 = mf.make_rdm1(mo_coeff, mo_occ), but it is not used when computing
    # fxc since rho0 is passed to fxc function.
    rho0, vxc, fxc = ni.cache_xc_kernel(mf.mol, mf.grids, mf.xc,
                                        mo_coeff, mo_occ, spin=1)
    f1vo, f1oo, vxc1, k1ao = \
            tduks_grad._contract_xc_kernel(td_grad, mf.xc, (dmxpya,dmxpyb),
                                (dmzooa,dmzoob), True, True, max_memory)

    if _is_hybrid_xc(ni, mf.xc):
        dm = (dmzooa, dmxpya+dmxpya.T, dmxmya-dmxmya.T,
              dmzoob, dmxpyb+dmxpyb.T, dmxmyb-dmxmyb.T)
        vj, vk = mf.get_jk(mol, dm, hermi=0)
        vk *= hyb
        if omega != 0:
            vk += mf.get_k(mol, dm, hermi=0, omega=omega) * (alpha-hyb)
        vj = vj.reshape(2,3,nao,nao)
        vk = vk.reshape(2,3,nao,nao)

        # EMBEDDING: see _tduhf_grad_elec.
        vj[0,0] += mf.with_embedding.response(dmzooa + dmzoob)
        veff0doo = vj[0,0]+vj[1,0] - vk[:,0] + f1oo[:,0] + k1ao[:,0] * 2
        wvoa = reduce(np.dot, (orbva.T, veff0doo[0], orboa)) * 2
        wvob = reduce(np.dot, (orbvb.T, veff0doo[1], orbob)) * 2
        veff = vj[0,1]+vj[1,1] - vk[:,1] + f1vo[:,0] * 2
        veff0mopa = reduce(np.dot, (mo_coeff[0].T, veff[0], mo_coeff[0]))
        veff0mopb = reduce(np.dot, (mo_coeff[1].T, veff[1], mo_coeff[1]))
        wvoa -= np.einsum('ki,ai->ak', veff0mopa[:nocca,:nocca], xpya) * 2
        wvob -= np.einsum('ki,ai->ak', veff0mopb[:noccb,:noccb], xpyb) * 2
        wvoa += np.einsum('ac,ai->ci', veff0mopa[nocca:,nocca:], xpya) * 2
        wvob += np.einsum('ac,ai->ci', veff0mopb[noccb:,noccb:], xpyb) * 2
        veff = -vk[:,2]
        veff0moma = reduce(np.dot, (mo_coeff[0].T, veff[0], mo_coeff[0]))
        veff0momb = reduce(np.dot, (mo_coeff[1].T, veff[1], mo_coeff[1]))
        wvoa -= np.einsum('ki,ai->ak', veff0moma[:nocca,:nocca], xmya) * 2
        wvob -= np.einsum('ki,ai->ak', veff0momb[:noccb,:noccb], xmyb) * 2
        wvoa += np.einsum('ac,ai->ci', veff0moma[nocca:,nocca:], xmya) * 2
        wvob += np.einsum('ac,ai->ci', veff0momb[noccb:,noccb:], xmyb) * 2
    else:
        dm = (dmzooa, dmxpya+dmxpya.T,
              dmzoob, dmxpyb+dmxpyb.T)
        vj = mf.get_j(mol, dm, hermi=1).reshape(2,2,nao,nao)

        # EMBEDDING: see _tduhf_grad_elec.
        vj[0,0] += mf.with_embedding.response(dmzooa + dmzoob)
        veff0doo = vj[0,0]+vj[1,0] + f1oo[:,0] + k1ao[:,0] * 2
        wvoa = reduce(np.dot, (orbva.T, veff0doo[0], orboa)) * 2
        wvob = reduce(np.dot, (orbvb.T, veff0doo[1], orbob)) * 2
        veff = vj[0,1]+vj[1,1] + f1vo[:,0] * 2
        veff0mopa = reduce(np.dot, (mo_coeff[0].T, veff[0], mo_coeff[0]))
        veff0mopb = reduce(np.dot, (mo_coeff[1].T, veff[1], mo_coeff[1]))
        wvoa -= np.einsum('ki,ai->ak', veff0mopa[:nocca,:nocca], xpya) * 2
        wvob -= np.einsum('ki,ai->ak', veff0mopb[:noccb,:noccb], xpyb) * 2
        wvoa += np.einsum('ac,ai->ci', veff0mopa[nocca:,nocca:], xpya) * 2
        wvob += np.einsum('ac,ai->ci', veff0mopb[noccb:,noccb:], xpyb) * 2
        veff0moma = np.zeros((nmoa,nmoa))
        veff0momb = np.zeros((nmob,nmob))

    vresp = mf.gen_response(hermi=1, with_nlc=not td_grad.base.exclude_nlc)
    def fvind(x):
        dm1 = np.empty((2,nao,nao))
        xa = x[0,:nvira*nocca].reshape(nvira,nocca)
        xb = x[0,nvira*nocca:].reshape(nvirb,noccb)
        dma = reduce(np.dot, (orbva, xa, orboa.T))
        dmb = reduce(np.dot, (orbvb, xb, orbob.T))
        dm1[0] = dma + dma.T
        dm1[1] = dmb + dmb.T
        v1 = vresp(dm1)
        v1a = reduce(np.dot, (orbva.T, v1[0], orboa))
        v1b = reduce(np.dot, (orbvb.T, v1[1], orbob))
        return np.hstack((v1a.ravel(), v1b.ravel()))
    z1a, z1b = ucphf.solve(fvind, mo_energy, mo_occ, (wvoa,wvob),
                           max_cycle=td_grad.cphf_max_cycle,
                           tol=td_grad.cphf_conv_tol)[0]
    time1 = log.timer('Z-vector using UCPHF solver', *time0)

    z1ao = np.empty((2,nao,nao))
    z1ao[0] = reduce(np.dot, (orbva, z1a, orboa.T))
    z1ao[1] = reduce(np.dot, (orbvb, z1b, orbob.T))
    veff = vresp((z1ao+z1ao.transpose(0,2,1)) * .5)

    im0a = np.zeros((nmoa,nmoa))
    im0b = np.zeros((nmob,nmob))
    im0a[:nocca,:nocca] = reduce(np.dot, (orboa.T, veff0doo[0]+veff[0], orboa)) * .5
    im0b[:noccb,:noccb] = reduce(np.dot, (orbob.T, veff0doo[1]+veff[1], orbob)) * .5
    im0a[:nocca,:nocca]+= np.einsum('ak,ai->ki', veff0mopa[nocca:,:nocca], xpya) * .5
    im0b[:noccb,:noccb]+= np.einsum('ak,ai->ki', veff0mopb[noccb:,:noccb], xpyb) * .5
    im0a[:nocca,:nocca]+= np.einsum('ak,ai->ki', veff0moma[nocca:,:nocca], xmya) * .5
    im0b[:noccb,:noccb]+= np.einsum('ak,ai->ki', veff0momb[noccb:,:noccb], xmyb) * .5
    im0a[nocca:,nocca:] = np.einsum('ci,ai->ac', veff0mopa[nocca:,:nocca], xpya) * .5
    im0b[noccb:,noccb:] = np.einsum('ci,ai->ac', veff0mopb[noccb:,:noccb], xpyb) * .5
    im0a[nocca:,nocca:]+= np.einsum('ci,ai->ac', veff0moma[nocca:,:nocca], xmya) * .5
    im0b[noccb:,noccb:]+= np.einsum('ci,ai->ac', veff0momb[noccb:,:noccb], xmyb) * .5
    im0a[nocca:,:nocca] = np.einsum('ki,ai->ak', veff0mopa[:nocca,:nocca], xpya)
    im0b[noccb:,:noccb] = np.einsum('ki,ai->ak', veff0mopb[:noccb,:noccb], xpyb)
    im0a[nocca:,:nocca]+= np.einsum('ki,ai->ak', veff0moma[:nocca,:nocca], xmya)
    im0b[noccb:,:noccb]+= np.einsum('ki,ai->ak', veff0momb[:noccb,:noccb], xmyb)

    zeta_a = (mo_energy[0][:,None] + mo_energy[0]) * .5
    zeta_b = (mo_energy[1][:,None] + mo_energy[1]) * .5
    zeta_a[nocca:,:nocca] = mo_energy[0][:nocca]
    zeta_b[noccb:,:noccb] = mo_energy[1][:noccb]
    zeta_a[:nocca,nocca:] = mo_energy[0][nocca:]
    zeta_b[:noccb,noccb:] = mo_energy[1][noccb:]
    dm1a = np.zeros((nmoa,nmoa))
    dm1b = np.zeros((nmob,nmob))
    dm1a[:nocca,:nocca] = dooa * .5
    dm1b[:noccb,:noccb] = doob * .5
    dm1a[nocca:,nocca:] = dvva * .5
    dm1b[noccb:,noccb:] = dvvb * .5
    dm1a[nocca:,:nocca] = z1a * .5
    dm1b[noccb:,:noccb] = z1b * .5
    dm1a[:nocca,:nocca] += np.eye(nocca) # for ground state
    dm1b[:noccb,:noccb] += np.eye(noccb)
    im0a = reduce(np.dot, (mo_coeff[0], im0a+zeta_a*dm1a, mo_coeff[0].T))
    im0b = reduce(np.dot, (mo_coeff[1], im0b+zeta_b*dm1b, mo_coeff[1].T))
    im0 = im0a + im0b

    # Initialize hcore_deriv with the underlying SCF object because some
    # extensions (e.g. QM/MM, solvent) modifies the SCF object only.
    mf_grad = td_grad.base._scf.nuc_grad_method()
    hcore_deriv = mf_grad.hcore_generator(mol)
    s1 = mf_grad.get_ovlp(mol)

    dmz1dooa = z1ao[0] + dmzooa
    dmz1doob = z1ao[1] + dmzoob
    oo0a = reduce(np.dot, (orboa, orboa.T))
    oo0b = reduce(np.dot, (orbob, orbob.T))
    as_dm1 = oo0a + oo0b + (dmz1dooa + dmz1doob) * .5

    if _is_hybrid_xc(ni, mf.xc):
        dm = (oo0a, dmz1dooa+dmz1dooa.T, dmxpya+dmxpya.T, dmxmya-dmxmya.T,
              oo0b, dmz1doob+dmz1doob.T, dmxpyb+dmxpyb.T, dmxmyb-dmxmyb.T)
        vj, vk = td_grad.get_jk(mol, dm)
        vj = vj.reshape(2,4,3,nao,nao)
        vk = vk.reshape(2,4,3,nao,nao) * hyb
        if omega != 0:
            vk += td_grad.get_k(mol, dm, omega=omega).reshape(2,4,3,nao,nao) * (alpha-hyb)
        veff1 = vj[0] + vj[1] - vk
    else:
        dm = (oo0a, dmz1dooa+dmz1dooa.T, dmxpya+dmxpya.T,
              oo0b, dmz1doob+dmz1doob.T, dmxpyb+dmxpyb.T)
        vj = td_grad.get_j(mol, dm).reshape(2,3,3,nao,nao)
        veff1 = np.zeros((2,4,3,nao,nao))
        veff1[:,:3] = vj[0] + vj[1]

    fxcz1 = tduks_grad._contract_xc_kernel(td_grad, mf.xc, z1ao, None,
                                False, False, max_memory)[0]

    veff1[:,0] += vxc1[:,1:]
    veff1[:,1] +=(f1oo[:,1:] + fxcz1[:,1:] + k1ao[:,1:]*2)*2 # *2 for dmz1doo+dmz1oo.T
    veff1[:,2] += f1vo[:,1:] * 2
    veff1a, veff1b = veff1
    time1 = log.timer('2e AO integral derivatives', *time1)

    if atmlst is None:
        atmlst = range(mol.natm)
    offsetdic = mol.offset_nr_by_atom()
    de = np.zeros((len(atmlst),3))
    for k, ia in enumerate(atmlst):
        shl0, shl1, p0, p1 = offsetdic[ia]

        # Ground state gradients
        h1ao = hcore_deriv(ia)
        de[k] = np.einsum('xpq,pq->x', h1ao, as_dm1)

        de[k] += np.einsum('xpq,pq->x', veff1a[0,:,p0:p1], oo0a[p0:p1])
        de[k] += np.einsum('xpq,pq->x', veff1b[0,:,p0:p1], oo0b[p0:p1])
        de[k] += np.einsum('xpq,qp->x', veff1a[0,:,p0:p1], oo0a[:,p0:p1])
        de[k] += np.einsum('xpq,qp->x', veff1b[0,:,p0:p1], oo0b[:,p0:p1])

        de[k] += np.einsum('xpq,pq->x', veff1a[0,:,p0:p1], dmz1dooa[p0:p1]) * .5
        de[k] += np.einsum('xpq,pq->x', veff1b[0,:,p0:p1], dmz1doob[p0:p1]) * .5
        de[k] += np.einsum('xpq,qp->x', veff1a[0,:,p0:p1], dmz1dooa[:,p0:p1]) * .5
        de[k] += np.einsum('xpq,qp->x', veff1b[0,:,p0:p1], dmz1doob[:,p0:p1]) * .5

        de[k] -= np.einsum('xpq,pq->x', s1[:,p0:p1], im0[p0:p1])
        de[k] -= np.einsum('xqp,pq->x', s1[:,p0:p1], im0[:,p0:p1])

        de[k] += np.einsum('xij,ij->x', veff1a[1,:,p0:p1], oo0a[p0:p1]) * .5
        de[k] += np.einsum('xij,ij->x', veff1b[1,:,p0:p1], oo0b[p0:p1]) * .5
        de[k] += np.einsum('xij,ij->x', veff1a[2,:,p0:p1], dmxpya[p0:p1,:])
        de[k] += np.einsum('xij,ij->x', veff1b[2,:,p0:p1], dmxpyb[p0:p1,:])
        de[k] += np.einsum('xij,ij->x', veff1a[3,:,p0:p1], dmxmya[p0:p1,:])
        de[k] += np.einsum('xij,ij->x', veff1b[3,:,p0:p1], dmxmyb[p0:p1,:])
        de[k] += np.einsum('xji,ij->x', veff1a[2,:,p0:p1], dmxpya[:,p0:p1])
        de[k] += np.einsum('xji,ij->x', veff1b[2,:,p0:p1], dmxpyb[:,p0:p1])
        de[k] -= np.einsum('xji,ij->x', veff1a[3,:,p0:p1], dmxmya[:,p0:p1])
        de[k] -= np.einsum('xji,ij->x', veff1b[3,:,p0:p1], dmxmyb[:,p0:p1])

        de[k] += td_grad.extra_force(ia, locals())

    log.timer('TDUKS nuclear gradients', *time0)
    return de


def kernel(embedding_obj, dm, verbose=None):
    '''Nuclear gradients of the embedding contributions to the energy.

    Args:
        embedding_obj : the PolarizableEmbedding or ElectrostaticEmbedding
            carrying the potential.
        dm : the density matrix, either closed-shell or a pair of spin blocks,
            which is traced over spin.

    Returns:
        The gradient with respect to every atom of the molecule, shape
        (natm, 3).

    PyFraME's model sums every term, from the integrals of the model's
    EmbeddingIntegralDriver where the electrons enter. A frozen model
    contributes the gradient of the energy it reports: the environment's own
    at the density it is frozen at, plus the interaction of the difference
    between that density and this one with the potential.
    '''
    return embedding_obj.gradient(dm)
