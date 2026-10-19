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

'''The embedded calculations of test_embedding_mpi, run on each process.

Launched by test_embedding_mpi under mpirun, it divides the environment among
the processes of MPI.COMM_WORLD; launched with the argument "serial", it runs
the same calculations on one process without a communicator, and without
importing mpi4py. Every process computes the same results, and the first
prints those of all of them, as one line of JSON after RESULT_PREFIX.
'''

import io
import json
import os
import sys

import numpy as np

RESULT_PREFIX = 'EMBEDDING-MPI-RESULT '

BUTADIENE = '''
C     32.081000    29.944000    30.110000
C     30.771000    30.374000    29.820000
C     29.571000    29.984000    30.590000
C     28.361000    30.394000    30.239000
H     32.911000    30.224000    29.460000
H     32.181000    29.274000    30.950000
H     30.701000    31.104000    29.020000
H     29.571000    29.434000    31.540000
H     28.241000    31.044000    29.380000
H     27.441000    30.054000    30.720000
'''

POTENTIAL = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         'butadiene_water.json')

# Lennard-Jones parameters of every particle, as test_embedding gives them.
_LJ_SIGMA = {'C': 3.4, 'H': 2.6, 'O': 3.2}
_LJ_EPSILON = {'C': 0.10, 'H': 0.03, 'O': 0.21}


def lennard_jones_potential():
    '''The potential with Lennard-Jones parameters, as a JSON document.

    A document rather than a file, so that the processes have none to share.
    '''
    with open(POTENTIAL) as handle:
        potential = json.load(handle)
    particles = list(potential['quantum_subsystems'][0]['nuclei'])
    particles += potential['classical_subsystems'][0]['classical_fragments'][0]['atoms']
    for particle in particles:
        for interaction in ('exchange_repulsion', 'dispersion'):
            particle[interaction] = {
                'method': 'LJ',
                'parameters': {'lj_sigma': _LJ_SIGMA[particle['element']],
                               'lj_epsilon': _LJ_EPSILON[particle['element']]}}
    return potential


def butadiene(displaced=False):
    import pyscf
    atom = BUTADIENE
    if displaced:
        atom = atom.replace('32.081000    29.944000', '32.131000    29.944000')
    return pyscf.M(atom=atom, basis='sto3g', verbose=0)


def comm_of(embedding_obj):
    '''The communicator the model's environment is divided by.'''
    return embedding_obj.model.classical_subsystem.comm


def run(comm):
    from pyscf import mp, scf
    from pyscf import pyframe_embedding
    from pyscf.pyframe_embedding import integral_driver

    # The most sites any one call asked the integrals of. Divided among the
    # processes, no process asks for all of them.
    sites_asked = []
    driver = integral_driver.EmbeddingIntegralDriver
    original = driver.multipole_potential_integrals

    def counted(self, multipole_coordinates, *args, **kwargs):
        sites_asked.append(len(multipole_coordinates))
        return original(self, multipole_coordinates, *args, **kwargs)

    driver.multipole_potential_integrals = counted

    results = {}
    # Whether each way of building or copying the model kept the communicator.
    kept = {}

    def options(potential=POTENTIAL, **more):
        given = {'potential': potential, **more}
        if comm is not None:
            given['comm'] = comm
        return given

    mf = pyframe_embedding.polarizable(scf.RHF(butadiene()), options())
    mf.conv_tol = 1e-12
    results['pe_e_tot'] = mf.kernel()
    results['pe_cycles'] = mf.cycles
    results['pe_e'] = mf.with_embedding.e
    results['pe_terms'] = mf.with_embedding.energy_contributions()
    kept['construction'] = comm_of(mf.with_embedding) is comm
    # what the output says of the communicator in effect
    flags = pyframe_embedding.polarizable(butadiene(), options())
    flags.stdout, flags.verbose = io.StringIO(), 4
    flags.dump_flags()
    reported = [line for line in flags.stdout.getvalue().splitlines()
                if line.startswith('mm.comm = ')]

    results['pe_gradient'] = mf.nuc_grad_method().kernel().tolist()
    results['pe_hessian'] = mf.Hessian().kernel().tolist()

    td = mf.TDA(environment_response=True)
    td.nstates = 3
    results['tda_excitations'] = td.kernel()[0].tolist()
    kept['tdscf_copy'] = (td.with_embedding is not mf.with_embedding
                          and comm_of(td.with_embedding) is comm)

    relaxed = pyframe_embedding.polarizable(mp.MP2(mf.undo_embedding()), options())
    relaxed.kernel()
    results['mp2_e_tot'] = relaxed.e_tot
    kept['post_scf'] = comm_of(relaxed.with_embedding) is comm

    scanner = mf.as_scanner()
    results['scanned_e_tot'] = scanner(butadiene(displaced=True))
    kept['scanner'] = comm_of(scanner.with_embedding) is comm

    # A new potential given alone, which says nothing of the communicator.
    pe = pyframe_embedding.polarizable(butadiene(), options())
    pe.reset(options_or_potential=POTENTIAL)
    kept['reset_with_a_potential'] = comm_of(pe) is comm

    es = pyframe_embedding.electrostatic(scf.RHF(butadiene()), options())
    es.conv_tol = 1e-12
    results['es_e_tot'] = es.kernel()
    results['es_gradient'] = es.nuc_grad_method().kernel().tolist()

    lj = pyframe_embedding.polarizable(
        scf.RHF(butadiene()),
        options(potential=lennard_jones_potential(), vdw={'method': 'LJ'}))
    lj.conv_tol = 1e-12
    results['lj_e_tot'] = lj.kernel()
    results['lj_terms'] = lj.with_embedding.energy_contributions()
    results['lj_gradient'] = lj.nuc_grad_method().kernel().tolist()

    driver.multipole_potential_integrals = original
    return {'size': 1 if comm is None else comm.Get_size(),
            'results': results,
            'kept': kept,
            'reported': reported,
            'most_sites_asked': max(sites_asked)}


def main():
    serial = sys.argv[1:] == ['serial']
    if serial:
        comm = None
    else:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
    report = run(comm)
    reports = [report] if serial else comm.gather(report, root=0)
    if serial or comm.Get_rank() == 0:
        print(RESULT_PREFIX + json.dumps(reports, default=float), flush=True)


if __name__ == '__main__':
    main()
