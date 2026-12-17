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

'''The environment divided among MPI processes by the comm option.

A test process is one process, and a communicator of one process divides
nothing, so these launch embedding_mpi_worker under mpirun, on two processes,
which divide the nine sites of the potential unevenly, and on three, which
divide them evenly. They compare what every process computed with what one
process computes without a communicator, and check that the processes did
divide the sites: a communicator dropped anywhere on the way to the model
leaves every process computing the whole environment, which gives the same
numbers.

mpi4py is imported only by the worker, in its own processes: importing it here
would start MPI in the test process, and an mpi4py that cannot load its MPI
library raises RuntimeError rather than ImportError.
'''

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import unittest

import numpy as np

WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      'embedding_mpi_worker.py')
RESULT_PREFIX = 'EMBEDDING-MPI-RESULT '
SITES = 9

# The tolerance of every comparison with one process, absolute, since every
# quantity is converged to an absolute threshold: the SCF energy to 1e-12, its
# orbitals to about 1e-6, and the induced dipoles to PyFraME's default of
# 1e-8. The processes sum the environment in another order than one process
# does, which moves the converged results by far less.
TOLERANCES = {
    'pe_e_tot': 1e-10, 'pe_e': 1e-10, 'pe_terms': 1e-10,
    'pe_gradient': 1e-8, 'pe_hessian': 1e-7, 'tda_excitations': 1e-8,
    'mp2_e_tot': 1e-9, 'scanned_e_tot': 1e-9,
    'es_e_tot': 1e-10, 'es_gradient': 1e-8,
    'lj_e_tot': 1e-10, 'lj_terms': 1e-10, 'lj_gradient': 1e-8,
}


def _environment():
    '''The environment of a worker: this tree's extension, one thread each.'''
    environment = dict(os.environ)
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))))
    environment['PYSCF_EXT_PATH'] = os.pathsep.join(
        filter(None, (root, environment.get('PYSCF_EXT_PATH'))))
    environment['OMP_NUM_THREADS'] = '1'
    return environment


def _run(command):
    '''Run a worker and return the reports of its processes.'''
    completed = subprocess.run(command, capture_output=True, text=True,
                               timeout=900, env=_environment(), check=False)
    if completed.returncode != 0:
        raise AssertionError('%s failed with %d:\n%s\n%s' % (
            ' '.join(command), completed.returncode, completed.stdout,
            completed.stderr))
    lines = [line for line in completed.stdout.splitlines()
             if line.startswith(RESULT_PREFIX)]
    if len(lines) != 1:
        raise AssertionError('expected one result line, got %d:\n%s'
                             % (len(lines), completed.stdout))
    return json.loads(lines[0][len(RESULT_PREFIX):])


def _mpi_launcher():
    '''mpirun or mpiexec, where mpi4py can start MPI, or None.'''
    launcher = shutil.which('mpirun') or shutil.which('mpiexec')
    if launcher is None or importlib.util.find_spec('mpi4py') is None:
        return None
    # In a process of its own, for the reason in the module docstring.
    probe = subprocess.run([sys.executable, '-c', 'from mpi4py import MPI'],
                           capture_output=True, check=False)
    return launcher if probe.returncode == 0 else None


def _comparable(value):
    '''A quantity as an array, a dictionary of terms by their sorted labels.'''
    if isinstance(value, dict):
        return np.array([value[key] for key in sorted(value)])
    return np.asarray(value)


try:
    import pyframe.embedding  # noqa: F401
    has_pyframe = True
except ImportError:
    has_pyframe = False


@unittest.skipIf(not has_pyframe, 'needs PyFraME')
class TestDividedEnvironment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.launcher = _mpi_launcher()
        if cls.launcher is None:
            raise unittest.SkipTest('needs mpirun or mpiexec on PATH and an '
                                    'mpi4py that can start MPI')
        cls.serial, = _run([sys.executable, WORKER, 'serial'])

    def _check(self, processes):
        reports = _run([self.launcher, '-np', str(processes),
                        sys.executable, WORKER])
        self.assertEqual(len(reports), processes)
        # and the shares are all of them, each once
        self.assertEqual(sum(report['most_sites_asked'] for report in reports),
                         SITES)
        serial = self.serial['results']
        for rank, report in enumerate(reports):
            with self.subTest(rank=rank):
                # mpi4py and the launcher agree on the MPI, rather than each
                # process starting a world of its own
                self.assertEqual(report['size'], processes)
                for way, kept in report['kept'].items():
                    self.assertTrue(kept, 'the communicator was lost by %s' % way)
                self.assertEqual(report['reported'],
                                 ['mm.comm = %d processes' % processes])
                # each process asked only for its share of the sites
                self.assertLess(report['most_sites_asked'], SITES)
                # the processes took the same steps, or they would have hung,
                # and came to the same results
                self.assertEqual(report['results'], reports[0]['results'])
                for quantity, tolerance in TOLERANCES.items():
                    np.testing.assert_allclose(
                        _comparable(report['results'][quantity]),
                        _comparable(serial[quantity]), rtol=0, atol=tolerance,
                        err_msg=quantity)

    def test_serial_run_asks_for_every_site(self):
        '''Without a communicator, the one process computes every site.'''
        self.assertEqual(self.serial['size'], 1)
        self.assertEqual(self.serial['most_sites_asked'], SITES)
        self.assertEqual(self.serial['reported'], ['mm.comm = None (one process)'])
        self.assertEqual(sorted(self.serial['results']),
                         sorted([*TOLERANCES, 'pe_cycles']))

    def test_two_processes_divide_the_sites_unevenly(self):
        self._check(2)

    def test_three_processes_divide_the_sites_evenly(self):
        self._check(3)


if __name__ == '__main__':
    print('Tests of the environment divided among MPI processes')
    unittest.main()
