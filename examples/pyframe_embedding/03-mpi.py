#!/usr/bin/env python
'''
Polarizable embedding with the environment divided among MPI processes.

Run it under MPI, e.g. on two processes of four threads each:

    OMP_NUM_THREADS=4 mpirun -np 2 python 03-mpi.py

Every process runs the whole script, and the SCF of the molecule with it; what
the communicator divides is the environment, each process computing its share
of the sites and each being given the whole result. That pays where the
environment is what takes the time, i.e. a potential of many sites around a
small molecule. The processes call into the environment together, so they have
to run the same calculation. Across nodes, one process to each node or each
socket, with a thread for each of its cores, is what PyFraME's documentation
recommends.

Requires PyFraME 0.7.0 or newer (https://gitlab.com/pyframe-project/pyframe)
and mpi4py.
'''

import os

from mpi4py import MPI
from pyscf import gto, scf
from pyscf import pyframe_embedding

comm = MPI.COMM_WORLD

mol = gto.M(
    atom='''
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
    ''',
    basis='sto3g',
    # Every process would print the same output; the first one does.
    verbose=4 if comm.Get_rank() == 0 else 0,
)

potential = os.path.join(os.path.dirname(pyframe_embedding.__file__),
                         'test', 'butadiene_water.json')

#
# The communicator is given with the options, and the SCF runs as it would on
# one process.
#
mf = pyframe_embedding.polarizable(scf.RHF(mol), {'potential': potential,
                                                  'comm': comm})
mf.kernel()

#
# So does what follows it: the gradient below, like the response, the Hessian
# and the correlated methods, divides the environment by the same communicator.
#
grad = mf.nuc_grad_method().kernel()

if comm.Get_rank() == 0:
    print('Embedding energy  = %.12g' % mf.with_embedding.e)
