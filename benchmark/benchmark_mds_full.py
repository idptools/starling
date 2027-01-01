"""
Time STARLING generating 3D structures with the full MDS reconstruction and relaxation.

This is generate(return_structures=True, relax="full"): distance maps, the
slower full MDS reconstruction, then the same Mpipi-GG minimization and
thermalization as the fast mode.

Usage
-----
python benchmark_mds_full.py [--sequence SEQ] [--conformations N] [--repeats N] [--device DEVICE]

Run with --help for every option.
"""

from benchmark_common import run

if __name__ == "__main__":
    run(["full"], __doc__.strip().splitlines()[0])
