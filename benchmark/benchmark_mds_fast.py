"""
Time STARLING generating 3D structures with the fast MDS reconstruction and relaxation.

This is what generate() does by default: distance maps, the fast MDS
reconstruction, then Mpipi-GG minimization and thermalization
(return_structures=True, relax="fast").

Usage
-----
python benchmark_mds_fast.py [--sequence SEQ] [--conformations N] [--repeats N] [--device DEVICE]

Run with --help for every option.
"""

from benchmark_common import run

if __name__ == "__main__":
    run(["fast"], __doc__.strip().splitlines()[0])
