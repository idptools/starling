# Recorded benchmark results

Throughput and GPU memory measured with the scripts in this directory, one section per machine. Numbers are the median of three timed calls, as `run_all.py` reports them. Throughput depends on sequence length and on the CPU as well as the GPU, since the MDS reconstruction that separates the fast and full modes is partly host-side, so only compare numbers measured on the same sequence and the same machine.

## NVIDIA RTX A4000, Xeon Silver 4210R (2026-12-31)

STARLING 2.0.2+30.gcdbd9be.dirty (the 3.0.0 release candidate), PyTorch 2.16.0+cu132, Python 3.12.15, driver 580.126.09, CUDA 13.0. One GPU, 16 GiB. 20 CPU cores. Measured on an otherwise idle machine (load average below 1); DDIM with 30 steps, batch size 100, 400 conformations per call, seed 0.

### Alpha-synuclein (140 residues)

```
python run_all.py
```

| Mode | conformers/min (median) |
|---|---|
| Distance maps only | 2,197 |
| Maps + fast MDS, relaxed | 1,854 |
| Maps + full MDS, relaxed | 1,793 |

Fast is 3.4% faster end-to-end than full.

### A designed 380-residue disordered sequence

```
python run_all.py --sequence MSDNGSEQKPSGRDEGSSPKTEESGSGNQAPSGSPEKSSGDRTQEGSNKPAAPSGESGDKNQSGSEPRTSEGQKPSDGSRNQESGAPTSGEKPSSGDRTQEGSNKPAAPSGESGDKNQSGSEPRTSEGQKPSDGSRNQESGAPTSGEKPSSGDRTQEGSNKPAAPSGESGDKNQSGSEPRTSEGQKPSDGSRNQESGAPTSGEKPSSGDRTQEGSNKPAAPSGESGDKNQSGSEPRTSEGQKPSDGSRNQESGAPTSGEKPSSGDRTQEGSNKPAAPSGESGDKNQSGSEPRTSEGQKPSDGSRNQESGAPTSGEKPSSGDRTQEGSNKPAAPSGESGDKNQSGSEPRTSEGQKPSDGSRNQESGAPTSGQKPSDGSRNQ
```

| Mode | conformers/min (median) |
|---|---|
| Distance maps only | 1,711 |
| Maps + fast MDS, relaxed | 1,181 |
| Maps + full MDS, relaxed | 1,036 |

Fast is 14.0% faster end-to-end than full.

### Note on the fast-mode gain

Earlier RTX A4000 measurements put the fast mode's end-to-end gain at about 11% for alpha-synuclein and 23-25% at 380 residues, against the 3.4% and 14.0% here. The GPU is the same model, so the difference is most likely the host CPU: fast and full differ only in the MDS reconstruction, and this machine's Xeon Silver 4210R is modest. Quote the gain as a range across machines rather than a single figure.

### Peak GPU memory

1000 conformations of the 380-residue sequence above, with structures and relaxation, measured with `torch.cuda.max_memory_allocated()`. Neither run came close to the card's 16 GiB, and neither ran out of memory.

| Settings | Peak allocated | Peak reserved | Wall time |
|---|---|---|---|
| Defaults | 2.315 GiB | 2.992 GiB | 56.4 s |
| `compile_forces=True` | 2.262 GiB | 2.996 GiB | 88.7 s |

`compile_forces` saves a little memory but costs about 32 s of compilation at this scale, so it only pays off over longer runs than this.
