#!/usr/bin/env python3
"""Python tenant demo — drive the GPU through the AMD official stack from Python.

Proves the "write Python and run real GPU work" surface of the open-source
demo, with ZERO custom-compiler dependency: it imports `pyhipblaslt` (a thin
wrapper over hipBLASLt) and does a GEMM. Whatever VRAM/CU policy a privileged
control plane has pinned on this PID is enforced by the kernel automatically —
this program doesn't (and can't) opt out of it.

Build the extension first:
    pip install pybind11 numpy
    ROCM=/opt/rocm python pyhipblaslt/setup.py
Run:
    python tenant_demo.py
"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "pyhipblaslt"))

import numpy as np
import pyhipblaslt as t

print(f"[tenant] pid={os.getpid()}  device={t.device_name()}")
print(f"[tenant] (a control plane can confine this PID with:  "
      f"sudo ./control_plane/set_policy --pid {os.getpid()} --cu 0-31 --vram-mb 4096 --lock)")

# 1) correctness — numpy matmul on the GPU vs a CPU reference
M, K, N = 512, 1024, 256
A = np.random.randn(M, K).astype(np.float32)
B = np.random.randn(K, N).astype(np.float32)
C_gpu = t.matmul(A, B)
C_ref = A @ B
rel = np.abs(C_gpu - C_ref).max() / (np.abs(C_ref).max() + 1e-6)
print(f"[tenant] matmul {M}x{K}x{N}: max rel-err vs numpy = {rel:.2e}  "
      f"({'OK (bf16)' if rel < 2e-2 else 'FAIL'})")

# 2) sustained throughput (ones x ones, exact correctness: every C == K)
tflops, max_err = t.bench(4096, 4096, 4096, iters=50)
print(f"[tenant] hipBLASLt bf16 4096^3: {tflops:.1f} TFLOPS  max_err={max_err:.0f} "
      f"({'PASS' if max_err == 0 else 'check'})")

# 3) idle a bit so an orchestrator can observe / re-pin policy on this PID
if "--hold" in sys.argv:
    print("[tenant] holding (Ctrl-C to exit) — try setting a CU policy now and re-run bench")
    try:
        while True:
            tflops, _ = t.bench(4096, 4096, 4096, iters=20)
            print(f"[tenant] live: {tflops:.1f} TFLOPS")
            time.sleep(1)
    except KeyboardInterrupt:
        pass
