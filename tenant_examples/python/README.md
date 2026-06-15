# Python tenant — drive the GPU from Python through the AMD official stack

Answers: **"can a tenant just write Python and run GPU work?"** — yes.

`pyhipblaslt` is a ~150-line pybind11 wrapper over **hipBLASLt** (AMD's official
GEMM library). No custom compiler, no PyTorch, no TunableOp (which page-faults
on gfx1201). The kernel-enforced isolation applies to this Python process
automatically because it allocates and launches through the same `/dev/kfd`
path as any HIP program.

```sh
pip install pybind11 numpy
ROCM=/opt/rocm python pyhipblaslt/setup.py     # -> pyhipblaslt*.so
python tenant_demo.py                          # numpy matmul on GPU + 4096^3 benchmark
python tenant_demo.py --hold                    # stay live so you can re-pin a CU policy and watch TFLOPS drop
```

API:
```python
import numpy as np, pyhipblaslt as t
t.device_name()                       # "gfx1201"
C = t.matmul(A, B)                    # numpy float32 [M,K] @ [K,N] -> [M,N] (bf16 GPU compute)
tflops, max_err = t.bench(4096,4096,4096, iters=50)   # ones x ones; max_err 0 => exact
```

To watch isolation bite from Python: in one shell run `python tenant_demo.py --hold`,
note the printed PID, then in another shell
`sudo ../../control_plane/set_policy --pid <PID> --cu 0-31 --lock` — the live
TFLOPS line drops to ~0.6x (half the CUs).

> PyTorch-ROCm **eager** mode also works as a tenant if you prefer it; just do
> not enable TunableOp on gfx1201 (it page-faults / hangs the GPU).
