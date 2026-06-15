# rdna4-container-virt

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Platform](https://img.shields.io/badge/platform-RDNA4%20gfx1201-ED1C24?logo=amd&logoColor=white)
![ROCm](https://img.shields.io/badge/ROCm-7.2-orange)
![Backend](https://img.shields.io/badge/compute-hipBLASLt-yellowgreen)
![Kubernetes](https://img.shields.io/badge/k8s-ready-326CE5?logo=kubernetes&logoColor=white)
![Status](https://img.shields.io/badge/status-hardware--validated-brightgreen)

**Driver-enforced multi-tenant GPU isolation for consumer/workstation AMD RDNA4
(gfx1201: Radeon RX 9070 XT / Pro R9700), runnable on Kubernetes.**

Run many tenants on one physical card, each pinned to its own **VRAM cap**,
**compute-unit (CU) partition**, and **queue-priority ceiling** — enforced in the
KFD driver, so a tenant **cannot escape** its limits regardless of the runtime it
uses (HIP, hipBLASLt, PyTorch-ROCm, vLLM, llama.cpp, or a hand-written kernel).

The compute backend in this demo is the **AMD official stack (hipBLASLt)** — no
custom compiler required.

> **Scope, stated honestly.** GPU sharing on AMD already exists (HAMi, AMD DRA,
> Instinct SR-IOV/CPX). What's new here is that it **works on RDNA4 and is
> driver-enforced**: HAMi's CU mechanism (`ROC_GLOBAL_CU_MASK`) is a *no-op* on
> RDNA4, and the only stock alternative (`HSA_CU_MASK`) is cooperative/bypassable.
> This is **cooperative multi-tenancy** (trusted fleet / bin-packing), not a
> hardware-isolated hypervisor. See [`docs/prior-art.md`](docs/prior-art.md).

## Can a tenant actually use it?

| Need | How | Where |
|------|-----|-------|
| **Write Python and run GPU work** | `import pyhipblaslt; pyhipblaslt.matmul(A, B)` — thin pybind11 wrapper over hipBLASLt | [`tenant_examples/python/`](tenant_examples/python/) |
| **Write your own kernel** | a hand-written HIP kernel via `hipcc`; isolation applies automatically | [`tenant_examples/hip_kernel/`](tenant_examples/hip_kernel/) |
| **Call the vendor GEMM** | hipBLASLt heuristic API (not PyTorch/TunableOp) | [`tenant_examples/hipblaslt_gemm/`](tenant_examples/hipblaslt_gemm/) |
| **Run a model** | stock llama.cpp / vLLM container, confined by policy | [`tenant_examples/model/`](tenant_examples/model/) |
| **Share weights zero-copy** | dma-buf export/import between tenants | [`tenant_examples/dmabuf_share/`](tenant_examples/dmabuf_share/) |

## Quickstart

```sh
# 0. one-time: build & install the patched KFD module (root, reboot)
sudo kernel_patches/apply_and_build.sh && sudo reboot

# 1. verify the host is ready (says exactly what's missing if not)
scripts/preflight.sh

# 2. headline demo: VRAM cap + CU partition bite a stock HIP process,
#    then 3 isolated hipBLASLt tenants on one card with Prometheus metrics
scripts/quickstart.sh --tenants
```

There is a hard prerequisite: **the patched `amdgpu` DKMS module** (step 0,
needs root + reboot + SecureBoot disabled). Everything else is `make` + run.
`preflight.sh` checks all of it up front.

## Layout

```
kernel_patches/     5 KFD patches (VRAM cap, evict, tenant policy, create-queue CU confine) + apply_and_build.sh
control_plane/      set_policy — privileged tool: pin {vram, cu, prio} on a tenant PID
isolation_tests/    hip_cap_test / hip_cu_test — acceptance tests proving HIP is confined
tenant_examples/    python (pyhipblaslt) · hip_kernel · hipblaslt_gemm · dmabuf_share · model
orchestrator/       host daemon (/spawn, /metrics) + k8s DaemonSet + sample pod
scripts/            preflight.sh · quickstart.sh
docs/               architecture · prior-art · hardware-requirements
```

## How it works (one paragraph)

A privileged control plane issues `AMDKFD_IOC_SET_TENANT_POLICY(pid, vram_cap,
cu_mask, prio_max)`. The patched KFD enforces it at the allocation path (VRAM)
and at **queue-create** (CU + priority), clamping the tenant's own requests so it
can't relax them. Applying the CU mask at queue-create — not only on
`set_cu_mask` — is what confines stock HIP/hipBLASLt, which never call
`set_cu_mask`. Default-off: no policy ⇒ byte-identical to stock amdgpu. Details
in [`docs/architecture.md`](docs/architecture.md).

## Requirements

RDNA4 (gfx1201) · Ubuntu 24.04 / kernel 6.17 · amdgpu-dkms 6.16.13 · ROCm 7.2 ·
SecureBoot disabled. See [`docs/hardware-requirements.md`](docs/hardware-requirements.md).

## License

MIT — see [`LICENSE`](LICENSE).
