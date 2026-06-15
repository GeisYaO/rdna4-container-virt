# Architecture — driver-enforced multi-tenant isolation on RDNA4

## The problem

Consumer/workstation AMD GPUs (RDNA4: Radeon RX 9070 XT, Pro R9700 — Navi 48,
gfx1201) have **no hardware partitioning** (no SR-IOV/MxGPU, no MI300X-style
CPX/SPX compute partitioning). To run multiple tenants on one card you must
isolate them in software. The two questions are *what* you isolate and *whether
a tenant can escape it*.

## What we isolate

| Dimension | Mechanism | Enforcement point |
|-----------|-----------|-------------------|
| **VRAM** | per-process hard cap, accounted in the amdgpu allocator | allocation path (`kfd_ioctl_alloc_memory_of_gpu`) — every runtime hits it |
| **Compute (CU)** | per-tenant CU allow-bitmap applied to the tenant's queues | **queue create** + `set_cu_mask` intersection |
| **Priority (temporal)** | per-tenant queue-priority ceiling | queue create |

A privileged control plane (CAP_SYS_ADMIN) sets these *for a target PID* via one
ioctl, `AMDKFD_IOC_SET_TENANT_POLICY`. The tenant's own
`set_vram_cap`/`set_cu_mask`/priority requests are **clamped** to the policy.

## Why driver-enforced, not cooperative

The only stock mechanism that throttles CUs on RDNA4 is the `HSA_CU_MASK`
environment variable. It is **cooperative**: the tenant sets it on itself and can
`unset` it to escape. `ROC_GLOBAL_CU_MASK` (what HAMi uses) is **non-functional
on RDNA4** entirely (see [`prior-art.md`](prior-art.md)).

We move enforcement into the kernel:

```
control plane (root) ──ioctl SET_TENANT_POLICY(pid, vram, cu_mask, prio)──▶ KFD
                                                                             │
   tenant process ── hipMalloc / create_queue / set_cu_mask ────────────────┤
                                                                             ▼
                                       effective = request & policy   (tenant cannot relax)
```

### The create-queue gap (patch 04)

The intersection `effective = request & policy` originally lived only in
`kfd_ioctl_set_cu_mask`. But **HIP/ROCr create default all-CU queues and never
call `set_cu_mask`** — so a stock hipBLASLt or PyTorch tenant would run on the
whole card, unconfined. A T0/self-written tenant that *tries* to grab more CUs
gets clamped (reactive), which made an earlier acceptance test pass falsely.

Patch 04 applies the policy CU mask at **queue-create** time
(`effective = all_CUs & policy = policy`), so any runtime is confined the moment
it opens a queue, whether or not it ever calls `set_cu_mask`. This is what makes
CU isolation work against the **vendor stack**, which is the whole point of an
open demo that calls hipBLASLt rather than a custom compiler.

## Weight sharing (orthogonal, cooperative)

Tenants serving the same model can share weights zero-copy via dma-buf: the owner
exports a `hipMalloc` buffer (`hipMemGetHandleForAddressRange`,
`hipMemRangeHandleTypeDmaBufFd`), tenants import it
(`hipImportExternalMemory` + `hipExternalMemoryGetMappedBuffer`) and alias the
same physical VRAM. Per-tenant VRAM then drops from full-model to ~KV-cache only.
See [`../tenant_examples/dmabuf_share/`](../tenant_examples/dmabuf_share/).

## Operational constraint: stagger tenant launches

On gfx1201, **3 or more processes creating their GPU queues at the same instant**
race the MES queue scheduler and trigger a gfxhub page fault (with
`amdgpu.gpu_recovery=0` this is an unrecoverable soft-hang; with `=1` it
MODE1-resets and recovers). This is **independent of the isolation patches** —
it reproduces with plain unmasked HIP processes too, and disappears entirely when
queue creation is serialized.

Verified matrix (RX 9070 XT): 2 concurrent (masked or not) = clean; 3 concurrent
simultaneous = fault; 3 concurrent **staggered ~1s apart** = clean, with their
execution still overlapping and each confined to its CU partition.

→ The control plane must **serialize tenant launch** (queue creation), not their
execution. The orchestrator holds a launch lock + `LAUNCH_STAGGER_S` gap; Docker
container startup is naturally staggered. Concurrent steady-state execution of
many tenants is fine. (A kernel-side global lock around MES `map_queues` would
root-fix it; the userspace stagger is sufficient and matches production.)

## Trust model

- **Isolation, not adversarial security.** VRAM and CU limits are hard and
  inescapable, but this is not a hypervisor: there is no hardware fault domain,
  so a malicious kernel that hangs the GPU can still affect neighbours (`amdgpu`
  reset recovers it). Appropriate for **cooperative multi-tenancy** (your own
  fleet, a trusted team, internal bin-packing), not hostile isolation.
- Everything is **default-off**: with no policy set, the patched module behaves
  byte-for-byte like stock amdgpu.
