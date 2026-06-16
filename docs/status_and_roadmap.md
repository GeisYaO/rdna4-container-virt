# Status & roadmap — what's validated, what's limited, what's next

An honest account of this RDNA4 multi-tenant GPU isolation work: what has been
measured on real hardware, where the walls are, and what needs hardware we don't
have yet. All single-card numbers are from one **Radeon RX 9070 XT (gfx1201,
64 CU, 16 GB)**.

## 1. Validated on a single card (real measurements)

| Capability | How it was checked | Result |
|---|---|---|
| **VRAM hard cap** | stock HIP `hipMalloc` loop under a 512 MB cap | caught at the cap (`out of memory`); enforced on the KFD alloc path → runtime-agnostic, **holds even when a tenant crashes** |
| **CU compute partition** | same HIP kernel, full card vs CU 0-31 | 6029 → **3415 GFLOP/s (0.57×)** — mask lands in hardware |
| **Confines the vendor stack** | hipBLASLt tenant via the orchestrator, 16 CU | **40 TFLOPS vs 145 full-card** — confined (needs the startup barrier so policy lands before the first queue) |
| **Allocator** | request `cu_count`/`vram_mb`, no manual CU picking | disjoint, WGP-aligned CU ranges; VRAM budget; reject on exhaustion; reclaim on exit |
| **Heterogeneous coexistence (2–3 tenants)** | llama.cpp model + hipBLASLt GEMM, concurrent | each confined to its partition, both correct, **0 GPU fault** |
| **dma-buf weight sharing** | HIP export/import across processes | tenants alias the owner's VRAM zero-copy |
| **Blast radius (fault containment)** | a deliberate OOB-write tenant next to a healthy GEMM tenant | the fault **MODE1-resets the whole card**; the healthy tenant also dies (`exit 139`); GPU recovers in ~3 s |

> The CU isolation patches confine the **AMD official stack** (HIP/hipBLASLt),
> not just a cooperating custom runtime — see [`architecture.md`](architecture.md).
> Prior-art and the RDNA4 `ROC_GLOBAL_CU_MASK`-is-dead finding are in
> [`prior-art.md`](prior-art.md).

## 2. Known limits

### Silicon / firmware — not fixable in userspace (AMD's to fix)

1. **No hardware partitioning** (no SR-IOV / MxGPU on consumer/workstation RDNA4;
   GIM is Instinct-only). Everything here is **software-cooperative**, not a
   hardware-isolated hypervisor.
2. **MES firmware concurrency wall ≈ 3 compute-saturating contexts.** Back-to-back
   on one card (16 CU each): 3 saturating GEMM tenants clean; **4 saturating →
   fault (×3)**; **4 *light*/idle tenants → clean (×2)**. So the wall is
   *concurrent compute-saturation*, not tenant count — light / inference-decode
   tenants pack much denser. Same class as the open upstream RDNA4 MES issues
   (e.g. dual-R9700 TP=2 deadlocks). Closed MES firmware.
3. **No fault isolation / no hardware fault domain.** One tenant's GPU fault
   resets the **whole card** → every tenant on it crashes and loses in-flight
   work. Recoverable in ~3 s **only with `amdgpu.gpu_recovery=1`** (without it:
   permanent hang → reboot). VRAM exhaustion is the exception — it's contained
   (cap → `ENOMEM`, no reset).
4. **No hardware bandwidth / cache QoS.** Infinity Cache (64 MB) and memory
   bandwidth are shared; the CU mask partitions compute units only.
5. **Concurrent queue-creation race.** 3+ queues created in the same instant race
   the MES `map_queues` → page fault; queue creation must be serialized.

### Operational constraints — manageable, but must be stated

6. **`amdgpu.gpu_recovery=1` is required** for multi-tenant use (turns any fault
   from a permanent hang into a ~3 s recoverable reset).
7. **Confining a black-box container needs a tiny tenant barrier.** The policy
   must land after the tenant's `kfd_process` exists but before its first compute
   queue; barrier-aware tenants handshake, barrier-unaware ones (stock llama.cpp)
   rely on retry + slow startup.
8. **Tenant launch must be serialized** through the control plane (uncoordinated
   simultaneous `docker run`s would race the MES).
9. **Out-of-tree KFD patches** (DKMS, SecureBoot off or self-signed, reboot) —
   not upstream.

## 3. Designed, **not yet validated** — needs the 8-card matrix

Cluster-level **fault-aware rescheduling** to mask the single-card blast radius:
when one card faults, the other tenants on it are rescheduled onto healthy cards
and restarted; the offending tenant is identified (the fault names its process)
and its submission rights are quarantined for a cooldown. This is how production
GPU clusters already absorb node/GPU failures (k8s reschedule + checkpoint
resume).

- **Feasible + standard**, and the pieces are partly in hand (the allocator
  already tracks per-card CU/VRAM; fault detection = we already count resets;
  attribution = parse the fault's `Process … pid …`).
- **Honest caveat — it is restart-based, not live migration.** A reset wipes GPU
  state, so migration means *restart elsewhere* (ideal for short/learning jobs,
  checkpointed training, reloadable inference servers — not a live context move).
- **The end-to-end claim — "one card faults, the cluster keeps working" — cannot
  be made until it is tested on the real 8-card matrix.** The scheduler logic can
  be built and unit-tested against a simulated multi-card pool beforehand so the
  hardware time is spent only on end-to-end validation.

## 4. Out of reach on consumer RDNA4 — needs Instinct (MI300X)

- Raising the ~3 saturating-tenant wall (MES firmware).
- True fault isolation (one tenant faulting without disturbing others) — needs a
  hardware fault domain (SR-IOV / CPX/SPX partitioning).

## 5. Honest positioning

> Single-card **driver-enforced, inescapable VRAM + CU + priority isolation** on
> consumer/workstation RDNA4 (gfx1201) is **validated** — including automatic
> allocation, heterogeneous coexistence (2–3 compute-heavy or many light
> tenants), and a measured, recoverable blast radius. The cluster-level
> fault-recovery layer that would mask single-card resets across an 8-card matrix
> is **designed and pending hardware validation**. Hardware fault isolation and
> >3 saturating tenants per card are silicon/firmware limits of consumer RDNA4.

Appropriate for **cooperative / trusted multi-tenancy** (a shared dev box, a
class of learners writing kernels, an internal team) — *not* a hostile-isolation
hypervisor.

## 6. Next steps & hardware asks

| Item | Needs |
|---|---|
| Build the multi-card scheduler + fault-attribution + quarantine logic | software only (do now, unit-test vs simulated pool) |
| Validate cluster fault-recovery end-to-end | **8-card RDNA4 matrix** |
| Optional single-card polish (idle-survival on reset, isolation overhead, k8s on kind/minikube) | single card (diminishing returns) |
| Break the ~3-tenant wall / true fault isolation | AMD MES firmware fix, or MI300X |
