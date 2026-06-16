# Orchestrator — allocate + isolate many tenants on one card

The single entry point tenants go through. It (1) **allocates** a disjoint CU
partition + a VRAM budget slice per tenant, (2) **serializes launch** so GPU
queues are not all created in the same instant, (3) **pins** the kernel-enforced
policy on the container PID, and (4) **reclaims** the slice when a tenant exits.

```sh
sudo SET_POLICY=../control_plane/set_policy python3 orchestrator.py     # :8080
# request 16 CUs + a 2 GB cap; the orchestrator picks a free, disjoint CU range
curl -XPOST localhost:8080/spawn -d '{"image":"rdna4ct/tenant-lite","cu_count":16,"vram_mb":2048,
  "volumes":["/opt/rocm-7.2.1:/opt/rocm-7.2.1:ro"],"env":{"LD_LIBRARY_PATH":"/opt/rocm-7.2.1/lib"},
  "cmd":["hipblaslt_tenant","4096","4096","4096","3000"]}'
curl localhost:8080/tenants     # {pool: {used_cu, free_cu, used_vram_mb, ...}, tenants: {...}}
curl localhost:8080/metrics     # Prometheus
```

Env: `GPU_TOTAL_CU=64` · `GPU_BUDGET_VRAM_MB=14336` · `LAUNCH_STAGGER_S=1.5` ·
`REAP=0` keeps exited containers for inspection.

## Allocator

CU partitions are **contiguous, even-aligned** (RDNA WGP = 2 CUs; the KFD CU mask
must be pairwise-enabled) and **disjoint**. `cu_count` is rounded up to even;
the lowest free block is assigned. VRAM is a simple budget. A request that
doesn't fit (`free_cu` exhausted / over VRAM budget) is rejected with **503**.
Slices are freed on `/kill` and by a reaper when a container exits.

## Startup barrier — why tenants need a tiny handshake

Applying a CU policy to a black-box container from outside is racy: the policy
must land **before** the tenant creates its first compute queue (or
create-time confinement misses it and the tenant runs on the whole card), and
the actual queue creation must be staggered. Launch-staggering alone doesn't
guarantee either, because tenants create their queue at their own pace.

So a tenant calls a 6-line barrier right after `hipSetDevice` (kfd_process now
exists, **no compute queue yet**): touch `$TENANT_BARRIER_DIR/ready`, block on
`…/go`. The orchestrator bind-mounts the barrier dir, waits for `ready`, applies
the policy, then writes `go`. This guarantees policy-before-first-queue (so
confinement actually bites) and lets the orchestrator release tenants one at a
time (so queue creation is serialized). `hipblaslt_tenant` and `saxpy_tenant`
have it; a barrier-unaware image (stock llama.cpp) falls back to a retry — its
slow model-load gives the policy time to land.

## What's validated (RX 9070 XT, gfx1201)

- **Confinement works through the orchestrator**: a single hipBLASLt tenant
  pinned to 16 CUs runs at **~40 TFLOPS**, not the **~145 TFLOPS** full-card
  speed — i.e. the policy lands before the queue thanks to the barrier.
- **2 tenants, heterogeneous**: a llama.cpp model (CU 0-15) + a hipBLASLt GEMM
  (CU 16-31) run **concurrently, each confined, zero GPU fault**, each correct.
- **2 GEMM tenants**: each confined to its half-partition (~25 TFLOPS each under
  shared power), clean.

## Known limit: it's compute-saturation, not tenant count

A tight back-to-back characterization on one card (each tenant pinned to 16 CUs,
counting GPU resets):

| concurrent tenants | workload | result |
|---|---|---|
| 3 | compute-saturating hipBLASLt 4096³ | ✅ clean (each confined) |
| **4** | **compute-saturating** hipBLASLt 4096³ | ❌ fault (×3) |
| **4** | **light** (same GEMM, idle between matmuls) | ✅ clean (×2) |

So the wall is **~3 concurrent *compute-saturating* contexts**, **not** the
number of tenants: 4 *light / latency-bound* tenants coexist fine; 4 *saturating*
tenants trip a gfx1201 **MES/firmware** fault (CPC page fault → reset). It's not
our isolation code (reproduces with plain GEMM, no policy involved) and isn't
fixable in userspace (closed MES firmware) — it's the same class as the open
upstream RDNA4 MES issues (e.g. dual-R9700 TP=2 deadlocks).

Practical guidance: **2–3 heavy compute-bound tenants per card; many more
light / inference-decode tenants** (matches the first article's 4 inference
containers). Report the minimal repro upstream; don't oversell 4× heavy
sustained compute on one consumer card.

## Kubernetes (`k8s/`)

See `policy-controller-daemonset.yaml` + `tenant-pod.yaml`. The same
allocate → barrier → policy flow maps to a privileged per-node controller that
reads pod annotations.
