# Prior art & how this differs

GPU container virtualization on AMD is not new — so we state precisely what is
and isn't novel here, and back the distinction with a reproducible local test.

## What already exists

- **HAMi** (Project-HAMi) — mature open-source k8s GPU virtualization. Has AMD
  ROCm support, and a CU-partition prototype.
- **AMD GPU Operator / k8s-device-plugin** — whole-GPU scheduling.
- **AMD GPU DRA driver** — Dynamic Resource Allocation, multiple containers share
  a GPU.
- **MI300X compute partitioning (CPX/SPX)** + **SR-IOV/MxGPU (GIM)** — *hardware*
  partitioning, **Instinct only**.

So: **we do not claim "first container virtualization on AMD".** That would be
false.

## The actual gap on RDNA4 (consumer/workstation)

Two findings, both reproduced locally on a Radeon RX 9070 XT (gfx1201):

### 1. HAMi's CU mechanism does not work on RDNA4

HAMi partitions CUs with the **`ROC_GLOBAL_CU_MASK`** environment variable
(verified in HAMi source: `pkg/device/amd/device.go` ships memory-only with
`ResourceCoreName:""`/`Coresreq:0`; the CU-partition prototype in issue #1707
states *"Rather than using HSA_CU_MASK, this implementation uses
`ROC_GLOBAL_CU_MASK`"* and is tested only on Instinct MI300X).

Local test on gfx1201, identical HIP compute kernel:

| Setting | Throughput | Effect |
|---------|-----------|--------|
| `ROC_GLOBAL_CU_MASK=0:0-31` (full) | 6651 GFLOP/s | baseline |
| `ROC_GLOBAL_CU_MASK=0:0-3` (4 CU) | 6029 GFLOP/s | **none — completely ignored** |
| `HSA_CU_MASK=0:0-31` (32 CU) | 3583 GFLOP/s (0.60×) | works |
| `HSA_CU_MASK=0:0-3` (4 CU) | 493 GFLOP/s (0.082× ≈ 4/64) | works, scales correctly |

→ **`ROC_GLOBAL_CU_MASK` is a no-op on RDNA4.** HAMi's CU partitioning therefore
does not function on this hardware (and HAMi never tested it there).

### 2. The only working stock mechanism is cooperative

`HSA_CU_MASK` works, but it is an environment variable the tenant sets on itself
— it can `unset` it and reclaim the whole card. No driver enforcement.

## What this project adds

A small set of out-of-tree KFD patches that move the limit into the kernel:

- CU partition + VRAM cap + priority ceiling are set **by a privileged control
  plane for a target PID**, and the tenant **cannot relax them** (clamped at the
  ioctl/queue-create level).
- It confines the **AMD official stack** (HIP/hipBLASLt/PyTorch-ROCm/vLLM), not
  just a cooperating custom runtime — because patch 04 applies the policy at
  queue-create, where even all-CU default runtimes are caught.

## Defensible claim

> *To our knowledge, this is the first **working, driver-enforced (inescapable)**
> multi-tenant compute + memory isolation for consumer/workstation-class
> **RDNA4** — where HAMi's CU mechanism (`ROC_GLOBAL_CU_MASK`) is non-functional
> and the only stock alternative (`HSA_CU_MASK`) is cooperative/bypassable —
> plus zero-copy dma-buf weight sharing.*

Narrow, accurate, locally reproducible (`isolation_tests/`), and not refuted by
HAMi or AMD's existing Instinct-class offerings.
