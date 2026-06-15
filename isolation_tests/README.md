# Isolation acceptance tests — kernel-enforced isolation works on the AMD official stack

These two minimal HIP programs prove that the kernel-enforced multi-tenant
isolation (the `kernel_patches/`) confines a **stock HIP / hipBLASLt / PyTorch-ROCm**
process — i.e. the isolation is **runtime-agnostic**, not specific to any compiler.

They use the raw KFD ioctls directly (no T0, no special runtime) — the same
mechanism a privileged control plane uses to set per-tenant policy.

## `hip_cap_test.cpp` — VRAM hard cap
Sets a 512 MB VRAM cap on the calling HIP process (`AMDKFD_IOC_SET_VRAM_CAP`),
then loops `hipMalloc(256 MB)`. The kernel rejects the alloc that crosses the cap.
→ **VRAM cap is enforced on the KFD alloc path, which HIP/hipBLASLt use → caught
automatically, zero integration.**

Expected: `✅ cap 仍卡 HIP (停 256MB)` (the 2nd 256 MB alloc → `out of memory`).

## `hip_cu_test.cpp` — CU spatial partition
Sets a half-card CU policy (CU 0-31 of 64) on the process (`AMDKFD_IOC_SET_TENANT_POLICY`),
then runs a compute-bound kernel, comparing FULL vs HALF throughput.

Expected **after the `phase_h3_create_queue_cu_confine` patch**:
`HALF ≈ 0.6× FULL` (measured: FULL 5998 / HALF 3594 GFLOP/s on RX 9070 XT).
**Before** the create-queue patch, HALF ≈ FULL (HIP never calls `set_cu_mask`, so
the reactive-only enforcement missed it — that gap is exactly what the patch fixes).

## Build & run
```sh
# adjust gpu_id (3197 here) to your gfx node: cat /sys/class/kfd/kfd/topology/nodes/*/gpu_id
hipcc hip_cap_test.cpp -o hip_cap_test
hipcc hip_cu_test.cpp  -o hip_cu_test
sudo ./hip_cap_test
sudo ./hip_cu_test           # FULL
sudo ./hip_cu_test half      # HALF (CU0-31) — needs CAP_SYS_ADMIN to set policy on self
```

Requires the patched amdgpu DKMS module (see `../../kernel_patches/`).
