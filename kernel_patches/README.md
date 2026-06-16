# Kernel patches — driver-enforced multi-tenant isolation for KFD

These five patches extend the `amdgpu` KFD (Kernel Fusion Driver) so a
privileged control plane can pin **per-tenant VRAM, compute-unit (CU), and
queue-priority** limits that a tenant process **cannot escape** — regardless of
which userspace runtime it uses (HIP, hipBLASLt, PyTorch-ROCm, vLLM, …).

All patches are **default-off**: with no policy set, the module behaves
byte-for-byte like stock `amdgpu`.

| # | Patch | Adds | Touches |
|---|-------|------|---------|
| 01 | `01_set_vram_cap_amdgpu.patch` | per-process VRAM accounting + hard cap in the amdgpu allocator | `amd/amdgpu/…` |
| 01b | `01b_set_vram_cap_kfd_ioctl.patch` | `AMDKFD_IOC_SET_VRAM_CAP` ioctl + sysfs | `kfd_chardev.c`, `kfd_ioctl.h` |
| 02 | `02_evict_process_queues.patch` | `AMDKFD_IOC_EVICT_PROCESS_QUEUES` (control-plane preemption) | `kfd_chardev.c`, `kfd_ioctl.h` |
| 03 | `03_set_tenant_policy.patch` | `AMDKFD_IOC_SET_TENANT_POLICY` — control plane sets `{vram_cap, cu_mask, prio_max}` **for a target PID**; tenant self-config is clamped to it | `kfd_ioctl.h`, `kfd_priv.h`, `kfd_chardev.c` |
| 04 | `04_create_queue_cu_confine.patch` | apply the CU policy at **queue-create** time, so runtimes that never call `set_cu_mask` (HIP/ROCr default to all-CU) are still confined | `kfd_chardev.c` |
| 05 | `05_move_pdd_fields_to_struct_end.patch` | move the fields 01b/03 added into the **middle** of `struct kfd_process_device` to the **end**, so an incremental build can't shift stock field offsets (see "Build hygiene" below). Apply last. | `kfd_priv.h` |

> Patch 04 is the one that makes CU isolation work against the **vendor stack**.
> Without it, only runtimes that *voluntarily* call `set_cu_mask` get confined —
> stock HIP/hipBLASLt never do, so they would run on the whole card. See
> [`../docs/architecture.md`](../docs/architecture.md).

## Apply

```sh
sudo ./apply_and_build.sh     # backs up, applies 01→04, dkms build -j8 + install + update-initramfs
sudo reboot
../scripts/preflight.sh       # verify ioctls present + CU throttle actually bites
```

The patches are plain `patch -p1` unified diffs against the
`/usr/src/amdgpu-<ver>/` DKMS tree; `apply_and_build.sh` applies them there.
They were generated from, and verified to byte-identically reproduce, a
deployed `amdgpu-dkms 6.16.13` build on kernel `6.17.0-35-generic`.

## Build hygiene — always do a CLEAN rebuild after editing the patches

Patches 01/03 add fields to `struct kfd_process_device`. If you ever rebuild
**incrementally** and the build links some object files compiled against the old
struct with others compiled against the new one, every stock field *after* the
addition lands at the wrong offset in half the translation units → `pdd`
corruption → **intermittent GPU page faults** (`gfxhub page fault` → `MES … REMOVE_QUEUE`
→ reset) that look like a firmware bug but aren't. We hit exactly this: heavy
single-process workloads (e.g. PyTorch TunableOp tuning) page-faulted until a
clean rebuild made it vanish.

Rules:
- A fresh `patch -p1` followed by a **full** build is always safe.
- After editing anything, force a clean rebuild — `apply_and_build.sh` deletes
  every cached `*.o` under `/var/lib/dkms/amdgpu` before `dkms build` for exactly
  this reason. Never trust `dkms install --force` to pick up source edits; it can
  reinstall a stale prebuilt module.
- Best practice for your own additions: **append new struct fields at the end**,
  never insert mid-struct, so a stale object can't shift stock field offsets.

## Requirements / gotchas (learned the hard way)

- **SecureBoot must be disabled** (unsigned out-of-tree module) — or sign it.
- **Build with `-j8`, not `-j$(nproc)`** — the amdgpu module OOM-freezes a 32 GB
  box at `-j32`. `apply_and_build.sh` forces `MAKEFLAGS=-j8`.
- **`update-initramfs` is mandatory** — the module loads from the initramfs at
  boot; skip this and the kernel keeps loading the *old* module and the patch
  silently does nothing. `apply_and_build.sh` does it for you.
- Set `amdgpu.gpu_recovery=0` only if you are debugging; with recovery off a GPU
  page-fault requires a reboot.

## ABI

```c
/* AMDKFD_IOC_SET_TENANT_POLICY — privileged (CAP_SYS_ADMIN). 32-byte arg. */
struct kfd_ioctl_set_tenant_policy_args {
    __u64 cu_mask_ptr;      /* ptr to __u32[] allowed-CU bitmap; 0 = no CU policy   */
    __u64 vram_cap_bytes;   /* VRAM hard cap; 0 = no VRAM policy                     */
    __u32 target_pid;       /* tenant host PID (init namespace)                      */
    __u32 gpu_id;           /* KFD gpu_id (see /sys/class/kfd/kfd/topology/nodes/*)  */
    __u32 num_cu_mask;      /* CU bitmap bit count (multiple of 32); 0 = no CU policy */
    __u8  prio_max;         /* max queue priority; 0xFF = no priority policy          */
    __u8  lock;             /* 1 = clamp tenant self-config to policy (can't relax)   */
    __u16 pad;
};
#define AMDKFD_IOC_SET_TENANT_POLICY \
        _IOWR('K', 0x29, struct kfd_ioctl_set_tenant_policy_args)
```

See [`../control_plane/set_policy.c`](../control_plane/set_policy.c) for the
control-plane side that issues this ioctl.
