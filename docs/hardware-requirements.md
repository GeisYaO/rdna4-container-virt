# Hardware & system requirements

## GPU

- **RDNA4 / gfx1201** — Radeon RX 9070 XT or Radeon AI Pro R9700 (Navi 48, 64 CU).
  The kernel patches are written and verified for `gfx1201`. Other gfx targets
  may work for VRAM cap (allocator path is generic) but the CU-mask bit layout
  and ioctl plumbing are validated only on gfx1201.

## OS / driver

- **Ubuntu 24.04** (tested), kernel **6.17.0-35-generic**.
- **amdgpu-dkms 6.16.13** installed (the patches modify its source in place).
- **ROCm 7.2.1** for the userspace (hipcc, hipBLASLt).

## Firmware / boot

- **SecureBoot disabled** — the rebuilt DKMS module is unsigned. (Alternatively,
  enroll your own MOK and sign it.)
- Optional: `amdgpu.gpu_recovery=0` only when debugging. With recovery off, a GPU
  page-fault needs a reboot; leave recovery on for normal multi-tenant use.

## Privileges

- Building/installing the module and running the control plane need **root**
  (CAP_SYS_ADMIN for `AMDKFD_IOC_SET_TENANT_POLICY`).
- Tenants run unprivileged; they only need `/dev/kfd` + `/dev/dri` (the `render`
  / `video` groups).

## Build resources

- The amdgpu DKMS module is large. Build with **`-j8`**, not `-j$(nproc)` —
  `-j32` peaks >30 GB RAM and OOM-freezes a 32 GB box. `apply_and_build.sh`
  forces this.

## Verify

```sh
cat /sys/class/kfd/kfd/topology/nodes/*/gpu_id     # find your GPU gpu_id
scripts/preflight.sh                               # checks all of the above
```
