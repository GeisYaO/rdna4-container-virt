#!/usr/bin/env bash
# Apply the RDNA4 container-virtualization KFD patches to the amdgpu DKMS source,
# rebuild the module, and install it. One-time, privileged, needs a reboot.
#
# Tested on: Ubuntu 24.04, amdgpu-dkms 6.16.13, kernel 6.17.0-35-generic,
#            Radeon RX 9070 XT / Pro R9700 (gfx1201 / Navi 48).
#
# Prerequisites:
#   - SecureBoot DISABLED (unsigned out-of-tree module), or sign the module yourself.
#   - amdgpu-dkms already installed (this patches its source in place).
#   - Run as root.
set -euo pipefail

# --- locate the DKMS amdgpu source tree -------------------------------------
SRC=$(ls -d /usr/src/amdgpu-*/ 2>/dev/null | head -1)
[ -z "$SRC" ] && { echo "ERROR: no /usr/src/amdgpu-* DKMS source found. Install amdgpu-dkms first."; exit 1; }
SRC=${SRC%/}
VER=$(basename "$SRC" | sed 's/^amdgpu-//')
KREL=$(uname -r)
HERE=$(cd "$(dirname "$0")" && pwd)
echo "DKMS source : $SRC  (version $VER)"
echo "Kernel      : $KREL"

# --- back up, then apply every patch in order -------------------------------
STAMP=$(date +%Y%m%d_%H%M%S)
for p in 01_set_vram_cap_amdgpu.patch 01b_set_vram_cap_kfd_ioctl.patch \
         02_evict_process_queues.patch 03_set_tenant_policy.patch \
         04_create_queue_cu_confine.patch \
         05_move_pdd_fields_to_struct_end.patch; do
  echo "=== applying $p ==="
  # dry-run first; skip if already applied (idempotent re-runs)
  if patch -p1 -d "$SRC" --dry-run --silent -R < "$HERE/$p" >/dev/null 2>&1; then
    echo "    (already applied — skipping)"
    continue
  fi
  patch -p1 -d "$SRC" --backup --suffix=".pre_${STAMP}" < "$HERE/$p"
done

# --- rebuild + install the DKMS module --------------------------------------
# IMPORTANT: build with bounded parallelism. The amdgpu module is huge; the
# default `make -j$(nproc)` peaks well over 30 GB RAM and will OOM-freeze a
# 32 GB box. -j8 is safe. (Set in dkms.conf MAKE, but force it here too.)
#
# CRITICAL — GUARANTEED-CLEAN BUILD. These patches add fields to
# `struct kfd_process_device`. If an incremental build links some .o compiled
# against the OLD struct with some against the NEW one, every field offset after
# the addition is wrong in half the translation units -> pdd corruption ->
# intermittent GPU page faults that are maddening to diagnose (we hit exactly
# this: TunableOp/heavy workloads page-faulted until a clean rebuild fixed it).
# We force a full recompile by deleting every cached object before building.
# A fresh `patch -p1` + this clean build is always safe; the danger is ONLY
# incremental rebuilds. See kernel_patches/README.md "Build hygiene".
echo "=== dkms remove + NUKE cached objects + build/install (amdgpu/$VER) ==="
dkms remove  -m amdgpu -v "$VER" -k "$KREL" 2>/dev/null || true
find /var/lib/dkms/amdgpu -name '*.o' -delete 2>/dev/null || true
MAKEFLAGS="-j8" dkms build  -m amdgpu -v "$VER" -k "$KREL"
dkms install -m amdgpu -v "$VER" -k "$KREL" --force

# --- refresh initramfs ------------------------------------------------------
# CRITICAL: the patched amdgpu is loaded from the initramfs at boot. Without
# this, the kernel keeps loading the OLD module from the stale initramfs and
# the patch silently does nothing.
echo "=== update-initramfs ==="
update-initramfs -u -k "$KREL"

cat <<EOF

================================================================================
 Done. REBOOT now, then verify with:  ../scripts/preflight.sh
   - confirms the new ioctls (SET_VRAM_CAP / SET_TENANT_POLICY) are present
   - confirms a CU policy actually throttles a HIP process (HALF ~= 0.6x FULL)
 If SecureBoot is enabled you must sign the module before it will load.
================================================================================
EOF
