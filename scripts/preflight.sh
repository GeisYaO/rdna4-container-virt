#!/usr/bin/env bash
# Preflight — verify the host can actually run the demo, and say exactly what is
# missing if not. Run this before quickstart.sh. Read-only except the optional
# CU-throttle probe (which sets a policy on a short-lived child of itself).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(dirname "$HERE")
ok=0; warn=0; fail=0
say(){ printf "%-44s %s\n" "$1" "$2"; }
pass(){ say "$1" "✅ $2"; ok=$((ok+1)); }
note(){ say "$1" "⚠️  $2"; warn=$((warn+1)); }
bad(){  say "$1" "❌ $2"; fail=$((fail+1)); }

echo "=== RDNA4 container-virt preflight ==="

# 1) RDNA4 GPU present on a KFD node
GPU_ID=""
for f in /sys/class/kfd/kfd/topology/nodes/*/gpu_id; do
  id=$(cat "$f" 2>/dev/null); [ "${id:-0}" != "0" ] && { GPU_ID=$id; break; }
done
if [ -n "$GPU_ID" ]; then pass "GPU on KFD" "gpu_id=$GPU_ID"; else bad "GPU on KFD" "no GPU node in /sys/class/kfd"; fi

if grep -qi gfx1201 /sys/class/kfd/kfd/topology/nodes/*/properties 2>/dev/null \
   || (command -v rocminfo >/dev/null && rocminfo 2>/dev/null | grep -qi gfx1201); then
  pass "RDNA4 (gfx1201)" "found"
else
  note "RDNA4 (gfx1201)" "not detected — patches target gfx1201; other gfx may differ"
fi

# 2) /dev/kfd accessible
[ -r /dev/kfd ] && pass "/dev/kfd" "readable" || note "/dev/kfd" "not readable (run as root / add to 'render' group)"

# 3) patched ioctls present (the SET_TENANT_POLICY symbol in the loaded module)
if [ -d /sys/module/amdgpu ]; then
  if sudo -n true 2>/dev/null && sudo grep -aqs "set_tenant_policy\|policy_cu_mask" /proc/kallsyms 2>/dev/null; then
    pass "patched amdgpu loaded" "SET_TENANT_POLICY present"
  else
    note "patched amdgpu loaded" "could not confirm via kallsyms; run isolation_tests to be sure"
  fi
else bad "amdgpu module" "not loaded"; fi

# 4) toolchain
command -v hipcc  >/dev/null && pass "hipcc"  "$(hipcc --version 2>/dev/null | head -1)" || bad "hipcc" "missing (install ROCm)"
ls /opt/rocm*/include/hipblaslt/hipblaslt.h >/dev/null 2>&1 && pass "hipBLASLt headers" "found" || note "hipBLASLt headers" "missing (tenant GEMM/python need them)"
command -v docker >/dev/null && pass "docker" "found" || note "docker" "missing (needed for container/model/k8s demos)"
python3 -c "import sys" 2>/dev/null && pass "python3" "found" || note "python3" "missing (orchestrator/python tenant)"

# 5) SecureBoot (unsigned module won't load if enabled)
if command -v mokutil >/dev/null; then
  if mokutil --sb-state 2>/dev/null | grep -qi "disabled"; then pass "SecureBoot" "disabled (unsigned module OK)"
  else note "SecureBoot" "enabled — sign the module or disable SecureBoot"; fi
fi

echo "----------------------------------------------"
echo "pass=$ok  warn=$warn  fail=$fail"
[ $fail -eq 0 ] && echo "→ ready: run scripts/quickstart.sh" || echo "→ fix the ❌ items first (see kernel_patches/README.md)"
exit $fail
