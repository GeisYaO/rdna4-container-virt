#!/usr/bin/env bash
# Diagnostic for the concurrent CU-mask soft-hang. Requires gpu_recovery=1 so a
# fault RESETS+RECOVERS instead of hard-hanging (set amdgpu.gpu_recovery=1 in
# grub and reboot first). Runs two staged concurrent experiments to isolate
# whether the hang is (A) general concurrency or (B) the patch-04 create-time
# CU-mask remap.
#
# Run from repo root after reboot:  scripts/diagnose_concurrent.sh
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(dirname "$HERE")
cd "$ROOT"
LOG=/home/geis/cc_diag; mkdir -p $LOG

echo "=== gpu_recovery state (MUST be 1 for safe diagnosis) ==="
rec=$(cat /sys/module/amdgpu/parameters/gpu_recovery)
echo "gpu_recovery = $rec"
[ "$rec" = "1" ] || { echo "ABORT: gpu_recovery != 1 — a fault would hard-hang. Fix grub + reboot first."; exit 1; }

make -C isolation_tests >/dev/null 2>&1
PRE_RESET=$(dmesg 2>/dev/null | grep -c "GPU reset")

echo
echo "############ STAGE 1: 2 concurrent, NO policy (patch-04 no-op, FULL card each) ############"
echo "# If this is CLEAN -> concurrency itself is fine, the create-time CU remap is the trigger."
./isolation_tests/hip_cu_test > $LOG/s1_a.log 2>&1 &
P1=$!
./isolation_tests/hip_cu_test > $LOG/s1_b.log 2>&1 &
P2=$!
wait $P1; R1=$?
wait $P2; R2=$?
echo "--- stage1 outputs ---"; cat $LOG/s1_a.log $LOG/s1_b.log
echo "exit: a=$R1 b=$R2"
S1_RESET=$(dmesg 2>/dev/null | grep -c "GPU reset")
if [ "$S1_RESET" -gt "$PRE_RESET" ]; then
  echo ">>> STAGE 1 FAULTED (GPU reset fired) -> hang is GENERAL CONCURRENCY, not patch 04."
  echo ">>> stopping here; let the GPU settle."; exit 0
fi
echo ">>> STAGE 1 CLEAN: plain concurrency works."

echo
echo "############ STAGE 2: 2 concurrent, WITH CU policy (patch-04 create-time remap) ############"
echo "# CU 0-31 and 32-63 (disjoint halves). If THIS faults -> confirms patch-04 remap is the cause."
./isolation_tests/hip_cu_test 0-31  > $LOG/s2_a.log 2>&1 &
P1=$!
./isolation_tests/hip_cu_test 32-63 > $LOG/s2_b.log 2>&1 &
P2=$!
wait $P1; R1=$?
wait $P2; R2=$?
echo "--- stage2 outputs ---"; cat $LOG/s2_a.log $LOG/s2_b.log
echo "exit: a=$R1 b=$R2"
S2_RESET=$(dmesg 2>/dev/null | grep -c "GPU reset")
if [ "$S2_RESET" -gt "$S1_RESET" ]; then
  echo ">>> STAGE 2 FAULTED (GPU reset fired) while STAGE 1 was clean"
  echo ">>> ROOT CAUSE CONFIRMED: patch-04 create-time CU-mask remap is unsafe under concurrency."
else
  echo ">>> STAGE 2 CLEAN too: patch-04 concurrent CU isolation actually works here."
  echo ">>> (then the original 3-way hang may need 3+ procs / lock=1 / timing to reproduce.)"
fi
echo
echo "recent GPU reset / fault lines:"
dmesg 2>/dev/null | grep -iE "GPU reset|page fault|MES" | tail -6
