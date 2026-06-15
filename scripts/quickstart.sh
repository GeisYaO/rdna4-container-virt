#!/usr/bin/env bash
# Quickstart — build everything and demonstrate kernel-enforced multi-tenant
# isolation on one RDNA4 card. Run scripts/preflight.sh first.
#
# Stages:
#   1. build control plane + isolation acceptance tests + tenant examples
#   2. prove VRAM cap bites a HIP process            (isolation_tests/hip_cap_test)
#   3. prove a CU partition bites a HIP process       (isolation_tests/hip_cu_test: FULL vs HALF)
#   4. (optional, --tenants) launch 3 isolated hipBLASLt tenants on the one card
#      via the orchestrator and show the Prometheus metrics
#
# Needs the patched amdgpu module (kernel_patches/) + sudo for set_policy.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(dirname "$HERE")
cd "$ROOT"

echo "### 1. build"
make -C control_plane
make -C isolation_tests
make -C tenant_examples/hipblaslt_gemm
echo

echo "### 2. VRAM cap bites a stock HIP process"
sudo ./isolation_tests/hip_cap_test
echo

echo "### 3. CU partition bites a stock HIP process (FULL vs HALF card)"
echo "--- FULL (all CUs) ---"; sudo ./isolation_tests/hip_cu_test
echo "--- HALF (CU 0-31) ---"; sudo ./isolation_tests/hip_cu_test half
echo "(expect HALF ~= 0.6x FULL — the create_queue patch confines HIP even though it never calls set_cu_mask)"
echo

if [ "${1:-}" = "--tenants" ]; then
  echo "### 4. three isolated tenants on one card"
  SET_POLICY="$ROOT/control_plane/set_policy" PORT=8080 python3 orchestrator/orchestrator.py &
  ORCH=$!; sleep 1
  trap 'kill $ORCH 2>/dev/null || true' EXIT
  # Stagger launches: 3+ tenants creating GPU queues at the SAME instant races the
  # MES (gfx1201) -> page fault. The orchestrator serializes launches; we also
  # space the requests here. Concurrent *execution* afterwards is fine.
  for cu in 0-15 16-31 32-47; do
    curl -s -XPOST localhost:8080/spawn \
      -d "{\"image\":\"rdna4ct/hipblaslt-tenant\",\"vram_mb\":2048,\"cu\":\"$cu\",\"cmd\":[\"./hipblaslt_tenant\",\"4096\",\"4096\",\"4096\",\"100\"]}" ; echo
    sleep 1.5
  done
  echo "--- /metrics ---"; curl -s localhost:8080/metrics
  echo "--- /tenants ---"; curl -s localhost:8080/tenants
fi

echo
echo "Done. Each tenant ran the AMD official stack (hipBLASLt) confined to its own"
echo "VRAM cap + CU partition, enforced in the driver — no tenant cooperation needed."
