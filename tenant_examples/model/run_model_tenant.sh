#!/usr/bin/env bash
# Run a llama.cpp model-serving tenant in a container, confined by a per-tenant
# GPU policy. The control plane pins the policy on the container's main PID; the
# patched KFD driver enforces it for the whole model server.
#
#   ./run_model_tenant.sh /path/to/model.gguf [vram_mb] [cu_range]
#   ./run_model_tenant.sh ./qwen3-4b-q4_k_m.gguf 6144 0-31
#
# Requires: the patched amdgpu module (kernel_patches/) + ../../control_plane/set_policy.
set -euo pipefail
MODEL=${1:?usage: run_model_tenant.sh <model.gguf> [vram_mb] [cu_range]}
VRAM_MB=${2:-6144}
CU=${3:-0-31}
HERE=$(cd "$(dirname "$0")" && pwd)
SETPOL="$HERE/../../control_plane/set_policy"
[ -x "$SETPOL" ] || { echo "build the control plane first: (cd ../../control_plane && make)"; exit 1; }

NAME="llamacpp-tenant-$$"
echo "[model-tenant] launching container $NAME with $MODEL"
docker run -d --name "$NAME" \
    --device=/dev/kfd --device=/dev/dri \
    --security-opt seccomp=unconfined --group-add video \
    -v "$(dirname "$(realpath "$MODEL")")":/models \
    rdna4ct/llamacpp-tenant \
    --model "/models/$(basename "$MODEL")" -ngl 999 -p "Hello, my name is" -n 64

# resolve the container's host-side main PID and pin the GPU policy on it
PID=$(docker inspect -f '{{.State.Pid}}' "$NAME")
echo "[model-tenant] container PID=$PID — pinning policy: ${VRAM_MB}MB VRAM, CU $CU"
sudo "$SETPOL" --pid "$PID" --vram-mb "$VRAM_MB" --cu "$CU" --lock

echo "[model-tenant] streaming output (the model now runs confined to CU $CU / ${VRAM_MB}MB):"
docker logs -f "$NAME" || true
docker rm -f "$NAME" >/dev/null 2>&1 || true
