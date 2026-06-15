# Model tenant — run a real LLM inside an isolated container

Answers: **"can a tenant run a model?"** — yes, a stock ROCm model server
(llama.cpp here; vLLM works the same way) runs inside a container and is confined
by the kernel-enforced policy with no code changes.

```sh
docker build -f Dockerfile.llamacpp -t rdna4ct/llamacpp-tenant .
./run_model_tenant.sh ./qwen3-4b-q4_k_m.gguf 6144 0-31
```

`run_model_tenant.sh`:
1. launches the llama.cpp container with `/dev/kfd` + `/dev/dri`,
2. resolves the container's host PID,
3. pins `{6144 MB VRAM, CU 0-31}` on it via `control_plane/set_policy --lock`,
4. streams the generated tokens — the model now runs on **half the card** with a
   hard VRAM cap it cannot exceed.

Run several at once (different `--name`, different `--cu` ranges) to put multiple
models on one physical card, each in its own CU partition. The
[`../../orchestrator/`](../../orchestrator/) does this for you and exposes
Prometheus metrics + a Kubernetes path.

## vLLM instead of llama.cpp

Use the `rocm/vllm` image as your tenant base; the isolation is identical
(it is enforced in the driver, below the runtime). Do **not** enable PyTorch
TunableOp on gfx1201 — it page-faults the GPU.
