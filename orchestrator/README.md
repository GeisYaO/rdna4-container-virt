# Orchestrator — many isolated tenants on one card

Two deployment surfaces over the same enforcement primitive
(`control_plane/set_policy` → `AMDKFD_IOC_SET_TENANT_POLICY`):

## 1. Host daemon (`orchestrator.py`, stdlib only)

```sh
sudo SET_POLICY=../control_plane/set_policy python3 orchestrator.py     # :8080
curl -XPOST localhost:8080/spawn -d '{"image":"rdna4ct/hipblaslt-tenant","vram_mb":4096,"cu":"0-31","cmd":["./hipblaslt_tenant","4096","4096","4096","200"]}'
curl localhost:8080/tenants
curl localhost:8080/metrics        # Prometheus: rdna4ct_tenant_vram_cap_bytes / _cu_count / rdna4ct_tenants
```

Each `/spawn` launches a container, resolves its host PID, and pins
`{VRAM cap, CU partition}` on it (locked, so the tenant can't relax it).
`/metrics` is Prometheus exposition format — point a scrape at it for a per-tenant
dashboard.

## 2. Kubernetes (`k8s/`)

- `policy-controller-daemonset.yaml` — one privileged controller per GPU node;
  reads `rdna4ct.io/vram-mb` / `rdna4ct.io/cu` pod annotations and applies the
  policy to each tenant container's PID.
- `tenant-pod.yaml` — an example annotated tenant pod (any ROCm image).

The container images are unmodified ROCm workloads — isolation is enforced in the
driver, **below** the runtime, so nothing in the tenant needs to cooperate.

### Honest scope

This gives **working, driver-enforced** VRAM + CU + priority isolation today. It
does **not** yet ship a scheduler-integrated device plugin that advertises CU as
a first-class schedulable resource (`amd.com/gpu-cu`) — packing decisions are
made by whoever sets the annotations. That device plugin is additive and is the
natural next step for production k8s bin-packing.
