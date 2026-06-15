#!/usr/bin/env python3
"""Orchestrator — spawn isolated GPU tenants on one RDNA4 card, expose metrics.

A minimal control plane (stdlib only) that ties the pieces together:
  POST /spawn   {"image","vram_mb","cu","cmd"}  -> launch a tenant container and
                pin its per-tenant GPU policy via control_plane/set_policy
  GET  /tenants                                  -> list live tenants + their policy
  GET  /metrics                                  -> Prometheus exposition format
  POST /kill    {"id"}                            -> stop a tenant

This is the host-side daemon. For Kubernetes, the same set_policy call is made
from a privileged DaemonSet after the pod's container starts (see k8s/).

Run:  sudo python3 orchestrator.py            # needs CAP_SYS_ADMIN for set_policy
Env:  SET_POLICY=../control_plane/set_policy  PORT=8080
"""
import json, os, subprocess, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SET_POLICY = os.environ.get("SET_POLICY", os.path.join(os.path.dirname(__file__), "..", "control_plane", "set_policy"))
PORT       = int(os.environ.get("PORT", "8080"))
GPU_ID     = os.environ.get("GPU_ID", "")          # "" = auto-detect in set_policy

_lock = threading.Lock()
_tenants = {}     # id -> {container, pid, vram_mb, cu, image, started}

# gfx1201/MES races if 3+ tenants create their GPU queues at the SAME instant
# (concurrent KFD queue creation -> MES map_queues race -> gfxhub page fault).
# Serializing tenant *launch* (queue creation) fixes it; concurrent *execution*
# is fine. We hold a launch lock and enforce a minimum gap between launches.
_launch_lock = threading.Lock()
LAUNCH_STAGGER_S = float(os.environ.get("LAUNCH_STAGGER_S", "1.5"))

def _cu_count(cu):
    if not cu: return None
    a, b = cu.split("-"); return int(b) - int(a) + 1

def spawn(image, vram_mb, cu, cmd):
    tid = f"tenant-{int(time.time()*1000)%10_000_000}"
    run = ["docker", "run", "-d", "--name", tid,
           "--device=/dev/kfd", "--device=/dev/dri",
           "--security-opt", "seccomp=unconfined", "--group-add", "video", image]
    if cmd: run += cmd if isinstance(cmd, list) else ["sh", "-c", cmd]

    # Serialize launch so tenants don't create GPU queues simultaneously (MES race).
    with _launch_lock:
        cid = subprocess.check_output(run).decode().strip()
        pid = subprocess.check_output(["docker", "inspect", "-f", "{{.State.Pid}}", cid]).decode().strip()

        args = [SET_POLICY, "--pid", pid, "--lock"]
        if vram_mb: args += ["--vram-mb", str(vram_mb)]
        if cu:      args += ["--cu", cu]
        if GPU_ID:  args += ["--gpu", GPU_ID]
        subprocess.check_call(args)
        time.sleep(LAUNCH_STAGGER_S)   # let this tenant's queues map before the next launch

    with _lock:
        _tenants[tid] = {"container": cid[:12], "pid": int(pid), "vram_mb": vram_mb,
                         "cu": cu, "cu_count": _cu_count(cu), "image": image, "started": time.time()}
    return tid

def kill(tid):
    with _lock:
        t = _tenants.pop(tid, None)
    if t: subprocess.call(["docker", "rm", "-f", tid], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return bool(t)

def metrics():
    out = ["# HELP rdna4ct_tenant_vram_cap_bytes Per-tenant VRAM hard cap.",
           "# TYPE rdna4ct_tenant_vram_cap_bytes gauge",
           "# HELP rdna4ct_tenant_cu_count Compute units allotted to the tenant.",
           "# TYPE rdna4ct_tenant_cu_count gauge",
           "# HELP rdna4ct_tenants Number of live tenants.",
           "# TYPE rdna4ct_tenants gauge"]
    with _lock:
        out.append(f"rdna4ct_tenants {len(_tenants)}")
        for tid, t in _tenants.items():
            lbl = f'{{tenant="{tid}",image="{t["image"]}"}}'
            if t["vram_mb"]: out.append(f"rdna4ct_tenant_vram_cap_bytes{lbl} {t['vram_mb']*1024*1024}")
            if t["cu_count"]: out.append(f"rdna4ct_tenant_cu_count{lbl} {t['cu_count']}")
    return "\n".join(out) + "\n"

class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        b = body.encode() if isinstance(body, str) else body
        self.send_response(code); self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path == "/metrics": self._send(200, metrics(), "text/plain; version=0.0.4")
        elif self.path == "/tenants":
            with _lock: self._send(200, json.dumps(_tenants, indent=2))
        elif self.path in ("/", "/health"): self._send(200, json.dumps({"ok": True}))
        else: self._send(404, json.dumps({"error": "not found"}))
    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(n) or b"{}")
        try:
            if self.path == "/spawn":
                tid = spawn(req["image"], req.get("vram_mb"), req.get("cu"), req.get("cmd"))
                self._send(200, json.dumps({"id": tid, **_tenants[tid]}))
            elif self.path == "/kill":
                self._send(200, json.dumps({"killed": kill(req["id"])}))
            else: self._send(404, json.dumps({"error": "not found"}))
        except Exception as e:
            self._send(500, json.dumps({"error": str(e)}))
    def log_message(self, *a): pass

if __name__ == "__main__":
    print(f"[orchestrator] listening on :{PORT}  set_policy={SET_POLICY}")
    ThreadingHTTPServer(("0.0.0.0", PORT), H).serve_forever()
