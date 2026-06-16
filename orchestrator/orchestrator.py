#!/usr/bin/env python3
"""Orchestrator — allocate + spawn isolated GPU tenants on one RDNA4 card.

A minimal control plane (stdlib only) and the single entry point tenants must go
through (independent `docker run`s would (a) race the gfx1201 MES if they create
queues at the same instant and (b) collide on CU ranges). It:
  - ALLOCATES a disjoint CU partition + a VRAM budget slice per tenant
  - SERIALIZES launch (so queue creation is staggered, avoiding the MES race)
  - PINS the kernel-enforced policy on the container PID (control_plane/set_policy)
  - RECLAIMS the partition + VRAM when a tenant exits (reaper)

  POST /spawn  {"image","cmd","cu_count"|"cu","vram_mb"} -> allocate + launch
  POST /kill   {"id"}                                     -> stop + reclaim
  GET  /tenants                                           -> tenants + free pool
  GET  /metrics                                           -> Prometheus

Run:  sudo python3 orchestrator.py
Env:  SET_POLICY=../control_plane/set_policy  PORT=8080
      GPU_TOTAL_CU=64  GPU_BUDGET_VRAM_MB=14336  LAUNCH_STAGGER_S=1.5
"""
import json, os, subprocess, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SET_POLICY   = os.environ.get("SET_POLICY", os.path.join(os.path.dirname(__file__), "..", "control_plane", "set_policy"))
PORT         = int(os.environ.get("PORT", "8080"))
GPU_ID       = os.environ.get("GPU_ID", "")
TOTAL_CU     = int(os.environ.get("GPU_TOTAL_CU", "64"))        # gfx1201 = 64 CU
BUDGET_VRAM  = int(os.environ.get("GPU_BUDGET_VRAM_MB", "14336"))  # 16 GB - ~2 GB compositor reserve
LAUNCH_STAGGER_S = float(os.environ.get("LAUNCH_STAGGER_S", "1.5"))

_lock = threading.Lock()          # guards _tenants + the allocator state
_tenants = {}                     # id -> {container,pid,cu,cu_count,vram_mb,image,started}
_launch_lock = threading.Lock()   # serialize queue creation (MES race fix)

# ── allocator ───────────────────────────────────────────────────────────────
# CU partitions are contiguous, even-aligned (RDNA WGP = 2 CUs; the KFD CU mask
# must be pairwise-enabled), disjoint across tenants. VRAM is a simple budget.
def _alloc_cu(n):
    """Reserve the lowest free even-aligned contiguous block of n CUs. _lock held."""
    n = max(2, (n + 1) & ~1)                       # round up to even (WGP)
    occupied = [(t["cu_first"], t["cu_last"]) for t in _tenants.values() if t.get("cu_first") is not None]
    for s in range(0, TOTAL_CU - n + 1, 2):        # even starts only
        e = s + n - 1
        if all(e < a or s > b for (a, b) in occupied):
            return s, e
    return None                                    # no room

def _vram_used():
    return sum(t["vram_mb"] or 0 for t in _tenants.values())

def allocate(cu_count, cu_explicit, vram_mb):
    """Pick a CU partition + check VRAM budget. _lock held. Returns (first,last)."""
    if cu_explicit:                                # manual override: honor + register
        a, b = (int(x) for x in cu_explicit.split("-"))
        if any(not (b < t["cu_first"] or a > t["cu_last"])
               for t in _tenants.values() if t.get("cu_first") is not None):
            raise ValueError(f"CU {cu_explicit} overlaps an existing tenant")
        first, last = a, b
    else:
        blk = _alloc_cu(cu_count or 16)
        if blk is None:
            raise ValueError(f"no free CU block for cu_count={cu_count} (free pool exhausted)")
        first, last = blk
    if vram_mb and _vram_used() + vram_mb > BUDGET_VRAM:
        raise ValueError(f"VRAM budget exceeded: {_vram_used()}+{vram_mb} > {BUDGET_VRAM} MB")
    return first, last

# ── spawn / kill / reap ─────────────────────────────────────────────────────
def spawn(image, vram_mb, cu_count, cu_explicit, cmd, volumes=None, env=None):
    tid = f"tenant-{int(time.time()*1000)%10_000_000}"
    with _lock:                                    # reserve the slice atomically
        first, last = allocate(cu_count, cu_explicit, vram_mb)
        _tenants[tid] = {"container": None, "pid": None, "cu_first": first, "cu_last": last,
                         "cu": f"{first}-{last}", "cu_count": last - first + 1,
                         "vram_mb": vram_mb, "image": image, "started": time.time()}
    # Per-tenant barrier dir (host) bind-mounted into the container. A barrier-aware
    # tenant touches <dir>/ready after HIP init (kfd_process exists, no compute queue
    # yet) and blocks on <dir>/go. This lets us pin the CU policy BEFORE the tenant's
    # first queue is created (so it actually confines) and lets us release tenants one
    # at a time (so queue creation is serialized — no concurrent-create MES race).
    bdir = f"/tmp/rdna4ct-barrier-{tid}"; os.makedirs(bdir, exist_ok=True)
    ready, go = os.path.join(bdir, "ready"), os.path.join(bdir, "go")
    try:
        run = ["docker", "run", "-d", "--name", tid,
               "--device=/dev/kfd", "--device=/dev/dri",
               "--security-opt", "seccomp=unconfined", "--group-add", "video",
               "-v", f"{bdir}:/barrier", "-e", "TENANT_BARRIER_DIR=/barrier"]
        for v in (volumes or []): run += ["-v", v]          # "host:container[:ro]"
        for k, val in (env or {}).items(): run += ["-e", f"{k}={val}"]
        run.append(image)
        if cmd: run += cmd if isinstance(cmd, list) else ["sh", "-c", cmd]
        with _launch_lock:                         # serialize launch + queue creation
            cid = subprocess.check_output(run).decode().strip()
            pid = subprocess.check_output(["docker", "inspect", "-f", "{{.State.Pid}}", cid]).decode().strip()
            args = [SET_POLICY, "--pid", pid, "--cu", f"{first}-{last}", "--lock"]
            if vram_mb: args += ["--vram-mb", str(vram_mb)]
            if GPU_ID:  args += ["--gpu", GPU_ID]
            # Wait for a barrier-aware tenant to reach the barrier (ready). If it
            # never does (barrier-unaware image, e.g. stock llama.cpp), fall through
            # and rely on retry + the tenant's own slow startup for the policy to land.
            t0 = time.time(); barrier = False
            while time.time() - t0 < 6:
                if os.path.exists(ready): barrier = True; break
                time.sleep(0.05)
            # Apply the policy (retry: kfd_process appears once the tenant opens /dev/kfd).
            deadline = time.time() + 10
            while subprocess.call(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) != 0:
                if time.time() > deadline:
                    raise RuntimeError(f"set_policy never took for pid {pid} "
                                       f"(tenant never opened /dev/kfd / exited early?)")
                time.sleep(0.1)
            if barrier:
                open(go, "w").close()              # release tenant -> it now makes a confined queue
            time.sleep(LAUNCH_STAGGER_S)           # space out queue creation across tenants
        with _lock:
            _tenants[tid].update(container=cid[:12], pid=int(pid), bdir=bdir)
        return tid
    except Exception:
        with _lock: _tenants.pop(tid, None)        # release the reservation on failure
        subprocess.call(["docker", "rm", "-f", tid], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.call(["rm", "-rf", bdir], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        raise

def _cleanup(tid, t):
    subprocess.call(["docker", "rm", "-f", tid], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if t and t.get("bdir"):
        subprocess.call(["rm", "-rf", t["bdir"]], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def kill(tid):
    with _lock:
        t = _tenants.pop(tid, None)                # frees its CU + VRAM slice
    if t: _cleanup(tid, t)
    return bool(t)

def reaper():
    """Reclaim CU + VRAM from tenants whose container has exited."""
    while True:
        time.sleep(3)
        with _lock:
            ids = [tid for tid, t in _tenants.items() if t["container"]]
        for tid in ids:
            try:
                run = subprocess.check_output(["docker", "inspect", "-f", "{{.State.Running}}", tid],
                                              stderr=subprocess.DEVNULL).decode().strip()
            except subprocess.CalledProcessError:
                run = "false"                      # container gone
            if run != "true":
                with _lock: t = _tenants.pop(tid, None)
                _cleanup(tid, t)

def pool():
    with _lock:
        used_cu = sum(t["cu_count"] for t in _tenants.values())
        return {"total_cu": TOTAL_CU, "used_cu": used_cu, "free_cu": TOTAL_CU - used_cu,
                "budget_vram_mb": BUDGET_VRAM, "used_vram_mb": _vram_used(),
                "free_vram_mb": BUDGET_VRAM - _vram_used(), "tenants": len(_tenants)}

def metrics():
    p = pool()
    out = ["# TYPE rdna4ct_tenants gauge", f"rdna4ct_tenants {p['tenants']}",
           "# TYPE rdna4ct_free_cu gauge", f"rdna4ct_free_cu {p['free_cu']}",
           "# TYPE rdna4ct_free_vram_mb gauge", f"rdna4ct_free_vram_mb {p['free_vram_mb']}",
           "# TYPE rdna4ct_tenant_cu_count gauge",
           "# TYPE rdna4ct_tenant_vram_cap_bytes gauge"]
    with _lock:
        for tid, t in _tenants.items():
            lbl = f'{{tenant="{tid}",image="{t["image"]}",cu="{t["cu"]}"}}'
            out.append(f"rdna4ct_tenant_cu_count{lbl} {t['cu_count']}")
            if t["vram_mb"]: out.append(f"rdna4ct_tenant_vram_cap_bytes{lbl} {t['vram_mb']*1024*1024}")
    return "\n".join(out) + "\n"

class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        b = body.encode() if isinstance(body, str) else body
        self.send_response(code); self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path == "/metrics": self._send(200, metrics(), "text/plain; version=0.0.4")
        elif self.path == "/tenants":
            p = pool()                              # pool() takes _lock itself; don't nest
            with _lock: body = json.dumps({"pool": p, "tenants": dict(_tenants)}, indent=2)
            self._send(200, body)
        elif self.path in ("/", "/health"): self._send(200, json.dumps({"ok": True, "pool": pool()}))
        else: self._send(404, json.dumps({"error": "not found"}))
    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(n) or b"{}")
        try:
            if self.path == "/spawn":
                tid = spawn(req["image"], req.get("vram_mb"), req.get("cu_count"),
                            req.get("cu"), req.get("cmd"), req.get("volumes"), req.get("env"))
                self._send(200, json.dumps({"id": tid, **_tenants[tid]}))
            elif self.path == "/kill":
                self._send(200, json.dumps({"killed": kill(req["id"])}))
            else: self._send(404, json.dumps({"error": "not found"}))
        except ValueError as e:
            self._send(503, json.dumps({"error": str(e)}))      # allocation rejected
        except Exception as e:
            self._send(500, json.dumps({"error": str(e)}))
    def log_message(self, *a): pass

if __name__ == "__main__":
    if os.environ.get("REAP", "1") != "0":         # REAP=0 keeps exited containers (debug/inspect)
        threading.Thread(target=reaper, daemon=True).start()
    print(f"[orchestrator] :{PORT}  pool={TOTAL_CU} CU / {BUDGET_VRAM} MB  set_policy={SET_POLICY}")
    ThreadingHTTPServer(("0.0.0.0", PORT), H).serve_forever()
