"""Handy: local HTTP backend (stdlib http.server) for the GUI page.

Keeps the list of opened FreeSurfer subjects, makes slices on demand, saves annotations into each subject's output
folder, and runs the pial-band computation in a background thread.
"""
import json, logging, os, subprocess, sys, threading, traceback, uuid
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from urllib.parse import unquote

import hk_core as hk

APP_NAME = "Handy"
SUPPORT = Path(os.environ.get("HK_SUPPORT", Path.home() / "Library" / "Application Support" / "Handy"))
LOG = SUPPORT / "Handy.log" if "HK_SUPPORT" in os.environ else Path.home() / "Library" / "Logs" / "Handy.log"


def resource(name):
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, name)


log = logging.getLogger("hk")


class State:
    def __init__(self):
        self.lock = threading.RLock()
        self.subjects = {}          # name -> dict(path, out, check)
        self.saved = {}             # name -> last saved annotation JSON string
        self.ann = {}               # name -> annotation dict
        self.jobs = {}
        self.lat = {}               # name -> lateral views state (surfaces, renders, last knob projection)
        SUPPORT.mkdir(parents=True, exist_ok=True)
        self.state_file = SUPPORT / "state.json"
        try:
            st = json.load(open(self.state_file))
        except Exception:
            st = {}
        self.last = st.get("last")
        for p in st.get("subjects", []):
            if Path(p, "mri", "T1.mgz").is_file():
                try:
                    self._add(Path(p))
                except Exception:                       # e.g. a damaged annotations.json: keep the other subjects usable
                    log.exception("could not reopen %s", p)

    # ---- subject list
    def _persist(self):
        try:
            json.dump({"subjects": [s["path"] for s in self.subjects.values()], "last": self.last},
                      open(self.state_file, "w"), indent=1)
        except OSError:
            log.exception("state save failed")

    def _add(self, p):
        p = Path(p).resolve()
        for n, s in self.subjects.items():
            if s["path"] == str(p):
                return n
        name = p.name; k = 2
        while name in self.subjects:
            name = f"{p.name}-{k}"; k += 1
        out = hk.output_dir(p)
        try:                                            # before listing it: a damaged file must not look like "no marks"
            a = hk.load_annotations(out, name)
        except ValueError as e:
            raise ValueError(f"Cannot read {out / 'annotations.json'} ({e}).\nThe previous save is annotations.json.bak") from e
        if a is None:                                   # folder renamed / opened under a suffixed name
            f = out / "annotations.json"
            if f.exists():
                subs = json.load(open(f)).get("subjects", {})
                if len(subs) == 1:
                    a = next(iter(subs.values()))
        self.subjects[name] = dict(path=str(p), out=str(out), check=hk.check_subject(p))
        self.ann[name] = a or {"done": False, "note": "", "slices": {}}
        self.saved[name] = json.dumps(self.ann[name], sort_keys=True)
        return name

    def open(self, path):
        found = hk.find_subjects(path)
        if not found:
            raise ValueError(f"No FreeSurfer subject found in {path}\n(expected mri/T1.mgz in the folder or in its sub-folders)")
        with self.lock:
            names = [self._add(p) for p in found]
            self._persist()
        return names

    def remove(self, name):
        with self.lock:
            self.subjects.pop(name, None); self.ann.pop(name, None); self.saved.pop(name, None)
            self._persist()

    def listing(self):
        out = []
        for n, s in self.subjects.items():
            a = self.ann.get(n) or {}
            out.append(dict(name=n, path=s["path"], out=s["out"], **s["check"],
                            done=bool(a.get("done")),
                            n=sum(len(v) for v in a.get("slices", {}).values()),
                            has_band=(Path(s["out"]) / "pial_knob" / f"{n}_pial_knob.png").exists()))
        return out

    # ---- slices
    def slice_dir(self, name):
        return Path(self.subjects[name]["out"]) / "slices" / name

    def meta(self, name, zs=None):
        s = self.subjects[name]
        if not s["check"]["can_slice"]:
            raise ValueError("Missing " + ", ".join(f for f in s["check"]["missing"] if f.startswith("mri/")))
        d = self.slice_dir(name); mf = d / "meta.json"
        if zs is None and mf.exists():
            m = json.load(open(mf))
            if m.get("files") and all((d / f).exists() for f in m["files"].values()):
                return self._gyri(name, m)
            zs = m.get("z")
        marked = [float(z) for z, L in (self.ann.get(name) or {}).get("slices", {}).items() if L]
        zs = sorted({float(z) for z in (zs or hk.DEFAULT_Z)} | set(marked))
        log.info("slices %s z=%s", name, zs)
        m = hk.make_slices(name, s["path"], d, zs)
        if s["check"]["can_contour"]:
            hk.make_contours(s["path"], d)
        return self._gyri(name, m)

    def _gyri(self, name, m):
        """Precentral / postcentral overlay per slice (own aparc); made once, redone when the slices change."""
        s = self.subjects[name]; d = self.slice_dir(name)
        if s["check"]["can_band"]:
            try:
                if not hk.gyri_ok(d, m):
                    log.info("gyri %s", name); hk.make_gyri(s["path"], d)
                m = dict(m, gyri=json.load(open(d / "gyri.json"))["files"])
            except Exception:
                log.exception("gyri failed")
        return m

    # ---- lateral views + live knob projection
    def lateral(self, name):
        """Status of the lateral views; starts preparing them (surfaces, envelope cache, renders) on first call."""
        s = self.subjects[name]
        if not s["check"]["can_band"]:
            return dict(state="na", msg="Missing " + ", ".join(s["check"]["missing"]))
        with self.lock:
            L = self.lat.get(name)
            if L is None:
                L = self.lat[name] = dict(state="running", msg="surfaces", views=None, surf=None, png={}, knob=(None, None))
                threading.Thread(target=self._prep_lateral, args=(name,), daemon=True).start()
        out = dict(state=L["state"], msg=L["msg"])
        if L["state"] == "done":
            out["views"] = {H: dict(w=int(v["img"].shape[1]), h=int(v["img"].shape[0]), win=v["win"].tolist(), R=v["R"].tolist(),
                                 crop=[float(x) for x in v["crop"]])
                            for H, v in L["views"].items()}
        return out

    def _prep_lateral(self, name):
        L = self.lat[name]; s = self.subjects[name]; cache = Path(s["out"]) / "cache"
        try:
            surf = hk.surfaces_from_fs(s["path"], cache, progress=lambda m: L.update(msg=m))
            L["msg"] = "rendering"
            views = {H: hk.lateral_view(surf[H], H, cache / f"lateral_{H}.npz") for H in "LR"}
            L.update(surf=surf, views=views, state="done", msg="")
            with self.lock:                          # keep surfaces of the 3 most recent subjects in memory
                done = [n for n, v in self.lat.items() if v["state"] == "done" and n != name]
                for n in done[:-2]:
                    self.lat.pop(n, None)
        except Exception as e:
            log.exception("lateral failed")
            L.update(state="error", msg=f"{type(e).__name__}: {e}")

    def lateral_png(self, name, H, knob=False):
        from io import BytesIO
        from PIL import Image
        L = self.lat.get(name)
        if not L or L["state"] != "done" or H not in L["views"]:
            return None
        v = L["views"][H]
        if not knob:
            if H not in L["png"]:
                b = BytesIO(); Image.fromarray(v["img"], "RGBA").save(b, "PNG"); L["png"][H] = b.getvalue()
            return L["png"][H]
        key = json.dumps((self.ann.get(name) or {}).get("slices", {}), sort_keys=True)
        with self.lock:
            k, fp = L["knob"]
            if k != key:
                meta = json.load(open(self.slice_dir(name) / "meta.json"))
                fp = hk.footprints(self.ann.get(name), meta, L["surf"]); L["knob"] = (key, fp)
        b = BytesIO(); Image.fromarray(hk.knob_overlay(v, fp[H], H), "RGBA").save(b, "PNG")
        return b.getvalue()

    # ---- annotations
    def save_all(self, doc):
        changed = []
        for name, a in (doc.get("subjects") or {}).items():
            if name not in self.subjects:
                continue
            j = json.dumps(a, sort_keys=True)
            if j == self.saved.get(name):
                continue
            mf = self.slice_dir(name) / "meta.json"
            meta = json.load(open(mf)) if mf.exists() else None
            hk.save_annotations(self.subjects[name]["out"], name, a, meta)
            self.ann[name] = a; self.saved[name] = j; changed.append(name)
        return changed

    # ---- band job
    def start_band(self, name):
        s = self.subjects[name]
        if not s["check"]["can_band"]:
            raise ValueError("Cannot compute the band; missing " + ", ".join(s["check"]["missing"]))
        jid = uuid.uuid4().hex[:8]
        job = self.jobs[jid] = dict(state="running", msg="starting", result=None, error=None, subject=name)

        def run():
            try:
                self.meta(name)
                r = hk.run_band(name, s["path"], s["out"], self.ann.get(name), progress=lambda m: job.update(msg=m))
                job.update(state="done", msg="done", result=r)
            except Exception as e:
                log.exception("band failed")
                job.update(state="error", error=f"{type(e).__name__}: {e}", trace=traceback.format_exc())
        threading.Thread(target=run, daemon=True).start()
        return jid

    # ---- export job (one or many subjects)
    def start_export(self, names, dest, **what):
        with self.lock:
            if any(j.get("kind") == "export" and j["state"] == "running" for j in self.jobs.values()):
                raise ValueError("An export is already running")
            # marks as they are now: later edits do not leak into a running export
            items = [dict(name=n, path=self.subjects[n]["path"], out=self.subjects[n]["out"], ann=json.loads(json.dumps(self.ann[n])),
                          can_band=self.subjects[n]["check"]["can_band"], missing=self.subjects[n]["check"]["missing"],
                          meta=lambda n=n: self.meta(n)) for n in names if n in self.subjects]
            if not items:
                raise ValueError("Choose at least one subject")
            jid = uuid.uuid4().hex[:8]
            job = self.jobs[jid] = dict(kind="export", state="running", msg="", i=0, total=len(items), cancel=False, result=None, error=None)

        def run():
            try:
                r = hk.export_subjects(items, dest, **what, cancelled=lambda: job["cancel"],
                                       progress=lambda i, sub, msg: job.update(i=i, msg=f"{sub}: {msg}"))
                for s in r["subjects"]:
                    if s["status"].startswith("failed"): log.error("export %s %s", s["subject"], s["status"])
                job.update(state="done", msg="", result=r)
            except Exception as e:
                log.exception("export failed")
                job.update(state="error", error=f"{type(e).__name__}: {e}")
        threading.Thread(target=run, daemon=True).start()
        return jid


ST = None


def _clean(o):
    """JSON-safe (NaN -> None, numpy scalars -> python)."""
    import math
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if hasattr(o, "item"):
        o = o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


class Handler(SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def local_request(self):
        """Only this app's own page may call the server: a foreign Host means DNS rebinding, a foreign Origin another site."""
        port = self.server.server_address[1]
        hosts = (f"127.0.0.1:{port}", f"localhost:{port}")
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in hosts and (origin is None or origin in [f"http://{h}" for h in hosts])

    def send_json(self, obj, code=200):
        b = json.dumps(_clean(obj)).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store"); self.send_header("Content-Length", str(len(b)))
        self.end_headers(); self.wfile.write(b)

    def send_file(self, path, ctype):
        if not os.path.isfile(path):
            return self.send_error(404)
        b = open(path, "rb").read()
        self.send_response(200); self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store"); self.send_header("Content-Length", str(len(b)))
        self.end_headers(); self.wfile.write(b)

    def body(self):
        n = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(n) or b"{}")

    def do_HEAD(self):
        self.send_error(405)

    def do_GET(self):
        if not self.local_request():
            return self.send_error(403)
        p = unquote(self.path.split("?")[0])
        try:
            if p in ("/", "/index.html"):
                return self.send_file(resource("index.html"), "text/html; charset=utf-8")
            if p == "/api/subjects":
                return self.send_json(dict(subjects=ST.listing(), last=ST.last, app=getattr(ST, "app_mode", False)))
            if p.startswith("/api/meta/"):
                name = p[len("/api/meta/"):]
                if name not in ST.subjects:
                    return self.send_json({"error": "unknown subject"}, 404)
                ST.last = name; ST._persist()
                return self.send_json(ST.meta(name))
            if p == "/api/annotations":
                return self.send_json({"version": 1, "subjects": ST.ann})
            if p.startswith("/api/job/"):
                j = ST.jobs.get(p[len("/api/job/"):])
                return self.send_json(j or {"state": "error", "error": "unknown job"})
            if p.startswith("/slices/"):
                name, _, f = p[len("/slices/"):].partition("/")
                if name not in ST.subjects or "/" in f or not (f.endswith(".png") or f == "contours.json"):
                    return self.send_error(403)
                return self.send_file(str(ST.slice_dir(name) / f), "image/png" if f.endswith(".png") else "application/json")
            if p.startswith("/api/inspect/"):
                name = p[len("/api/inspect/"):]
                if name not in ST.subjects:
                    return self.send_json({"error": "unknown subject"}, 404)
                return self.send_json(dict(files=hk.inspect_subject(ST.subjects[name]["path"]), path=ST.subjects[name]["path"]))
            if p.startswith("/api/lateral/"):
                name = p[len("/api/lateral/"):]
                if name not in ST.subjects:
                    return self.send_json({"error": "unknown subject"}, 404)
                return self.send_json(ST.lateral(name))
            if p.startswith("/lateral/"):                       # /lateral/<sub>/L.png or /lateral/<sub>/L_knob.png
                name, _, f = p[len("/lateral/"):].partition("/")
                if name not in ST.subjects or f not in ("L.png", "R.png", "L_knob.png", "R_knob.png"):
                    return self.send_error(403)
                b = ST.lateral_png(name, f[0], knob="knob" in f)
                if b is None:
                    return self.send_error(409)
                self.send_response(200); self.send_header("Content-Type", "image/png")
                self.send_header("Cache-Control", "no-store"); self.send_header("Content-Length", str(len(b)))
                self.end_headers(); self.wfile.write(b); return
            if p.startswith("/band/"):
                name = p[len("/band/"):]
                if name not in ST.subjects:
                    return self.send_error(404)
                q = Path(ST.subjects[name]["out"]) / "pial_knob"
                return self.send_file(str(q / f"{name}_pial_knob.png"), "image/png")
            if p.startswith("/api/bandinfo/"):
                name = p[len("/api/bandinfo/"):]
                q = Path(ST.subjects[name]["out"]) / "pial_knob" / "knob_pial.csv"
                import csv
                rows = list(csv.DictReader(open(q))) if q.exists() else []
                return self.send_json(dict(rows=rows))
        except Exception as e:
            log.exception("GET %s", p)
            return self.send_json({"error": f"{type(e).__name__}: {e}"}, 500)
        return self.send_error(404)

    def do_POST(self):
        if not self.local_request():
            return self.send_error(403)
        p = unquote(self.path.split("?")[0])
        try:
            b = self.body()
            if p == "/api/open":
                return self.send_json(dict(added=ST.open(b["path"]), subjects=ST.listing()))
            if p == "/api/pick":                    # native folder dialog (app window, else AppleScript)
                path = pick_folder()
                if not path:
                    return self.send_json(dict(cancelled=True))
                return self.send_json(dict(added=ST.open(path), subjects=ST.listing()))
            if p == "/api/remove":
                ST.remove(b["name"]); return self.send_json(dict(subjects=ST.listing()))
            if p == "/api/zlevels":
                zs = [float(z) for z in b["z"]]
                if not zs or len(zs) > 60:
                    raise ValueError("give 1 to 60 z levels")
                return self.send_json(ST.meta(b["name"], zs))
            if p == "/api/annotations":
                assert isinstance(b.get("subjects"), dict)
                return self.send_json(dict(ok=True, changed=ST.save_all(b)))
            if p == "/api/band":
                return self.send_json(dict(job=ST.start_band(b["name"])))
            if p == "/api/export":
                dest = b.get("dest") or pick_folder("Choose where to put the export")
                if not dest:
                    return self.send_json(dict(cancelled=True))
                return self.send_json(dict(job=ST.start_export(b["names"], dest, **{k: bool(b.get(k, True)) for k in ("figures", "labels", "masks")})))
            if p == "/api/cancel":
                ST.jobs[b["job"]]["cancel"] = True; return self.send_json(dict(ok=True))
            if p == "/api/reveal":
                subprocess.Popen(["open", ST.jobs[b["job"]]["result"]["folder"] if "job" in b else ST.subjects[b["name"]]["out"]])
                return self.send_json(dict(ok=True))
        except Exception as e:
            log.exception("POST %s", p)
            return self.send_json({"ok": False, "error": f"{e}"}, 400)
        return self.send_error(404)


_PICKER = None   # set by app.py to a function returning a folder path (pywebview dialog)


def pick_folder(prompt="Choose a FreeSurfer subject folder or a SUBJECTS_DIR"):
    if _PICKER:
        return _PICKER()
    r = subprocess.run(["osascript", "-e", f'POSIX path of (choose folder with prompt "{prompt}")'],
                       capture_output=True, text=True)
    return r.stdout.strip() or None


def setup_logging():
    LOG.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=str(LOG), level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def start(port=0, app_mode=False):
    global ST
    setup_logging()
    ST = State(); ST.app_mode = app_mode
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    log.info("server on %s", srv.server_address)
    return srv, srv.server_address[1]


if __name__ == "__main__":      # browser mode for development:  python hk_server.py [port]
    srv, port = start(int(sys.argv[1]) if len(sys.argv) > 1 else 8766)
    print(f"{APP_NAME}: http://127.0.0.1:{port}", flush=True)
    threading.Event().wait()
