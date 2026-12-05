"""rd_klien.py - klien perangkat nyata S6 (SPEC 9.28): satu perangkat = satu klien.

Server HTTP kecil di tiap perangkat (ponsel, RPi 4, laptop). POST JSON:
  /hello     buat model lokal (seed run); kirim hash kode, hash data, platform
  /train     SoftmaxLinear.train_local yang sama dengan simulasi; kirim juga jam
             perangkat saat mulai/selesai latih (untuk menyelaraskan log energi)
  /heartbeat ack
  /mark      kirim jam perangkat untuk penanda fase (idle/run)
  /echo      pantulkan muatan
Hanya butuh numpy, model.py, dataset.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np

import dataset
from model import SoftmaxLinear

ROOT = Path(__file__).resolve().parent
CORE_FILES = ("model.py", "dataset.py", "rd_klien.py")


def file_sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16]


def core_hashes(root=ROOT) -> dict:
    return {f: file_sha(Path(root) / f) for f in CORE_FILES}


def data_sha(X, y) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(X, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(y, dtype=np.int64).tobytes())
    return h.hexdigest()[:16]


def _np(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o).__name__)


def params_to_json(p) -> dict:
    return {k: np.asarray(v, dtype=np.float64).tolist() for k, v in p.items()}


def params_from_json(d) -> dict:
    return {k: np.asarray(v, dtype=np.float64) for k, v in d.items()}


def post(url, path, obj, timeout=120.0):
    """POST JSON; kembalikan (balasan, rtt_ms, byte_naik, byte_turun). Gagal = pengecualian."""
    body = json.dumps(obj, default=_np).encode("utf-8")
    req = urllib.request.Request(url.rstrip("/") + path, data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{url}{path}: HTTP {e.code} {e.read()[:300]!r}") from None
    rtt = (time.perf_counter() - t0) * 1000.0
    return json.loads(raw.decode("utf-8")), rtt, len(body), len(raw)


class Device:
    def __init__(self, data_dir, label):
        X, y, *_ = dataset.load_uci_har(Path(data_dir))
        self.X = X
        self.y = np.asarray(y, dtype=np.int64)
        self.label = str(label)
        self.model = None
        self.info = {"label": self.label, "core": core_hashes(),
                     "data": data_sha(self.X, self.y), "platform": platform.platform(),
                     "python": sys.version.split()[0], "numpy": np.__version__}

    def handle(self, path, req):
        if path == "/hello":
            self.model = SoftmaxLinear(seed=int(req["seed"]))
            return dict(self.info)
        if path == "/train":
            if self.model is None:
                raise RuntimeError("belum /hello")
            rows = np.asarray(req["rows"], dtype=np.int64)
            self.model.set_parameters(params_from_json(req["params"]))
            w0 = time.time()
            t0 = time.perf_counter()
            info = self.model.train_local(
                self.X[rows], self.y[rows], epochs=int(req["epochs"]),
                batch_size=int(req["batch_size"]),
                learning_rate=float(req["learning_rate"]), seed=int(req["seed"]))
            dt = time.perf_counter() - t0
            w1 = time.time()
            return {"params": params_to_json(self.model.get_parameters()),
                    "info": info, "train_time_s": dt, "wall_start": w0, "wall_end": w1}
        if path == "/heartbeat":
            return {"ack": [int(c["id"]) for c in req["clients"]]}
        if path == "/mark":
            return {"wall": time.time(), "label": self.label, "tag": req.get("tag")}
        if path == "/echo":
            return {"payload": req.get("payload")}
        raise ValueError(f"endpoint tidak dikenal: {path}")


def make_handler(dev):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            t0 = time.perf_counter()
            n = int(self.headers.get("Content-Length", 0))
            try:
                req = json.loads(self.rfile.read(n).decode("utf-8"))
                out, code = dev.handle(self.path, req), 200
            except Exception as e:  # dilaporkan ke server; run berhenti di sana
                out, code = {"error": repr(e)}, 500
            out["handler_ms"] = (time.perf_counter() - t0) * 1000.0
            body = json.dumps(out, default=_np).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
    return Handler


def make_server(data_dir, label, host="0.0.0.0", port=8770):
    dev = Device(data_dir, label)
    return HTTPServer((host, port), make_handler(dev)), dev


def main():
    ap = argparse.ArgumentParser(description="klien perangkat nyata S6")
    ap.add_argument("--data", required=True, help="folder UCI HAR Dataset")
    ap.add_argument("--label", required=True, help="mis. ponsel_s24fe, rpi4, laptop")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8770)
    a = ap.parse_args()
    srv, dev = make_server(a.data, a.label, a.host, a.port)
    print(f"SIAP: {dev.label} port {a.port} core={dev.info['core']} "
          f"data={dev.info['data']}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()