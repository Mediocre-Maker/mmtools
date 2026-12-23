#!/usr/bin/env python3
"""Minimal zero-dependency local HTTP smoke/benchmark server for voice-wasm."""

import argparse
import json
import mimetypes
import os
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

SAFE_WAV_RE = re.compile(r"^[A-Za-z0-9._-]+\.wav$")

mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("application/json", ".json")


class SmokeState:
    def __init__(self, script_dir, pkg_dir, js_dir, model_dir, refs_dir, out_dir):
        self.script_dir = os.path.abspath(script_dir)
        self.pkg_dir = os.path.abspath(pkg_dir)
        self.js_dir = os.path.abspath(js_dir)
        self.model_dir = os.path.abspath(model_dir)
        self.refs_dir = os.path.abspath(refs_dir)
        self.out_dir = os.path.abspath(out_dir)
        os.makedirs(self.out_dir, exist_ok=True)
        self.lock = threading.Lock()
        self.network_shard_fetches = 0
        self.shard_fetches = {}
        self.reports = []
        self.saved_wavs = []

    def reset_stats(self):
        with self.lock:
            self.network_shard_fetches = 0
            self.shard_fetches = {}

    def record_shard_fetch(self, rel_path):
        with self.lock:
            self.network_shard_fetches += 1
            self.shard_fetches[rel_path] = self.shard_fetches.get(rel_path, 0) + 1

    def stats(self):
        with self.lock:
            return {
                "networkShardFetches": self.network_shard_fetches,
                "shardFetches": dict(self.shard_fetches),
                "reportCount": len(self.reports),
                "savedWavs": list(self.saved_wavs),
            }


def safe_join(base_dir, rel_path):
    clean = rel_path.lstrip("/")
    full = os.path.abspath(os.path.join(base_dir, clean))
    if not full.startswith(base_dir + os.sep) and full != base_dir:
        return None
    return full


def make_handler(state):
    class Handler(BaseHTTPRequestHandler):
        def send_json(self, obj, code=200):
            data = json.dumps(obj, indent=2).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def serve_file(self, path, no_store=True):
            if not path or not os.path.isfile(path):
                self.send_json({"error": "not found"}, 404)
                return
            ctype, _ = mimetypes.guess_type(path)
            if path.endswith(".wasm"):
                ctype = "application/wasm"
            elif path.endswith(".js"):
                ctype = "application/javascript"
            elif path.endswith(".json"):
                ctype = "application/json"
            elif path.endswith(".bin"):
                ctype = "application/octet-stream"
            elif path.endswith(".wav"):
                ctype = "audio/wav"
            size = os.path.getsize(path)
            self.send_response(200)
            self.send_header("Content-Type", ctype or "application/octet-stream")
            if no_store:
                self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(size))
            self.end_headers()
            with open(path, "rb") as f:
                while True:
                    chunk = f.read(1024 * 1024)
                    if not chunk:
                        break
                    self.wfile.write(chunk)

        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path
            if path in ("/", "/index.html"):
                self.serve_file(os.path.join(state.script_dir, "index.html"))
            elif path == "/worker.js":
                self.serve_file(os.path.join(state.script_dir, "worker.js"))
            elif path.startswith("/pkg/"):
                self.serve_file(safe_join(state.pkg_dir, path[len("/pkg/"):]))
            elif path.startswith("/js/"):
                self.serve_file(safe_join(state.js_dir, path[len("/js/"):]))
            elif path.startswith("/refs/"):
                self.serve_file(safe_join(state.refs_dir, path[len("/refs/"):]))
            elif path.startswith("/model/"):
                rel = path[len("/model/"):]
                target = safe_join(state.model_dir, rel)
                if not target or not os.path.isfile(target):
                    self.send_json({"error": "model asset not found"}, 404)
                    return
                if rel.endswith(".bin") and "/shards/" in rel:
                    state.record_shard_fetch(rel)
                self.serve_file(target, no_store=True)
            elif path == "/api/stats":
                self.send_json(state.stats())
            elif path == "/api/reports":
                with state.lock:
                    self.send_json({"reports": list(state.reports)})
            else:
                self.send_json({"error": "not found"}, 404)

        def do_POST(self):
            parsed = urlparse(self.path)
            path = parsed.path
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b""
            if path == "/api/reset-stats":
                state.reset_stats()
                self.send_json({"ok": True})
            elif path == "/api/report":
                report = json.loads(body.decode("utf-8"))
                with state.lock:
                    report["serverStatsAtReport"] = {
                        "networkShardFetches": state.network_shard_fetches,
                        "shardFetches": dict(state.shard_fetches),
                    }
                    state.reports.append(report)
                run_id = report.get("runId", "run")
                print(
                    f"[report] runId={run_id} backend={report.get('backend')} "
                    f"storage={report.get('storageBackend')} cacheHit={report.get('cacheHit')} "
                    f"serverShardFetches={report['serverStatsAtReport']['networkShardFetches']} "
                    f"rtf={report.get('rtf')} error={report.get('error')}",
                    flush=True,
                )
                self.send_json({"ok": True, "serverStats": report["serverStatsAtReport"]})
            elif path == "/api/wav":
                qs = parse_qs(parsed.query)
                name = os.path.basename((qs.get("name") or [""])[0])
                if not SAFE_WAV_RE.match(name):
                    self.send_json({"error": "invalid wav filename"}, 400)
                    return
                out_path = os.path.join(state.out_dir, name)
                with open(out_path, "wb") as f:
                    f.write(body)
                with state.lock:
                    if name not in state.saved_wavs:
                        state.saved_wavs.append(name)
                print(f"[wav] saved {name} ({len(body)} bytes)", flush=True)
                self.send_json({"ok": True, "name": name, "bytes": len(body)})
            else:
                self.send_json({"error": "not found"}, 404)

        def log_message(self, fmt, *args):
            pass

    return Handler


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_pkg = os.path.abspath(os.path.join(script_dir, "../../crates/voice-wasm/pkg"))
    default_js = os.path.abspath(os.path.join(script_dir, "../../crates/voice-wasm/js"))

    parser = argparse.ArgumentParser(description="Local HTTP smoke server for voice-wasm")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--pkg-dir", default=default_pkg)
    parser.add_argument("--js-dir", default=default_js)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--refs-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    state = SmokeState(
        script_dir=script_dir,
        pkg_dir=args.pkg_dir,
        js_dir=args.js_dir,
        model_dir=args.model_dir,
        refs_dir=args.refs_dir,
        out_dir=args.out_dir,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    actual_port = server.server_address[1]
    print(f"READY http://{args.host}:{actual_port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
