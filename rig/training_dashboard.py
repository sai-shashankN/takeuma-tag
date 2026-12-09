"""Serve the Takeuma Tag progress dashboard on this computer."""

import argparse
import json
import re
import socket
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit


RIG = Path(__file__).resolve().parent
WALKING = RIG / "walking"
JOINT = WALKING / "joint-training"
BANK = WALKING / "landing-bank-balanced"
STANDING = WALKING / "standing-reset"
ARCHIVE = re.compile(r"joint-g(\d{6,})-step-([89])\.json")
STANDING_ARCHIVE = re.compile(r"standing-g(\d{6,})\.json")
STANCE_LOG = re.compile(r"Generation (\d+): [\d.]+/[\d.]+ s, feet ([\d.]+)% of body weight, RMS tilt ([\d.]+)°")
GENERATION = re.compile(r"Generation (\d+): (\d+)/2 strict, score [-.\d]+, "
                        r"swing (\d+) advanced (-?\d+) mm, both pegs loaded ([\d.]+) s")
FILES = {
    "/": (RIG / "training_dashboard.html", "text/html; charset=utf-8"),
    "/baseline.gif": (JOINT / "joint-baseline.gif", "image/gif"),
    "/eight-steps.gif": (WALKING / "recovery" / "eight-continuous-steps.gif", "image/gif"),
    "/stages.png": (WALKING / "milestones" / "stage-contact-sheet.png", "image/png"),
    "/still.png": (WALKING / "milestones" / "10-eight-steps.png", "image/png"),
    "/joint-notes.md": (RIG / "WALK_JOINT.md", "text/plain; charset=utf-8"),
    "/approach.md": (RIG / "WALK_APPROACH.md", "text/plain; charset=utf-8"),
    "/progress-notes.md": (RIG / "WALK_PROGRESS.md", "text/plain; charset=utf-8"),
    "/standing-notes.md": (RIG / "STANDING_RESET.md", "text/plain; charset=utf-8"),
    "/standing-preview.png": (STANDING / "standing-reset-preview.png", "image/png"),
    "/standing-replay.gif": (STANDING / "standing-reset-replay.gif", "image/gif"),
}


def log_tail(path):
    with path.open("rb") as stream:
        offset = max(0, stream.seek(0, 2) - 128 * 1024)
        stream.seek(offset)
        if offset:
            stream.readline()
        return stream.read().decode("utf-8", errors="replace").splitlines()


def current_run():
    if (STANDING / "state.json").is_file():
        return STANDING
    return BANK if (BANK / "state.json").is_file() else JOINT


def progress(run):
    state_path = run / "state.json"
    if not state_path.is_file():
        return {"status": "waiting", "generation": 0, "verified": 8, "metrics": [], "history": [], "archives": []}
    with state_path.open(encoding="utf-8") as stream:
        state = json.load(stream)
    updated = state_path.stat().st_mtime
    log = run / "training.log"
    lines = log_tail(log) if log.is_file() else []
    if run == STANDING:
        history = {}
        for line in lines:
            match = STANCE_LOG.fullmatch(line)
            if match and int(match[1]) <= state["generation"]:
                history[int(match[1])] = [int(match[1]), float(match[2]), float(match[3])]
        points = [history[key] for key in sorted(history)][-350:]
        archives = sorted((int(match[1]) for path in run.glob("standing-g*.json")
                           if (match := STANDING_ARCHIVE.fullmatch(path.name)) and int(match[1]) <= state["generation"]),
                          reverse=True)
        verified = state["verified_seconds"]
        return {"status": "verified" if verified >= 10 else "active" if time.time() - updated <= 120 else "quiet",
                "run": run.name, "updated": updated, "generation": state["generation"], "verified": verified,
                "stage": state["stage"], "metrics": [state.get("metrics", {})], "history": points, "archives": archives}
    history = {}
    last_generation = state["generation"]
    for line in lines:
        result = GENERATION.fullmatch(line)
        if result:
            gen, _, swing, travel, load = result.groups()
            if swing == "9" and int(gen) <= last_generation:
                history[int(gen)] = [int(gen), int(travel), float(load)]
    points = [history[key] for key in sorted(history)]
    stride = max(1, (len(points) + 349) // 350)
    if stride > 1:
        points = points[::stride] + ([] if (len(points) - 1) % stride == 0 else [points[-1]])
    archives = []
    for path in run.glob("joint-g*-step-9.json"):
        match = ARCHIVE.fullmatch(path.name)
        if match and (run / path.name.replace("-step-9", "-step-8")).is_file():
            generation = int(match[1])
            if generation <= last_generation:
                archives.append(generation)
    if state.get("verified"):
        status = "verified"
    elif lines and lines[-1].startswith("Training stopped"):
        status = "paused"
    else:
        status = "active" if time.time() - updated <= 120 else "quiet"
    metrics = state.get("metrics", [])
    return {"status": status, "updated": updated, "generation": last_generation, "snapshot": state.get("snapshot"),
            "verified": 9 if state.get("verified") else 8, "verified_checkpoint": state.get("verified"),
            "run": run.name, "landings": len(state.get("lanes", [])),
            "metrics": metrics, "history": points, "archives": sorted(archives, reverse=True)}


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, mime, body):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        route = urlsplit(self.path).path
        try:
            run = current_run()
            if route == "/api/progress":
                self.reply(200, "application/json", json.dumps(progress(run), allow_nan=False).encode("utf-8"))
                return
            if route in FILES:
                path, mime = FILES[route]
            elif route == "/training.log":
                path, mime = run / "training.log", "text/plain; charset=utf-8"
            elif len(parts := route.split("/")) == 4 and parts[1] == "checkpoints":
                if parts[2] == STANDING.name and STANDING_ARCHIVE.fullmatch(parts[3]):
                    path = STANDING / parts[3]
                elif parts[2] in (JOINT.name, BANK.name) and ARCHIVE.fullmatch(parts[3]):
                    path = WALKING / parts[2] / parts[3]
                else:
                    self.send_error(404)
                    return
                mime = "application/json"
            else:
                self.send_error(404)
                return
            self.reply(200, mime, path.read_bytes())
        except FileNotFoundError:
            self.send_error(404)
        except (OSError, ValueError):
            self.send_error(503, "Training data temporarily unavailable")

    def log_message(self, _format, *_args):
        pass


class DashboardServer(ThreadingHTTPServer):
    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.allow_reuse_address = False
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=45867)
    args = parser.parse_args()
    with DashboardServer(("127.0.0.1", args.port), Handler) as server:
        print(f"Takeuma Tag progress at http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
