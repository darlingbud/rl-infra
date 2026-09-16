"""Serve a read-only local reward design workbench."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import webbrowser

from omegaconf import OmegaConf

from sim2real.config.runtime import compose_experiment


def payload(experiment):
    c = experiment.config
    return {
        "experiment": c.name,
        "control_dt": float(c.sim.dt * c.sim.decimation),
        "reward": OmegaConf.to_container(c.reward, resolve=True),
        "termination": OmegaConf.to_container(c.task, resolve=True),
        "motion": OmegaConf.to_container(c.motion, resolve=True),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-open", action="store_true")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_intermixed_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be in [1, 65535]")
    experiment = compose_experiment(args.project_root, args.overrides)
    data = json.dumps(payload(experiment), ensure_ascii=False).encode()
    page_path = Path(__file__).resolve().parents[3] / "tools/reward_visualizer/reward_visualizer.html"

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path in ("/", "/index.html"):
                body, kind = page_path.read_bytes(), "text/html; charset=utf-8"
            elif self.path == "/api/config":
                body, kind = data, "application/json; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *values):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{args.port}"
    print(f"Reward visualizer: {url}")
    print("Read-only: browser controls never modify project configuration. Ctrl-C to stop.")
    if not args.no_open:
        threading.Timer(.25, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
