#!/usr/bin/env python3
"""T4 driving server for Range.

The course sends the onboard JPEG and the car's speed. This process returns
steer, throttle, and brake. Positive steer is left. The plant integrates
them; this process must not return a pose.

A T4 has 16 GB and tensor cores for FP16 and INT8. It has no BF16.
First model that fits: METEOR (AutowareFoundation/meteor), about 54M
parameters, camera to trajectory, Apache-2.0. Convert the trajectory with
`trajectory_to_command` below. METEOR wants eight cameras; one onboard
frame is not that input, so do not pretend a single JPEG is a METEOR run.

Also fits, still real driving nets: AutoE2E (~80M) and comma.ai's openpilot
ONNX. Alpamayo 2 Edge is about 2B and wants BF16, so it is not a T4 model
as released.

Run on the machine with the T4:

    python3 scripts/t4_drive.py --port 8099

Point the GPU field in Range at http://<that-host>:8099/act
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def trajectory_to_command(xs: list[float], ys: list[float], speed: float) -> dict[str, float]:
    """Ego path in meters. +x is forward, +y is left."""
    if len(xs) < 2 or len(xs) != len(ys):
        return {"steer": 0.0, "throttle": 0.0, "brake": 0.2}
    i = min(range(len(xs)), key=lambda k: abs(xs[k] - 8.0))
    x = xs[i]
    y = ys[i]
    steer = max(-1.0, min(1.0, y / max(2.0, abs(x))))
    ahead = (x * x + y * y) ** 0.5
    desired = max(0.0, min(22.0, ahead / 1.6))
    gap = desired - speed
    if gap > 0.4:
        return {"steer": steer, "throttle": max(0.15, min(1.0, gap / 6.0)), "brake": 0.0}
    if gap < -0.4:
        return {"steer": steer, "throttle": 0.0, "brake": max(0.0, min(1.0, -gap / 8.0))}
    return {"steer": steer, "throttle": 0.2, "brake": 0.0}


class Handler(BaseHTTPRequestHandler):
    model = "none"

    def log_message(self, fmt: str, *args: object) -> None:
        return

    def _send(self, code: int, payload: dict) -> None:
        raw = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("access-control-allow-origin", "*")
        self.send_header("content-length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self.send_header("access-control-allow-origin", "*")
        self.send_header("access-control-allow-methods", "GET, POST, OPTIONS")
        self.send_header("access-control-allow-headers", "content-type")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        if self.path.split("?", 1)[0] != "/health":
            self._send(404, {"error": "not found"})
            return
        self._send(
            200,
            {
                "gpu": "t4",
                "model": self.model,
                "fits": ["meteor", "autoe2e", "openpilot"],
                "skip": "alpamayo-2-edge needs bf16",
            },
        )

    def do_POST(self) -> None:  # noqa: N802
        if self.path.split("?", 1)[0] != "/act":
            self._send(404, {"error": "not found"})
            return
        n = int(self.headers.get("content-length", "0"))
        raw = self.rfile.read(n)
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            self._send(400, {"error": "bad json"})
            return
        if not isinstance(body, dict) or not body.get("image"):
            self._send(400, {"error": "missing onboard image"})
            return
        self._send(
            503,
            {
                "error": "no driving weights on this T4 yet. Load METEOR, then map its trajectory through trajectory_to_command.",
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8099)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"range t4 driver on http://{args.host}:{args.port}/act")
    server.serve_forever()


if __name__ == "__main__":
    main()
