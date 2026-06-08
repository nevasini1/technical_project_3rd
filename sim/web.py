"""A tiny stdlib-only web UI for the simulation.

No web framework (Flask/Streamlit/etc.) — just http.server, to stay within the
allowed dependency set. Serves a single HTML page and two JSON endpoints:

    GET  /            -> the UI
    GET  /api/tasks   -> list available tasks
    POST /api/run     -> run a task live and return its trajectory + reward

Run:  python -m sim.web   (then open http://localhost:8000)
"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .database import diff
from .demos import run_demo
from .llm import make_clients
from .loop import Trajectory, run_task
from .reward import compute_reward
from .tasks import ALL_TASKS, Task

_STATIC = Path(__file__).resolve().parent / "static"


def build_run_payload(task: Task, traj: Trajectory, reward) -> dict[str, Any]:
    """Serialize a finished run into the JSON the UI renders.

    Each agent message carries the tool calls made during its turn, so the UI can
    render them as an inset under that turn rather than as a separate speaker.
    The customer never sees tools or DB — mirroring the architecture."""
    events: list[dict[str, Any]] = []
    turn = 0
    for speaker, text in traj.transcript:
        if speaker == "customer":
            turn += 1
            events.append({"type": "message", "speaker": "customer", "text": text})
        else:  # agent message — attach this turn's tool calls beneath it
            tool_calls = [
                {
                    "name": tc["name"],
                    "args": tc["args"],
                    "result": tc["result"],
                    "success": bool(isinstance(tc["result"], dict) and tc["result"].get("success")),
                }
                for tc in traj.tool_log
                if tc["turn"] == turn
            ]
            events.append({"type": "message", "speaker": "agent", "text": text, "tool_calls": tool_calls})

    return {
        "task_id": task.task_id,
        "title": task.title,
        "user_goal": task.user_goal,
        "events": events,
        "llm": _llm_summary(traj.llm_calls),
        "termination": {
            "reason": traj.termination.reason,
            "turn": traj.termination.turn,
            "satisfied": traj.termination.satisfied,
            "detail": traj.termination.detail,
        },
        "db_changes": diff(traj.initial_db, traj.final_db),
        "reward": reward.model_dump(),
    }


def _llm_summary(calls: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "calls": len(calls),
        "cached": sum(1 for c in calls if c["cached"]),
        "prompt_tokens": sum(c["prompt_tokens"] for c in calls),
        "completion_tokens": sum(c["completion_tokens"] for c in calls),
        "total_tokens": sum(c["total_tokens"] for c in calls),
        "wall_ms": round(sum(c["latency_ms"] for c in calls)),
        "per_call": calls,
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args: Any) -> None:  # quieter console
        pass

    def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path, content_type: str) -> None:
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            self._send_file(_STATIC / "index.html", "text/html; charset=utf-8")
        elif self.path == "/api/tasks":
            self._send_json({
                "tasks": [
                    {
                        "task_id": t.task_id,
                        "title": t.title,
                        "user_goal": t.user_goal,
                        "complication": t.complication,
                    }
                    for t in ALL_TASKS.values()
                ]
            })
        else:
            self._send_json({"error": "not found"}, status=404)

    def do_POST(self) -> None:
        if self.path != "/api/run":
            self._send_json({"error": "not found"}, status=404)
            return
        length = int(self.headers.get("Content-Length", 0))
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._send_json({"error": "invalid JSON body"}, status=400)
            return

        task_id = body.get("task_id")
        task = ALL_TASKS.get(task_id)
        if task is None:
            self._send_json({"error": f"unknown task_id {task_id!r}"}, status=400)
            return

        mode = body.get("mode", "live")  # "live" | "good" | "bad"
        try:
            if mode in ("good", "bad"):
                traj = run_demo(task, mode)  # scripted, offline, instant
            else:
                user_client, assistant_client = make_clients()
                max_turns = int(body.get("max_turns", 12))
                traj = run_task(task, user_client, assistant_client, max_turns=max_turns, verbose=False)
            reward = compute_reward(traj, task)
            payload = build_run_payload(task, traj, reward)
            payload["mode"] = mode
            self._send_json(payload)
        except Exception as exc:  # surface any runtime/API error to the UI
            self._send_json({"error": f"{type(exc).__name__}: {exc}"}, status=500)


def main(host: str = "127.0.0.1", port: int = 8000) -> None:
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Simulation UI running at http://{host}:{port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        server.shutdown()


if __name__ == "__main__":
    main()
