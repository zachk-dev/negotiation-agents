"""Local web server for the demo. Only reachable from this computer.

    python -m demo.server          # no API access needed
    python -m demo.server --llm    # adds the LLM-only agent, and the hybrid talks with the LLM
"""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import count
from pathlib import Path

from demo.game import HumanGame, make_scenario, watch
from negotiation.agents.bluffer import BluffingAgent
from negotiation.llm import ClaudeLLM
from negotiation.registry import OFFLINE_AGENTS, AgentFactory, agents_with_llm
from negotiation.scenario import DIFFICULTIES, ROLES

PAGE = Path(__file__).with_name("index.html")


class Demo:
    """The actions the page can ask for."""

    def __init__(self, agents: dict[str, AgentFactory]):
        self.agents = agents
        self.games: dict[int, HumanGame] = {}
        self._ids = count(1)

    def options(self, _request: dict) -> dict:
        return {"agents": list(self.agents), "difficulties": list(DIFFICULTIES)}

    def new(self, request: dict) -> dict:
        if request["role"] not in ROLES:
            raise ValueError("role must be buyer or seller")
        seed = int(request["seed"])
        scenario = make_scenario(seed, request["difficulty"])
        game = HumanGame(self.agents[request["agent"]](), scenario, request["role"], seed)
        game_id = next(self._ids)
        self.games[game_id] = game
        return {"id": game_id} | game.start_info()

    def move(self, request: dict) -> dict:
        game = self.games[request["id"]]
        return game.play(request["accept"], request.get("offer"), request.get("message", ""))

    def watch(self, request: dict) -> dict:
        seed = int(request["seed"])
        scenario = make_scenario(seed, request["difficulty"])
        return watch(self.agents[request["buyer"]], self.agents[request["seller"]], scenario, seed)


def make_handler(demo: Demo) -> type[BaseHTTPRequestHandler]:
    actions = {f"/api/{name}": getattr(demo, name) for name in ("options", "new", "move", "watch")}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            action = actions.get(self.path)
            if action is None:
                self._send(404, b"not found", "text/plain")
                return
            length = int(self.headers.get("Content-Length", 0))
            try:
                status, answer = 200, action(json.loads(self.rfile.read(length) or b"{}"))
            except (KeyError, ValueError, TypeError) as error:
                status, answer = 400, {"error": f"Invalid request: {error}"}
            except Exception as error:  # e.g. the language model is unreachable
                status, answer = 500, {"error": f"{type(error).__name__}: {error}"}
            self._send(status, json.dumps(answer).encode(), "application/json")

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass  # keep the terminal quiet

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Negotiation demo")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--llm", action="store_true", help="use the language model")
    parser.add_argument("--model", help="Claude model to use")
    args = parser.parse_args()

    agents = agents_with_llm(ClaudeLLM(args.model)) if args.llm else OFFLINE_AGENTS
    demo = Demo({**agents, "bluffer": BluffingAgent})
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(demo))
    print(f"Open http://localhost:{args.port} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
