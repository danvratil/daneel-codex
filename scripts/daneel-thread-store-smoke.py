#!/usr/bin/env python3
"""Exercise the actual Codex RPC client across process restarts with a strict HTTP test store."""

import argparse
import contextlib
import http.server
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading


class Store(http.server.BaseHTTPRequestHandler):
    def respond(self, status, value=None):
        data = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_):
        pass

    def do_GET(self):
        if self.headers.get("Authorization") != "Bearer smoke-test":
            self.respond(401)
            return
        if self.path == "/v1/threads":
            self.respond(200, list(self.server.rows.values()))
            return
        row = self.server.rows.get(self.path)
        self.respond(200, row) if row is not None else self.respond(404)

    def do_PUT(self):
        if self.headers.get("Authorization") != "Bearer smoke-test":
            self.respond(401)
            return
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.server.fail_write:
            self.server.fail_write = False
            self.respond(503)
            return
        previous = self.server.rows.get(self.path)
        revision = previous["revision"] if previous is not None else None
        if revision != request["revision"]:
            self.respond(409)
            return
        row = {
            "id": self.path.rsplit("/", 1)[-1],
            "revision": (revision or 0) + 1,
            "data": request["data"],
        }
        self.server.rows[self.path] = row
        self.respond(200, row)


@contextlib.contextmanager
def app_server(binary, root, port, token_file):
    root.mkdir()
    proc = subprocess.Popen(
        [
            binary, "app-server", "--listen", "stdio://", "-c",
            "experimental_thread_store={type=\"daneel\","
            f"endpoint=\"http://127.0.0.1:{port}\",token_file={json.dumps(str(token_file))}" + "}",
        ],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=root,
        env={**os.environ, "CODEX_HOME": str(root), "CODEX_SQLITE_HOME": str(root)},
    )
    sequence = 0

    def call(method, params=None, *, notification=False):
        nonlocal sequence
        sequence += 1
        request = {"method": method}
        if params is not None:
            request["params"] = params
        if not notification:
            request["id"] = sequence
        proc.stdin.write(json.dumps(request) + "\n")
        proc.stdin.flush()
        if notification:
            return None
        for line in proc.stdout:
            response = json.loads(line)
            if response.get("id") == sequence:
                if "error" in response:
                    raise RuntimeError(f"{method}: {response['error']}")
                return response["result"]
        raise RuntimeError(f"app-server exited during {method}")

    try:
        call("initialize", {
            "clientInfo": {"name": "daneel-store-smoke", "version": "0.1.0"},
            "capabilities": {"experimentalApi": True},
        })
        call("initialized", notification=True)
        yield call
    finally:
        proc.stdin.close()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        proc.stdout.close()


def inject(call, thread_id, text):
    call("thread/inject_items", {
        "threadId": thread_id,
        "items": [{
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": text}],
        }],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("codex", type=Path)
    binary = parser.parse_args().codex.resolve()
    with tempfile.TemporaryDirectory() as temp, http.server.HTTPServer(("127.0.0.1", 0), Store) as store:
        store.rows = {}
        store.fail_write = False
        worker = threading.Thread(target=store.serve_forever, daemon=True)
        worker.start()
        root = Path(temp)
        token = root / "token"
        token.write_text("smoke-test\n")
        try:
            with app_server(binary, root / "first", store.server_port, token) as first:
                thread = first("thread/start", {"cwd": str(root)})["thread"]
                thread_id = thread["id"]
                inject(first, thread_id, "before restart")
            with app_server(binary, root / "second", store.server_port, token) as second:
                thread = second("thread/resume", {"threadId": thread_id, "excludeTurns": True})["thread"]
                assert thread["id"] == thread_id
                inject(second, thread_id, "after restart")
                second("thread/read", {"threadId": thread_id, "includeTurns": False})
                store.fail_write = True
                try:
                    inject(second, thread_id, "failed write")
                except RuntimeError as error:
                    if "OutcomeUnknown" not in str(error) and "503" not in str(error):
                        raise
                try:
                    second("thread/read", {"threadId": thread_id, "includeTurns": False})
                except RuntimeError as error:
                    assert "503" in str(error)
                else:
                    raise AssertionError("a failed rollout write was reported as durable")

            row = store.rows[f"/v1/threads/{thread_id}"]
            history = json.dumps(row["data"]["items"])
            assert history.count("before restart") == 1
            assert history.count("after restart") == 1
            assert "failed write" not in history
            assert not list(root.glob("*/sessions/**/*.jsonl"))
        finally:
            store.shutdown()
            worker.join()
    print("Remote thread resumed across Codex processes with no guest rollout file.")


if __name__ == "__main__":
    main()
