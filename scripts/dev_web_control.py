"""Host-only broker. No network listener and no caller-supplied Docker targets."""
import json
import logging
import os
import socketserver
import subprocess
import threading
from http.server import BaseHTTPRequestHandler

SOCKET = "/opt/track2-app/settings/ppe-pipeline-track2-test/dev-web-control.sock"
TARGET = "track2-app-dev"
LOCK = threading.Lock()


def docker(*args):
    return subprocess.run(["/usr/bin/docker", *args], check=True,
                          capture_output=True, text=True, timeout=45).stdout.strip()


def status():
    state = docker("inspect", "--format", "{{.State.Status}}", TARGET)
    return {"state": state, "running": state == "running"}


def perform(action):
    if action not in ("start", "stop"):
        raise ValueError("Unsupported action")
    with LOCK:
        if status()["running"] == (action == "start"):
            return status()
        logging.warning("Dev webpage control: %s %s", action, TARGET)
        if action == "stop":
            docker("stop", "--time", "30", TARGET)
        else:
            docker("start", TARGET)
        return status()


class Handler(BaseHTTPRequestHandler):
    def respond(self, code, payload):
        data = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path != "/status":
            return self.respond(404, {"detail": "Not found"})
        try:
            self.respond(200, status())
        except (subprocess.SubprocessError, OSError):
            self.respond(503, {"detail": "Could not read dev webpage status"})

    def do_POST(self):
        if self.path not in ("/start", "/stop"):
            return self.respond(404, {"detail": "Not found"})
        try:
            self.respond(200, perform(self.path[1:]))
        except (subprocess.SubprocessError, OSError):
            self.respond(503, {"detail": "Dev webpage action failed; refresh status"})

    def log_message(self, *_):
        pass


class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


if __name__ == "__main__":
    os.umask(0o077)
    if os.path.exists(SOCKET):
        os.unlink(SOCKET)
    with Server(SOCKET, Handler) as server:
        os.chmod(SOCKET, 0o600)
        server.serve_forever()
