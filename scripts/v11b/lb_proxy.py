"""Tiny least-busy load balancer + API-key gate in front of several llama-servers (stdlib only).

  python3 lb_proxy.py <listen_port> <key_file> <backend_port>[,<backend_port>...]

Every request must carry `Authorization: Bearer <key>` (except GET /health). Requests go to the backend with the fewest
in-flight requests. Responses are streamed through (works for both normal and `stream: true` SSE responses).
"""
from __future__ import annotations

import http.client
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT, KEY_FILE, BACKENDS = int(sys.argv[1]), sys.argv[2], [int(p) for p in sys.argv[3].split(",")]
KEY = open(KEY_FILE).read().strip()
BUSY = {p: 0 for p in BACKENDS}
LOCK = threading.Lock()
HOP = {"connection", "keep-alive", "transfer-encoding", "te", "trailer", "upgrade", "proxy-authorization", "host"}


def pick() -> int:
    with LOCK:
        p = min(BACKENDS, key=lambda b: BUSY[b])
        BUSY[p] += 1
        return p


def release(p: int) -> None:
    with LOCK:
        BUSY[p] -= 1


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # one line per request to stderr
        sys.stderr.write("%s %s\n" % (self.log_date_time_string(), fmt % args))

    def _deny(self, code: int, msg: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(msg)))
        self.end_headers()
        self.wfile.write(msg)

    def _proxy(self) -> None:
        if self.path.rstrip("/") == "/health" and self.command == "GET":
            return self._deny(200, b'{"status":"ok"}')
        if self.headers.get("Authorization", "") != f"Bearer {KEY}":
            return self._deny(401, b'{"error":"invalid or missing API key"}')
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else None
        p = pick()
        try:
            c = http.client.HTTPConnection("127.0.0.1", p, timeout=7200)
            hdrs = {k: v for k, v in self.headers.items() if k.lower() not in HOP and k.lower() != "authorization"}
            c.request(self.command, self.path, body=body, headers=hdrs)
            r = c.getresponse()
            self.send_response(r.status)
            for k, v in r.getheaders():
                if k.lower() not in HOP and k.lower() != "content-length":
                    self.send_header(k, v)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            while True:
                chunk = r.read1(65536) if hasattr(r, "read1") else r.read(65536)
                if not chunk:
                    break
                self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
            c.close()
        except Exception as e:  # backend failure -> 502, client can retry
            try:
                self._deny(502, ('{"error":"backend error: %s"}' % type(e).__name__).encode())
            except Exception:
                pass
        finally:
            release(p)

    do_GET = do_POST = _proxy


if __name__ == "__main__":
    ThreadingHTTPServer.daemon_threads = True
    # the stdlib default listen backlog is 5; a benchmark burst of hundreds of connections overflows it and the
    # kernel resets the extras, which the client sees as 502s through the tunnel
    ThreadingHTTPServer.request_queue_size = 4096
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
