"""Preview without caching: python3 serve.py [ADDRESS]  ->  http://127.0.0.1:8931/ (or ADDRESS, e.g. this machine's Headscale one)"""
import functools
import http.server
import sys
from pathlib import Path


class H(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, *a):
        pass


http.server.ThreadingHTTPServer((sys.argv[1] if len(sys.argv) > 1 else "127.0.0.1", 8931), functools.partial(H, directory=Path(__file__).parent)).serve_forever()
