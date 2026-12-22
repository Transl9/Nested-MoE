"""Serve one explicit manifest on localhost for an offline Hub client test."""

import json
import re
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from urllib.parse import unquote, urlparse

REVISION = "a" * 40


@contextmanager
def serve(repo, directory, files, requests, path_prefix="", *, ranges=None):
    siblings = [
        {
            "rfilename": name,
            "size": data["size"],
            "blobId": "2" * 40,
            **(
                {"lfs": {"sha256": data["sha256"], "size": data["size"], "pointerSize": 131}}
                if name.endswith(".safetensors")
                else {}
            ),
        }
        for name, data in files.items()
    ]
    listing = json.dumps(
        {
            "id": repo,
            "author": repo.split("/")[0],
            "sha": REVISION,
            "private": False,
            "siblings": siblings,
        }
    ).encode()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def request_file(self, head):
            route = unquote(urlparse(self.path).path)
            if not route.startswith(path_prefix + "/"):
                self.send_error(404)
                return
            route = route.removeprefix(path_prefix)
            if self.headers.get("Authorization"):
                self.send_error(400, "Do not send credentials to the test server")
                return
            if route in {
                f"/api/models/{repo}/revision/main",
                f"/api/models/{repo}/revision/{REVISION}",
            }:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(listing)))
                self.end_headers()
                if not head:
                    self.wfile.write(listing)
                return
            prefix = f"/{repo}/resolve/{REVISION}/"
            name = route.removeprefix(prefix)
            if not route.startswith(prefix) or name not in files:
                self.send_error(404)
                return
            meta = files[name]
            requests.append((self.command, name))
            size = meta["size"]
            start, stop = 0, size
            if "Range" in self.headers:
                match = re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers["Range"])
                if not match:
                    self.send_error(416)
                    return
                start, end = map(int, match.groups())
                if not 0 <= start <= end < size:
                    self.send_error(416)
                    return
                stop = end + 1
                if ranges is not None:
                    ranges.append((name, start, stop))
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            else:
                self.send_response(200)
            self.send_header("ETag", '"' + meta["sha256"] + '"')
            self.send_header("X-Repo-Commit", REVISION)
            self.send_header("Content-Length", str(stop - start))
            self.end_headers()
            if not head:
                with (directory / name).open("rb") as src:
                    self.connection.sendfile(src, offset=start, count=stop - start)

        def do_GET(self):
            self.request_file(False)

        def do_HEAD(self):
            self.request_file(True)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}{path_prefix}"
        finally:
            server.shutdown()
            thread.join()
