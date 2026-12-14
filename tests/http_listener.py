"""A listener for the service tests: `python3 http_listener.py PORT` answers 200 to GET on 127.0.0.1:PORT.

Not `python3 -m http.server`: before it listens that asks the resolver for the machine's name
(`HTTPServer.server_bind` calls `socket.getfqdn`), which takes longer than the tests wait on hosted macOS runners.
"""
import http.server
import socketserver
import sys


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = b"ok\n"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


if __name__ == "__main__":
    Server(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
