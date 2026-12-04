"""Server lokal untuk website (folder web/).

Kamera di browser hanya boleh dipakai dari https:// atau http://localhost,
jadi website tidak bisa dibuka langsung dengan klik dua kali index.html.

    python serve_web.py            # lalu buka http://localhost:8000
    python serve_web.py --port 9000
"""
import argparse
import functools
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

WEB_DIR = Path(__file__).resolve().parent / "web"


class Handler(SimpleHTTPRequestHandler):
    # Tetapkan tipe file secara eksplisit; tipe dari registry Windows kadang salah
    # dan browser menolak memuat modul .mjs / .wasm dengan tipe yang keliru.
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".html": "text/html; charset=utf-8",
        ".js": "text/javascript; charset=utf-8",
        ".mjs": "text/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".json": "application/json",
        ".wasm": "application/wasm",
        ".task": "application/octet-stream",
    }

    def log_message(self, fmt, *args):
        pass  # jangan penuhi terminal dengan log tiap file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    handler = functools.partial(Handler, directory=str(WEB_DIR))
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    url = f"http://localhost:{args.port}"
    print(f"Website berjalan di {url}  (tekan Ctrl+C untuk berhenti)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
