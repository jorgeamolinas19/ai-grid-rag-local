from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from config import RAGSettings
from rag_core import LocalRAG, chunks_as_dicts, parse_markdown_sections
from rag_factory import create_rag


ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"
HOST = "127.0.0.1"
PORT = 8000

rag, settings = create_rag()


class Handler(BaseHTTPRequestHandler):
    def end_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        super().end_headers()

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/chunks":
            self.write_json({"chunks": chunks_as_dicts(rag.chunks)})
            return
        if parsed.path == "/api/status":
            status = settings.public_status()
            status["retrieval"] = getattr(getattr(rag, "index", None), "mode", status["retrieval"])
            self.write_json(status)
            return
        self.serve_static(parsed.path)

    def do_POST(self) -> None:
        global rag
        parsed = urlparse(self.path)
        payload = self.read_json()
        if parsed.path == "/api/chat":
            query = str(payload.get("query", "")).strip()
            top_k = int(payload.get("top_k", 3) or 3)
            if not query:
                self.write_json({"error": "query is required"}, status=400)
                return
            self.write_json(rag.answer(query, top_k=top_k))
            return

        if parsed.path == "/api/ingest":
            document_text = str(payload.get("document_text", "")).strip()
            if not document_text:
                self.write_json({"error": "document_text is required"}, status=400)
                return
            chunks = parse_markdown_sections(document_text)
            if not chunks:
                self.write_json(
                    {"error": "document_text must include Markdown sections using ## headings"},
                    status=400,
                )
                return
            if RAGSettings().backend != "local":
                self.write_json(
                    {"error": "Ingest through the API is only enabled for local mode."},
                    status=400,
                )
                return
            rag = LocalRAG(chunks)
            self.write_json({"chunks_created": len(chunks), "index_id": "local-tfidf"})
            return

        self.write_json({"error": "not found"}, status=404)

    def read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if not length:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def write_json(self, body: dict, status: int = 200) -> None:
        encoded = json.dumps(body, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def serve_static(self, path: str) -> None:
        target = FRONTEND / "index.html" if path in {"", "/"} else FRONTEND / path.lstrip("/")
        try:
            target = target.resolve()
            if FRONTEND.resolve() not in target.parents and target != FRONTEND.resolve():
                self.send_error(403)
                return
            data = target.read_bytes()
        except FileNotFoundError:
            self.send_error(404)
            return

        content_type = "text/html; charset=utf-8"
        if target.suffix == ".css":
            content_type = "text/css; charset=utf-8"
        elif target.suffix == ".js":
            content_type = "text/javascript; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    print(f"JD-RAG local server running at http://localhost:{PORT}")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
