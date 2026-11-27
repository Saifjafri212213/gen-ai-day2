"""Zero-dependency HTTP server for the Socratic Tutor web interface."""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlparse
import webbrowser

from tutor import (
    AVAILABLE_MODELS,
    DEFAULT_LEVEL,
    DEFAULT_MODE,
    DEFAULT_MODEL,
    DEFAULT_SUBJECT,
    TutorService,
)

STATIC_DIR = (Path(__file__).resolve().parent / "static").resolve()
MAX_BODY_BYTES = 64 * 1024


class TutorHTTPServer(ThreadingHTTPServer):
    """Threaded HTTP server carrying a shared TutorService instance."""

    daemon_threads = True

    def __init__(
        self,
        server_address: Tuple[str, int],
        tutor_service: Optional[TutorService] = None,
    ) -> None:
        self.tutor_service = tutor_service or TutorService()
        super().__init__(server_address, TutorRequestHandler)


class TutorRequestHandler(BaseHTTPRequestHandler):
    """Serves the tutor static UI and JSON / SSE API routes."""

    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
        """Keep request logs concise and readable in the terminal."""
        print(f"[tutor] {self.address_string()} - {format % args}")

    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> Optional[Dict[str, Any]]:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length header."})
            return None

        if length <= 0 or length > MAX_BODY_BYTES:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": f"Request body must be between 1 and {MAX_BODY_BYTES} bytes."},
            )
            return None

        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Malformed JSON payload."})
            return None

        if not isinstance(data, dict):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "JSON body must be an object."})
            return None
        return data

    def _serve_static(self, url_path: str) -> None:
        rel_path = "index.html" if url_path in ("", "/") else url_path.lstrip("/")
        candidate = (STATIC_DIR / rel_path).resolve()

        if not candidate.is_relative_to(STATIC_DIR) or not candidate.is_file():
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found."})
            return

        content_type, _ = mimetypes.guess_type(str(candidate))
        content_type = content_type or "application/octet-stream"
        if content_type.startswith(("text/", "application/javascript")):
            content_type = f"{content_type}; charset=utf-8"

        data = candidate.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/api/health":
            service: TutorService = self.server.tutor_service  # type: ignore[attr-defined]
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "has_env_api_key": service.has_env_api_key(),
                    "default_model": DEFAULT_MODEL,
                    "models": list(AVAILABLE_MODELS),
                    "default_subject": DEFAULT_SUBJECT,
                    "default_level": DEFAULT_LEVEL,
                    "default_mode": DEFAULT_MODE,
                },
            )
            return

        if path == "/favicon.ico":
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        self._serve_static(path)

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        service: TutorService = self.server.tutor_service  # type: ignore[attr-defined]

        if path == "/api/reset":
            payload = self._read_json_body()
            if payload is None:
                return
            session_id = str(payload.get("session_id") or "default")
            service.reset_session(session_id)
            self._send_json(HTTPStatus.OK, {"status": "reset", "session_id": session_id})
            return

        if path == "/api/chat":
            payload = self._read_json_body()
            if payload is None:
                return

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            raw_api_key = payload.get("api_key")
            events = service.stream_reply(
                session_id=str(payload.get("session_id") or "default"),
                message=str(payload.get("message") or ""),
                subject=str(payload.get("subject") or DEFAULT_SUBJECT),
                level=str(payload.get("level") or DEFAULT_LEVEL),
                mode=str(payload.get("mode") or DEFAULT_MODE),
                model=str(payload.get("model") or DEFAULT_MODEL),
                api_key=raw_api_key if isinstance(raw_api_key, str) else None,
            )

            try:
                for event in events:
                    frame = f"data: {json.dumps(event)}\n\n".encode("utf-8")
                    self.wfile.write(frame)
                    self.wfile.flush()
            except BrokenPipeError:
                pass
            self.close_connection = True
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown API endpoint."})


def main() -> None:
    """Start the local Socratic Tutor web server."""
    parser = argparse.ArgumentParser(description="Run the Socratic Tutor web server.")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on (default: 8000)")
    parser.add_argument("--open", action="store_true", help="Open the tutor UI in your browser on startup")
    args = parser.parse_args()

    server = TutorHTTPServer((args.host, args.port))
    url = f"http://{args.host}:{args.port}"
    print(f"Socratic Tutor running at {url}")
    print("Press Ctrl+C to stop.")

    if args.open:
        webbrowser.open(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down tutor server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
