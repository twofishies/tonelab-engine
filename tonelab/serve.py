"""Loopback visualiser server with background audio-analysis jobs."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from typing import Any, BinaryIO
from urllib.parse import parse_qs, unquote, urlparse
from uuid import uuid4
import json
import shutil
import tempfile

from .analyze import analyze_file
from .graph_builder import GraphConfig, build_graph


MAX_UPLOAD_BYTES = 512 * 1024 * 1024


def static_root() -> Path:
    return Path(__file__).with_name("web_static")


def safe_upload_name(raw_name: str, content_type: str) -> str:
    """Preserve a decoder-relevant extension without trusting path input."""
    basename = Path(raw_name.replace("\\", "/")).name
    display_name = "".join(
        character if ord(character) >= 32 and character not in '<>:"|?*' else "_"
        for character in basename
    ).strip(". ") or "track.audio"
    if Path(display_name).suffix.lower() in ("", ".audio"):
        extension = {
            "audio/mpeg": ".mp3",
            "audio/mp3": ".mp3",
            "audio/wav": ".wav",
            "audio/x-wav": ".wav",
            "audio/flac": ".flac",
            "audio/ogg": ".ogg",
            "audio/mp4": ".m4a",
            "audio/x-m4a": ".m4a",
        }.get(content_type.lower())
        if extension:
            display_name = f"{Path(display_name).stem}{extension}"
    return display_name


class AnalysisJobManager:
    """Own a bounded queue of local analysis/graph jobs and their results."""

    def __init__(self, workers: int = 1, retained_jobs: int = 2) -> None:
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="tonelab-web")
        self._retained_jobs = retained_jobs
        self._jobs: dict[str, dict[str, Any]] = {}
        self._lock = Lock()

    def submit(self, upload_path: Path, upload_directory: Path, display_name: str) -> str:
        job_id = uuid4().hex
        with self._lock:
            completed = [key for key, value in self._jobs.items() if value["status"] in ("complete", "error")]
            for stale_id in completed[: max(0, len(self._jobs) - self._retained_jobs + 1)]:
                self._jobs.pop(stale_id, None)
            self._jobs[job_id] = {
                "job_id": job_id,
                "status": "queued",
                "progress": 0.05,
                "message": "Preparing your track",
                "filename": display_name,
            }
        self._executor.submit(self._run, job_id, upload_path, upload_directory)
        return job_id

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job is not None else None

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    def rebuild_graph(self, job_id: str, meter_alignment_strength: float) -> str:
        """Queue a graph-only refresh while retaining the decoded analysis."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return "not_found"
            if job.get("status") != "complete" or not job.get("result", {}).get("analysis"):
                return "not_ready"
            analysis = job["result"]["analysis"]
            job.update(
                status="building_graph",
                progress=0.72,
                message="Rebalancing jumps by bar position",
            )
        self._executor.submit(self._rebuild_graph, job_id, analysis, meter_alignment_strength)
        return "accepted"

    def _update(self, job_id: str, **values: Any) -> None:
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id].update(values)

    def _run(self, job_id: str, upload_path: Path, upload_directory: Path) -> None:
        try:
            self._update(
                job_id,
                status="analyzing",
                progress=0.12,
                message="Finding rhythm and musical texture",
            )
            analysis = analyze_file(upload_path)
            self._update(
                job_id,
                status="building_graph",
                progress=0.72,
                message="Choosing smooth places to jump",
            )
            graph = build_graph(analysis, GraphConfig())
            self._update(
                job_id,
                status="complete",
                progress=1.0,
                message="Ready to remix",
                result={"analysis": analysis, "graph": graph},
            )
        except Exception as exc:  # surfaced to the local UI with no remote reporting
            self._update(
                job_id,
                status="error",
                progress=1.0,
                message="This track could not be prepared",
                error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            shutil.rmtree(upload_directory, ignore_errors=True)

    def _rebuild_graph(
        self,
        job_id: str,
        analysis: dict[str, Any],
        meter_alignment_strength: float,
    ) -> None:
        try:
            graph = build_graph(
                analysis,
                GraphConfig(meter_alignment_strength=meter_alignment_strength),
            )
            self._update(
                job_id,
                status="complete",
                progress=1.0,
                message="Ready to remix",
                result={"analysis": analysis, "graph": graph},
            )
        except Exception as exc:
            self._update(
                job_id,
                status="error",
                progress=1.0,
                message="This jump map could not be rebuilt",
                error=f"{type(exc).__name__}: {exc}",
            )


class VisualizerHandler(SimpleHTTPRequestHandler):
    """Static assets plus a same-origin raw-audio job API."""

    def __init__(
        self,
        *args: Any,
        directory: str,
        job_manager: AnalysisJobManager,
        **kwargs: Any,
    ) -> None:
        self.job_manager = job_manager
        super().__init__(*args, directory=directory, **kwargs)

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        super().end_headers()

    def do_GET(self) -> None:  # noqa: N802 - stdlib handler API
        path = urlparse(self.path).path
        if path == "/api/health":
            self._json_response(HTTPStatus.OK, {"service": "tonelab-analysis", "api_version": 1})
            return
        if path.startswith("/api/jobs/"):
            job_id = path.removeprefix("/api/jobs/")
            if not job_id or "/" in job_id:
                self._json_response(HTTPStatus.NOT_FOUND, {"error": "job not found"})
                return
            job = self.job_manager.get(job_id)
            if job is None:
                self._json_response(HTTPStatus.NOT_FOUND, {"error": "job not found"})
            else:
                self._json_response(HTTPStatus.OK, job)
            return
        super().do_GET()

    def do_POST(self) -> None:  # noqa: N802 - stdlib handler API
        parsed = urlparse(self.path)
        if parsed.path.startswith("/api/jobs/") and parsed.path.endswith("/graph"):
            self._handle_graph_rebuild(parsed)
            return
        if parsed.path != "/api/jobs":
            self._json_response(HTTPStatus.NOT_FOUND, {"error": "not found"})
            return
        if not self._origin_is_local():
            self._json_response(HTTPStatus.FORBIDDEN, {"error": "cross-origin uploads are not allowed"})
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            length = -1
        if length <= 0:
            self._json_response(HTTPStatus.LENGTH_REQUIRED, {"error": "audio body is required"})
            return
        if length > MAX_UPLOAD_BYTES:
            self._json_response(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "audio file exceeds 512 MiB"})
            return
        query_name = parse_qs(parsed.query).get("filename", [None])[0]
        raw_name = unquote(query_name or self.headers.get("X-Filename", "track.audio"))
        display_name = safe_upload_name(raw_name, self.headers.get_content_type())
        upload_directory = Path(tempfile.mkdtemp(prefix="tonelab-web-"))
        upload_path = upload_directory / display_name
        try:
            self._copy_exact(self.rfile, upload_path, length)
            job_id = self.job_manager.submit(upload_path, upload_directory, display_name)
        except Exception:
            shutil.rmtree(upload_directory, ignore_errors=True)
            raise
        self._json_response(HTTPStatus.ACCEPTED, {"job_id": job_id})

    def _handle_graph_rebuild(self, parsed: Any) -> None:
        if not self._origin_is_local():
            self._json_response(HTTPStatus.FORBIDDEN, {"error": "cross-origin requests are not allowed"})
            return
        job_id = parsed.path.removeprefix("/api/jobs/").removesuffix("/graph").strip("/")
        if not job_id or "/" in job_id:
            self._json_response(HTTPStatus.NOT_FOUND, {"error": "job not found"})
            return
        try:
            strength = float(parse_qs(parsed.query).get("meter_alignment_strength", ["1"])[0])
        except (TypeError, ValueError):
            self._json_response(HTTPStatus.BAD_REQUEST, {"error": "meter alignment strength must be a number"})
            return
        if not 0.0 <= strength <= 1.0:
            self._json_response(HTTPStatus.BAD_REQUEST, {"error": "meter alignment strength must be between 0 and 1"})
            return
        outcome = self.job_manager.rebuild_graph(job_id, strength)
        if outcome == "not_found":
            self._json_response(HTTPStatus.NOT_FOUND, {"error": "job not found"})
        elif outcome == "not_ready":
            self._json_response(HTTPStatus.CONFLICT, {"error": "job is not ready for graph rebuilding"})
        else:
            self._json_response(HTTPStatus.ACCEPTED, {"job_id": job_id})

    def _origin_is_local(self) -> bool:
        origin = self.headers.get("Origin")
        if not origin:
            return True
        port = self.server.server_port  # type: ignore[attr-defined]
        return origin in {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}

    @staticmethod
    def _copy_exact(source: BinaryIO, destination: Path, length: int) -> None:
        remaining = length
        with destination.open("wb") as handle:
            while remaining:
                chunk = source.read(min(1024 * 1024, remaining))
                if not chunk:
                    raise ConnectionError("audio upload ended before Content-Length")
                handle.write(chunk)
                remaining -= len(chunk)

    def _json_response(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def serve_visualizer(port: int = 8765) -> None:
    root = static_root()
    required = [root / "index.html", root / "styles.css", root / "app.js", root / "traversal.js"]
    missing = [path.name for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Browser assets are not built: {', '.join(missing)}. Run npm test in web/.")
    job_manager = AnalysisJobManager()
    handler = partial(VisualizerHandler, directory=str(root), job_manager=job_manager)
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    host, bound_port = server.server_address[:2]
    print(f"ToneLab Graph Room: http://{host}:{bound_port}/", flush=True)
    print("Choose an audio file in the browser; analysis stays on this computer. Press Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        job_manager.shutdown()
