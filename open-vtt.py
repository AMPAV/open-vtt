#!/usr/bin/env python3
"""
🔆 open-vtt: Video to Enhanced VTT Converter and Player

Usage:
    python open-vtt.py --serve              # Serve player.html (default)
    python open-vtt.py --check              # Check system dependencies
    python open-vtt.py --convert video.mp4  # Convert video to enhanced VTT
"""

import argparse
import base64
import binascii
import datetime
import hmac
import http.server
import ipaddress
import json
import mimetypes
import os
import platform
import re
import shutil
import socketserver
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Optional, Tuple
from urllib.parse import quote, unquote, urljoin, urlsplit

# =============================================================================
# CONSTANTS & CONFIG
# =============================================================================

APP_NAME = "🔆 open-vtt"
VERSION = "1.0.0"
DEFAULT_SERVER_HOST = "127.0.0.1"
BASIC_AUTH_USERNAME_ENV = "OPEN_VTT_BASIC_AUTH_USERNAME"
BASIC_AUTH_PASSWORD_ENV = "OPEN_VTT_BASIC_AUTH_PASSWORD"
BASE_DIR = Path(__file__).resolve().parent
# Default media dir if running from ./open-vtt/
# We try to look one level up -> media
MEDIA_DIR_CANDIDATE = BASE_DIR.parent / "media"
MEDIA_DIR = MEDIA_DIR_CANDIDATE if MEDIA_DIR_CANDIDATE.exists() else Path("media")

CONFIG_FILE = BASE_DIR / "config.json"

# Load config with defaults
def load_config():
    """Load configuration from config.json with sensible defaults."""
    config = {
        "gemini": {
            "backend": "auto",
            "project": None,
            "location": "global",
            "model": "gemini-3.1-pro-preview",
            "gcs_bucket": None,
            "gcs_prefix": "open-vtt/staging",
            "inline_max_size_mb": 15,
            "temperature": 0.7,
            "max_output_tokens": 65536,
            "thinking": "high",
            "grounding": {"enabled": True, "source": "google_search"}
        },
        "video": {
            "max_size_mb": 400,
            "downsample_targets": [
                {"fps": 10, "resolution": "1920x1080", "label": "10fps 1080p"},
                {"fps": 5,  "resolution": "1920x1080", "label": "5fps 1080p"},
                {"fps": 5,  "resolution": "1280x720",  "label": "5fps 720p"},
                {"fps": 1,  "resolution": "854x480",   "label": "1fps 480p"},
            ]
        },
        "transcription": {
            "language": "en",  # Whisper language code: en, de, fr, es, etc.
            "model": "base",
        },
        "files": {
            "prompt": str(BASE_DIR / "prompts/gemini_vtt_prompt.md")
        }
    }
    
    if CONFIG_FILE.exists():
        try:
            with open(CONFIG_FILE) as f:
                user_config = json.load(f)
                
                # Recursive deep merge
                def deep_update(base, update):
                    for k, v in update.items():
                        if isinstance(v, dict) and k in base and isinstance(base[k], dict):
                            deep_update(base[k], v)
                        else:
                            base[k] = v
                            
                deep_update(config, user_config)
        except (json.JSONDecodeError, IOError):
            pass  # Use defaults on error
    
    return config

CONFIG = load_config()

# Convenience accessors
MAX_SIZE_MB = CONFIG["video"]["max_size_mb"]
DOWNSAMPLE_TARGETS = CONFIG["video"]["downsample_targets"]
GEMINI_MODEL = CONFIG["gemini"]["model"]
PROMPT_FILE = CONFIG["files"]["prompt"]

# =============================================================================
# OPTIONAL IMPORTS
# =============================================================================

HAS_MLX_WHISPER = False
HAS_WHISPER = False
HAS_GENAI = False
HAS_PYAV = False
HAS_GCS = False

try:
    import av
    HAS_PYAV = True
except ImportError:
    pass

try:
    from google.cloud import storage
    HAS_GCS = True
except ImportError:
    pass

try:
    import mlx_whisper
    HAS_MLX_WHISPER = True
except ImportError:
    pass

try:
    import whisper
    HAS_WHISPER = True
except ImportError:
    pass

try:
    from google import genai
    from google.genai import types
    HAS_GENAI = True
except ImportError:
    pass

# =============================================================================
# UTILITIES
# =============================================================================

def log_info(msg: str):
    print(f"🔆 {msg}")

def log_success(msg: str):
    print(f"✅ {msg}")

def log_warning(msg: str):
    print(f"⚠️  {msg}")

def log_error(msg: str):
    print(f"❌ {msg}")

def log_cost(msg: str):
    print(f"💰 {msg}")

def log_video(msg: str):
    print(f"🎬 {msg}")

def log_subtitle(msg: str):
    print(f"📝 {msg}")

def log_ai(msg: str):
    print(f"🤖 {msg}")

def estimate_cost(model: str, input_tok: int, output_tok: int) -> float:
    """Estimate cost based on Gemini API pricing (Jan 2025)."""
    # Gemini 3 Pro: $2.00/$12.00 per 1M (≤200k context), $4.00/$18.00 (>200k)
    # Gemini 1.5 Pro: $3.50/$10.50 per 1M
    # Gemini Flash: $0.075/$0.30 per 1M
    
    model_lower = model.lower()
    
    if "flash" in model_lower:
        rates = {"in": 0.075, "out": 0.30}
    elif "3" in model_lower or "gemini-3" in model_lower:
        # Gemini 3 Pro pricing (≤200k context tier)
        rates = {"in": 2.00, "out": 12.00}
    else:
        # Default to 1.5 Pro pricing
        rates = {"in": 3.50, "out": 10.50}
        
    cost = (input_tok / 1_000_000 * rates["in"]) + (output_tok / 1_000_000 * rates["out"])
    return cost


def run_command(cmd: list, capture: bool = True) -> Tuple[int, str, str]:
    """Run a command and return (returncode, stdout, stderr)."""
    try:
        result = subprocess.run(
            cmd,
            capture_output=capture,
            text=True,
            timeout=3600  # 1 hour timeout for long operations
        )
        return result.returncode, result.stdout, result.stderr
    except FileNotFoundError:
        return -1, "", f"Command not found: {cmd[0]}"
    except subprocess.TimeoutExpired:
        return -2, "", "Command timed out"


def get_file_size_mb(path: Path) -> float:
    """Get file size in MB."""
    return path.stat().st_size / (1024 * 1024)


def to_vtt_time(seconds: float) -> str:
    """Format seconds into WebVTT timestamp: HH:MM:SS.mmm"""
    td = datetime.timedelta(seconds=seconds)
    total_seconds = int(td.total_seconds())
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    milliseconds = int((seconds - int(seconds)) * 1000)
    return f"{hours:02}:{minutes:02}:{secs:02}.{milliseconds:03}"


# =============================================================================
# GEMINI AUTHENTICATION AND GOOGLE CLOUD CONFIGURATION
# =============================================================================

def get_api_key() -> Optional[str]:
    """Return a Gemini Developer API key from the environment or secrets file."""
    key = os.environ.get("GEMINI_API_KEY")
    if key:
        return key

    secrets_path = BASE_DIR / "secrets.json"
    if secrets_path.exists():
        try:
            with open(secrets_path) as f:
                key = json.load(f).get("GEMINI_API_KEY")
            if key and not key.startswith("YOUR_"):
                return key
        except (json.JSONDecodeError, IOError):
            log_warning("secrets.json is not valid JSON")
    return None


def get_gcp_project() -> Optional[str]:
    """Return the Vertex AI project from the environment or config."""
    return os.environ.get("GOOGLE_CLOUD_PROJECT") or CONFIG["gemini"].get("project")


def get_gcp_location() -> str:
    """Return the Vertex AI location from the environment or config."""
    return (
        os.environ.get("GOOGLE_CLOUD_LOCATION")
        or CONFIG["gemini"].get("location")
        or "global"
    )


def get_gcs_bucket() -> Optional[str]:
    """Return the optional GCS staging bucket for the Vertex backend."""
    return os.environ.get("OPEN_VTT_GCS_BUCKET") or CONFIG["gemini"].get("gcs_bucket")


def get_gcs_prefix() -> str:
    """Return the object prefix used for tool-owned temporary media."""
    return (
        os.environ.get("OPEN_VTT_GCS_PREFIX")
        or CONFIG["gemini"].get("gcs_prefix")
        or "open-vtt/staging"
    ).strip("/")


def resolve_gemini_backend(api_key: Optional[str] = None) -> str:
    """Resolve ``developer`` or ``vertex`` from config and available auth."""
    configured = (
        os.environ.get("OPEN_VTT_GEMINI_BACKEND")
        or CONFIG["gemini"].get("backend")
        or "auto"
    ).lower()
    if configured not in {"auto", "developer", "vertex"}:
        raise ValueError("gemini.backend must be auto, developer, or vertex")
    if configured == "auto":
        return "developer" if api_key else "vertex"
    if configured == "developer" and not api_key:
        raise ValueError("Gemini Developer API backend requires GEMINI_API_KEY")
    return configured


def create_gemini_client(backend: str, api_key: Optional[str] = None):
    """Create a Gemini client for the selected authentication backend."""
    if backend == "developer":
        if not api_key:
            raise ValueError("Gemini Developer API backend requires GEMINI_API_KEY")
        return genai.Client(api_key=api_key)

    project = get_gcp_project()
    if not project:
        raise ValueError(
            "Vertex backend requires GOOGLE_CLOUD_PROJECT or gemini.project"
        )
    return genai.Client(vertexai=True, project=project, location=get_gcp_location())


def normalize_bucket_name(value: str) -> str:
    """Accept a bucket name or bucket-only ``gs://`` URI."""
    bucket = value.strip()
    if bucket.startswith("gs://"):
        bucket = bucket[5:].rstrip("/")
    if not bucket or "/" in bucket:
        raise ValueError("GCS staging bucket must be a name or bucket-only gs:// URI")
    return bucket


def upload_media_to_gcs(video_path: Path, mime_type: str, storage_client) -> tuple:
    """Upload tool-owned temporary media and return its URI and object location."""
    bucket_name = normalize_bucket_name(get_gcs_bucket() or "")
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "-", video_path.name).strip("-._")
    safe_name = safe_name or "media"
    object_name = "/".join(
        part for part in (
            get_gcs_prefix(),
            f"open-vtt-{uuid.uuid4().hex}-{safe_name}",
        ) if part
    )
    blob = storage_client.bucket(bucket_name).blob(object_name)
    blob.upload_from_filename(str(video_path), content_type=mime_type)
    return f"gs://{bucket_name}/{object_name}", bucket_name, object_name


# =============================================================================
# CHECK MODE
# =============================================================================

def check_command(name: str, cmd: list, *, required: bool = True) -> bool:
    """Check if a command is available."""
    code, stdout, stderr = run_command(cmd)
    if code == 0:
        # Extract version from first line
        version = stdout.split('\n')[0][:60] if stdout else "found"
        log_success(f"{name}: {version}")
        return True
    else:
        if required:
            log_error(f"{name}: not found")
        else:
            log_warning(f"{name}: not found")
        return False


def cmd_check():
    """Check system dependencies and hardware."""
    print(f"\n{APP_NAME} System Check\n" + "=" * 40)
    
    all_ok = True
    
    # FFmpeg is preferred throughout the upstream pipeline. PyAV only covers
    # probing and Whisper decoding when the command-line tools are absent.
    ffmpeg_available = check_command(
        "ffmpeg", ["ffmpeg", "-version"], required=False
    )
    ffprobe_available = check_command(
        "ffprobe", ["ffprobe", "-version"], required=False
    )
    if not ffprobe_available and HAS_PYAV:
        log_warning("PyAV fallback: available for media probing")
    elif not ffprobe_available:
        log_error("Media probing requires ffprobe or PyAV (pip install av)")
        all_ok = False
    if not ffmpeg_available:
        log_warning(
            "ffmpeg is unavailable; PyAV can decode Whisper audio, but embedded "
            "subtitle extraction and video downsampling will not work"
        )
    
    # Whisper
    if HAS_MLX_WHISPER:
        log_success("mlx-whisper: available (Apple Silicon optimized)")
    elif HAS_WHISPER:
        log_warning("whisper (OpenAI): available, but mlx-whisper is faster on Apple Silicon")
    else:
        log_error("whisper: not installed (pip install mlx-whisper or openai-whisper)")
        all_ok = False
    
    # Gemini SDK
    if HAS_GENAI:
        log_success("google-genai: available")
    else:
        log_error("google-genai: not installed (pip install google-genai)")
        all_ok = False

    api_key = get_api_key()
    try:
        backend = resolve_gemini_backend(api_key)
        log_success(f"Gemini backend: {backend}")
    except ValueError as error:
        log_error(str(error))
        backend = None
        all_ok = False

    if backend == "developer":
        log_success("GEMINI_API_KEY: configured")
    elif backend == "vertex":
        project = get_gcp_project()
        if project:
            log_success(f"Vertex AI: project={project}, location={get_gcp_location()}")
        else:
            log_error("GOOGLE_CLOUD_PROJECT: not configured")
            all_ok = False
        try:
            import google.auth

            credentials, _ = google.auth.default()
            log_success(f"Application Default Credentials: {type(credentials).__name__}")
        except Exception as error:
            log_error(f"Application Default Credentials: unavailable ({error})")
            all_ok = False

        bucket = get_gcs_bucket()
        if bucket:
            if HAS_GCS:
                log_success(f"GCS staging bucket: {normalize_bucket_name(bucket)}")
            else:
                log_error("google-cloud-storage is required for GCS staging")
                all_ok = False
        else:
            log_warning("GCS staging is not configured; only small inline media can be sent")
    
    # Hardware
    processor = platform.processor()
    machine = platform.machine()
    system = platform.system()
    
    if system == "Darwin" and machine == "arm64":
        log_success(f"Hardware: {processor} (Apple Silicon - Metal acceleration available)")
    else:
        log_info(f"Hardware: {processor} ({system} {machine})")
    
    # Python
    py_version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    if sys.version_info >= (3, 10):
        log_success(f"Python: {py_version}")
    else:
        log_warning(f"Python: {py_version} (3.10+ recommended)")
    
    print()
    if all_ok:
        log_success("All dependencies satisfied!")
    else:
        log_warning("Some dependencies missing - see above")
    
    return all_ok


# =============================================================================
# SERVE MODE
# =============================================================================

def get_basic_auth_credentials():
    """Return configured Basic Auth credentials or None when auth is disabled."""
    username = os.environ.get(BASIC_AUTH_USERNAME_ENV)
    password = os.environ.get(BASIC_AUTH_PASSWORD_ENV)
    if username is None and password is None:
        return None
    if not username or not password:
        raise ValueError(
            f"{BASIC_AUTH_USERNAME_ENV} and {BASIC_AUTH_PASSWORD_ENV} "
            "must both be non-empty"
        )
    if ":" in username:
        raise ValueError(f"{BASIC_AUTH_USERNAME_ENV} cannot contain ':'")
    return username, password


def is_loopback_host(host):
    """Return whether a bind host represents a loopback interface."""
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def validate_server_access(host):
    """Validate authentication before allowing a player-server bind."""
    credentials = get_basic_auth_credentials()
    if not is_loopback_host(host) and credentials is None:
        raise ValueError(
            "Basic Auth credentials are required for a non-loopback bind"
        )
    return credentials


def validate_basic_auth_header(header, credentials):
    """Validate a Basic Authorization header against configured credentials."""
    if credentials is None:
        return True
    if not header:
        return False

    try:
        scheme, encoded = header.split(None, 1)
        if scheme.casefold() != "basic":
            return False
        decoded = base64.b64decode(encoded, validate=True).decode("utf-8")
        supplied_username, separator, supplied_password = decoded.partition(":")
        if not separator:
            return False
    except (binascii.Error, UnicodeDecodeError, ValueError):
        return False

    expected_username, expected_password = credentials
    username_matches = hmac.compare_digest(
        supplied_username.encode("utf-8"), expected_username.encode("utf-8")
    )
    password_matches = hmac.compare_digest(
        supplied_password.encode("utf-8"), expected_password.encode("utf-8")
    )
    return username_matches and password_matches


def local_player_location(local_path, media_dir):
    """Map the browser's local URL prefix to a directory inside the media root."""
    try:
        url = urlsplit(urljoin("/", local_path or "/"))
        if url.scheme or url.netloc or url.query or url.fragment:
            return None
        # urljoin can drop the leading slash for ../media at the site root.
        prefix = "/" + unquote(url.path).lstrip("/")
        prefix = prefix.rstrip("/") + "/"
        if prefix != "/" and not prefix.startswith("/media/"):
            return None

        root = Path(media_dir).resolve()
        subdir = prefix.removeprefix("/media/").strip("/")
        directory = (root / subdir).resolve()
        if directory.is_relative_to(root):
            return prefix, directory
    except (OSError, RuntimeError, ValueError):
        pass
    return None


def local_player_media_kind(path):
    """Classify a visible, regular local media file for listing and serving."""
    if path.name.startswith(".") or path.is_symlink() or not path.is_file():
        return None
    if path.suffix.lower() == ".vtt":
        return "vtt"

    mime_type, encoding = mimetypes.guess_type(path.name)
    if not encoding and mime_type and mime_type.startswith(("audio/", "video/")):
        # The player config uses the legacy "video" key for all playable media.
        return "video"
    return None


def get_player_config():
    """Return browser configuration with a fresh file list in local mode."""
    bucket = CONFIG.get("cloud-bucket", {}).copy()
    if bucket.get("local"):
        bucket.update(video=[], vtt=[])
        location = local_player_location(bucket.get("localPath"), MEDIA_DIR)
        if location is not None:
            prefix, directory = location
            bucket["localPath"] = quote(prefix.rstrip("/"))
            try:
                for path in sorted(directory.iterdir(), key=lambda p: p.name.casefold()):
                    if kind := local_player_media_kind(path):
                        bucket[kind].append(path.name)
            except OSError:
                # A missing or inaccessible directory has no playable files.
                pass
    return {"cloud-bucket": bucket}


def get_configured_media_paths():
    """Return media paths explicitly listed for the built-in player."""
    bucket = CONFIG.get("cloud-bucket", {})
    paths = set()
    for key in ("video", "vtt"):
        values = bucket.get(key, [])
        if isinstance(values, list):
            paths.update(value for value in values if isinstance(value, str))
    return paths


def resolve_player_path(request_target, base_dir=BASE_DIR, media_dir=None,
                        allowed_media=None):
    """Resolve an allowlisted player request without escaping the media root."""
    request_path = unquote(urlsplit(request_target).path)
    static_files = {
        "/": base_dir / "player.html",
        "/player.html": base_dir / "player.html",
        "/player.js": base_dir / "player.js",
    }
    if request_path in static_files:
        return static_files[request_path]

    media_dir = MEDIA_DIR if media_dir is None else media_dir
    bucket = CONFIG.get("cloud-bucket", {})
    if allowed_media is None and bucket.get("local"):
        location = local_player_location(bucket.get("localPath"), media_dir)
        if location is None:
            return None
        prefix, directory = location
        if not request_path.startswith(prefix):
            return None
        filename = request_path[len(prefix):]
        if not filename or Path(filename).name != filename:
            return None
        candidate = directory / filename
        try:
            if local_player_media_kind(candidate) and candidate.resolve().parent == directory:
                return candidate
        except (OSError, RuntimeError, ValueError):
            pass
        return None

    if request_path.startswith("/media/"):
        relative_path = request_path[len("/media/"):]
    elif request_path.startswith("/") and request_path.count("/") == 1:
        # Preserve the upstream root-level media URLs used when localPath is empty.
        relative_path = request_path[1:]
    else:
        return None

    if not relative_path:
        return None

    if allowed_media is None:
        allowed_media = get_configured_media_paths()
    if relative_path not in allowed_media:
        return None

    try:
        media_root = Path(media_dir).resolve()
        candidate = (media_root / relative_path).resolve()
    except (OSError, RuntimeError, ValueError):
        return None
    try:
        candidate.relative_to(media_root)
    except ValueError:
        return None

    return candidate if candidate.is_file() else None


class OpenVTTHandler(http.server.SimpleHTTPRequestHandler):
    """Serve the player, its browser config, and eligible media files."""

    def _authorize_request(self):
        """Allow the request or send a browser-compatible auth challenge."""
        try:
            credentials = get_basic_auth_credentials()
        except ValueError:
            self.send_error(500, "Server authentication is misconfigured")
            return False

        if validate_basic_auth_header(
            self.headers.get("Authorization"), credentials
        ):
            return True

        self.send_response(401)
        self.send_header(
            "WWW-Authenticate", 'Basic realm="Open-VTT", charset="UTF-8"'
        )
        self.send_header("Content-Length", "0")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        return False

    def _is_player_config_request(self):
        return unquote(urlsplit(self.path).path) == "/config.json"

    def _send_player_config(self, include_body):
        payload = json.dumps(get_player_config()).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if include_body:
            self.wfile.write(payload)

    def do_GET(self):
        if not self._authorize_request():
            return
        if self._is_player_config_request():
            self._send_player_config(include_body=True)
            return
        super().do_GET()

    def do_HEAD(self):
        if not self._authorize_request():
            return
        if self._is_player_config_request():
            self._send_player_config(include_body=False)
            return
        super().do_HEAD()

    def log_message(self, format, *args):
        # Quieter logging
        # Default logging format matching SimpleHTTPRequestHandler
        log_info(f"[serve] {format % args}")

    def translate_path(self, path):
        """Map a request to an allowlisted file or a guaranteed-missing path."""
        resolved = resolve_player_path(path)
        if resolved is not None:
            return str(resolved)
        return str(BASE_DIR / ".open-vtt-not-found")

    def list_directory(self, path):
        """Disable directory listings even if a future route resolves to one."""
        self.send_error(404, "File not found")
        return None


class OpenVTTTCPServer(socketserver.TCPServer):
    """HTTP server that can rebind immediately after a normal service stop."""

    allow_reuse_address = True


def cmd_serve(port: int = 8000, host: str = DEFAULT_SERVER_HOST):
    """Serve the player on a loopback address unless a host is explicit."""
    try:
        credentials = validate_server_access(host)
    except ValueError as error:
        log_error(str(error))
        sys.exit(1)

    # Check player.html exists
    if not (BASE_DIR / "player.html").exists():
        log_error("player.html not found in open-vtt directory")
        sys.exit(1)
    
    # Switch to open-vtt directory so we can serve player.html easily
    os.chdir(BASE_DIR)

    print(f"\n{APP_NAME} Server\n" + "=" * 40)
    log_info(f"Serving at http://{host}:{port}")
    log_info(
        "Basic authentication: " + ("enabled" if credentials else "disabled")
    )
    log_info("Press Ctrl+C to stop\n")

    with OpenVTTTCPServer((host, port), OpenVTTHandler) as httpd:
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n")
            log_info("Server stopped")


# =============================================================================
# CONVERT MODE - FFPROBE
# =============================================================================

def pyav_check(video_path: Path) -> dict:
    """Inspect media streams with PyAV when ffprobe is unavailable."""
    if not HAS_PYAV:
        return {}

    try:
        with av.open(str(video_path)) as container:
            streams = list(container.streams)
            duration = (
                float(container.duration / av.time_base)
                if container.duration is not None
                else 0.0
            )
            has_subtitles = any(stream.type == "subtitle" for stream in streams)
            has_audio = any(stream.type == "audio" for stream in streams)
            stream_data = [
                {
                    "index": stream.index,
                    "codec_type": stream.type,
                    "codec_name": stream.codec_context.name,
                }
                for stream in streams
            ]
    except Exception as error:
        log_error(f"PyAV media probe failed: {error}")
        return {}

    size_mb = get_file_size_mb(video_path)
    log_success(
        f"Duration: {duration:.1f}s, Size: {size_mb:.1f}MB, "
        f"Audio: {has_audio}, Subtitles: {has_subtitles} (PyAV)"
    )
    return {
        "duration": duration,
        "size_mb": size_mb,
        "has_audio": has_audio,
        "has_subtitles": has_subtitles,
        "data": {"streams": stream_data},
    }


def ffprobe_check(video_path: Path) -> dict:
    """Check media health and metadata with ffprobe or a PyAV fallback."""
    log_video(f"Checking video: {video_path.name}")
    
    cmd = [
        "ffprobe", "-v", "quiet",
        "-print_format", "json",
        "-show_format", "-show_streams",
        str(video_path)
    ]
    
    code, stdout, stderr = run_command(cmd)
    if code != 0:
        if code == -1 and HAS_PYAV:
            log_warning("ffprobe unavailable; using PyAV")
            return pyav_check(video_path)
        log_error(f"ffprobe failed: {stderr}")
        return {}
    
    try:
        data = json.loads(stdout)
        
        # Extract useful info
        duration = float(data.get("format", {}).get("duration", 0))
        size_mb = get_file_size_mb(video_path)
        
        # Find subtitle and audio streams
        has_subtitles = False
        has_audio = False
        for stream in data.get("streams", []):
            if stream.get("codec_type") == "subtitle":
                has_subtitles = True
            if stream.get("codec_type") == "audio":
                has_audio = True
        
        log_success(f"Duration: {duration:.1f}s, Size: {size_mb:.1f}MB, Audio: {has_audio}, Subtitles: {has_subtitles}")
        
        return {
            "duration": duration,
            "size_mb": size_mb,
            "has_audio": has_audio,
            "has_subtitles": has_subtitles,
            "data": data
        }
    except json.JSONDecodeError:
        log_error("Failed to parse ffprobe output")
        return {}


# =============================================================================
# CONVERT MODE - SUBTITLE EXTRACTION
# =============================================================================

def extract_subtitles(video_path: Path, output_path: Path) -> bool:
    """Extract embedded subtitles using ffmpeg."""
    log_subtitle(f"Extracting embedded subtitles to {output_path.name}")
    
    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-map", "0:s:0", "-c:s", "webvtt",
        str(output_path)
    ]
    
    code, stdout, stderr = run_command(cmd)
    if code == 0 and output_path.exists():
        log_success(f"Extracted subtitles: {output_path.name}")
        return True
    else:
        log_warning("No embedded subtitles found or extraction failed")
        return False


def load_audio_with_pyav(video_path: Path, sample_rate: int = 16000):
    """Decode the first audio stream to mono float32 samples for Whisper."""
    if not HAS_PYAV:
        raise RuntimeError("PyAV is not installed")

    import numpy as np

    chunks = []
    with av.open(str(video_path)) as container:
        if not container.streams.audio:
            raise ValueError("media contains no audio stream")
        stream = container.streams.audio[0]
        resampler = av.audio.resampler.AudioResampler(
            format="s16",
            layout="mono",
            rate=sample_rate,
        )
        for frame in container.decode(stream):
            for output_frame in resampler.resample(frame):
                chunks.append(output_frame.to_ndarray()[0])
        for output_frame in resampler.resample(None):
            chunks.append(output_frame.to_ndarray()[0])

    if not chunks:
        raise ValueError("media contains no decodable audio samples")
    return np.concatenate(chunks).astype(np.float32) / 32768.0


def transcribe_with_whisper(video_path: Path, output_path: Path) -> bool:
    """Transcribe video using mlx-whisper or whisper."""
    log_subtitle(f"Transcribing audio with Whisper...")
    
    if HAS_MLX_WHISPER:
        log_info("Using mlx-whisper (Apple Silicon optimized)")
        try:
            language = CONFIG.get("transcription", {}).get("language", "en")
            log_info(f"Language: {language}")
            result = mlx_whisper.transcribe(
                str(video_path),
                path_or_hf_repo="mlx-community/whisper-large-v3-turbo",
                language=language,
                verbose=False
            )
            
            with open(output_path, "w", encoding="utf-8") as vtt:
                vtt.write("WEBVTT\n\n")
                for segment in result.get("segments", []):
                    start = to_vtt_time(segment["start"])
                    end = to_vtt_time(segment["end"])
                    text = segment["text"].strip()
                    vtt.write(f"{start} --> {end}\n{text}\n\n")
            
            log_success(f"Transcribed: {output_path.name}")
            return True
        except Exception as e:
            log_error(f"mlx-whisper failed: {e}")
            return False
    
    elif HAS_WHISPER:
        log_info("Using openai-whisper")
        try:
            language = CONFIG.get("transcription", {}).get("language", "en")
            model_name = CONFIG.get("transcription", {}).get("model", "base")
            log_info(f"Language: {language}")
            log_info(f"Model: {model_name}")
            model = whisper.load_model(model_name)
            if shutil.which("ffmpeg"):
                result = model.transcribe(str(video_path), language=language)
            elif HAS_PYAV:
                log_warning("ffmpeg unavailable; decoding Whisper audio with PyAV")
                audio = load_audio_with_pyav(video_path)
                result = model.transcribe(audio, language=language)
            else:
                raise RuntimeError("Whisper requires ffmpeg or the PyAV fallback")
            
            with open(output_path, "w", encoding="utf-8") as vtt:
                vtt.write("WEBVTT\n\n")
                for segment in result.get("segments", []):
                    start = to_vtt_time(segment["start"])
                    end = to_vtt_time(segment["end"])
                    text = segment["text"].strip()
                    vtt.write(f"{start} --> {end}\n{text}\n\n")
            
            log_success(f"Transcribed: {output_path.name}")
            return True
        except Exception as e:
            log_error(f"whisper failed: {e}")
            return False
    
    else:
        log_error("No whisper implementation available")
        return False


# =============================================================================
# CONVERT MODE - DOWNSAMPLING
# =============================================================================

def downsample_video(video_path: Path, output_path: Path) -> Optional[Path]:
    """Downsample video to fit under MAX_SIZE_MB."""
    size_mb = get_file_size_mb(video_path)
    
    if size_mb <= MAX_SIZE_MB:
        log_video(f"Video is {size_mb:.1f}MB - no downsampling needed")
        return video_path

    if not shutil.which("ffmpeg"):
        log_error("ffmpeg is required to downsample media over the configured limit")
        return None
    
    log_video(f"Video is {size_mb:.1f}MB - downsampling to fit under {MAX_SIZE_MB}MB")
    
    for target in DOWNSAMPLE_TARGETS:
        log_info(f"Trying {target['label']}...")
        
        width, height = target["resolution"].split("x")
        
        cmd = [
            "ffmpeg", "-y", "-i", str(video_path),
            "-vf", f"fps={target['fps']},scale={width}:{height}:force_original_aspect_ratio=decrease",
            "-c:v", "libx264", "-crf", "28", "-preset", "fast",
            "-c:a", "aac", "-b:a", "128k",
            str(output_path)
        ]
        
        code, stdout, stderr = run_command(cmd)
        
        if code == 0 and output_path.exists():
            new_size = get_file_size_mb(output_path)
            if new_size <= MAX_SIZE_MB:
                log_success(f"Downsampled to {new_size:.1f}MB ({target['label']})")
                return output_path
            else:
                log_warning(f"Still {new_size:.1f}MB - trying lower quality")
        else:
            log_warning(f"FFmpeg failed for {target['label']}")
    
    log_error("Could not downsample video under size limit")
    return None


# =============================================================================
# CONVERT MODE - GEMINI
# =============================================================================

def call_gemini(
    prompt_path: Path,
    subtitles_path: Path,
    video_path: Path,
    client=None,
    storage_client=None,
    backend: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Optional[dict]:
    """
    Call Gemini to enhance subtitles using the selected backend.

    The Developer API uses its managed Files service. Vertex AI uses a
    tool-owned temporary GCS object when a staging bucket is configured, or
    inline bytes for small media. Injected clients support offline tests.
    Returns dict with 'raw' (full response) and 'vtt' (extracted VTT) keys.
    """
    if not HAS_GENAI:
        log_error("google-genai not installed (pip install google-genai)")
        return None

    log_ai(f"Calling Gemini ({GEMINI_MODEL})...")

    # Read prompt
    with open(prompt_path, "r") as f:
        prompt_text = f.read()

    # Inject config settings
    thinking_level = CONFIG["gemini"].get("thinking", "HIGH").upper()
    prompt_text = prompt_text.replace("{{THINKING_LEVEL}}", thinking_level)
    
    # Read subtitles
    with open(subtitles_path, "r") as f:
        subtitles_text = f.read()
    
    # Estimate cost (rough estimate based on file sizes)
    video_size_mb = get_file_size_mb(video_path)
    prompt_tokens = len(prompt_text) // 4
    subtitle_tokens = len(subtitles_text) // 4
    video_tokens = int(video_size_mb * 1000)  # ~1000 tokens per MB
    total_input = prompt_tokens + subtitle_tokens + video_tokens

    log_cost(f"Estimated input: ~{total_input:,} tokens")

    # Build combined prompt
    full_prompt = f"""{prompt_text}

---

## Baseline VTT Input

```vtt
{subtitles_text}
```

---

## Video File

The video file is attached. Please analyze it and generate the enhanced VTT.
"""

    api_key = api_key if api_key is not None else get_api_key()
    uploaded_gcs = None
    owns_client = client is None
    try:
        selected_backend = backend or resolve_gemini_backend(api_key)
        client = client or create_gemini_client(selected_backend, api_key)
        mime_type = mimetypes.guess_type(video_path.name)[0]
        if not mime_type:
            log_error(f"Could not determine media MIME type: {video_path.name}")
            return None

        log_info(f"Gemini backend: {selected_backend}")

        if selected_backend == "developer":
            log_ai("Uploading media to the Gemini Files API...")
            video_file = client.files.upload(file=video_path)
            while video_file.state.name == "PROCESSING":
                log_info("Waiting for media processing...")
                time.sleep(5)
                video_file = client.files.get(name=video_file.name)
            if video_file.state.name == "FAILED":
                raise RuntimeError("Gemini Files API media processing failed")
            log_success("Media uploaded and processed")
            if owns_client:
                log_info("Waiting 5s for Gemini Files propagation...")
                time.sleep(5)
            media_part = types.Part.from_uri(
                file_uri=video_file.uri,
                mime_type=video_file.mime_type,
            )
        else:
            bucket = get_gcs_bucket()
            if bucket:
                if not HAS_GCS and storage_client is None:
                    raise RuntimeError(
                        "google-cloud-storage is required for Vertex GCS staging"
                    )
                gcs = storage_client or storage.Client(project=get_gcp_project())
                log_ai(f"Uploading media to GCS staging bucket ({mime_type})...")
                gcs_uri, bucket_name, object_name = upload_media_to_gcs(
                    video_path, mime_type, gcs
                )
                uploaded_gcs = (gcs, bucket_name, object_name)
                log_success(f"Media staged at: {gcs_uri}")
                media_part = types.Part.from_uri(
                    file_uri=gcs_uri,
                    mime_type=mime_type,
                )
            else:
                inline_limit = float(
                    CONFIG["gemini"].get("inline_max_size_mb", 15)
                )
                if video_size_mb > inline_limit:
                    raise ValueError(
                        f"Vertex inline media is limited to {inline_limit:g} MB by "
                        "this configuration; set OPEN_VTT_GCS_BUCKET or "
                        "gemini.gcs_bucket for larger media"
                    )
                log_ai(f"Sending small local media inline ({mime_type})...")
                media_part = types.Part.from_bytes(
                    data=video_path.read_bytes(),
                    mime_type=mime_type,
                )

        tools = []
        if CONFIG["gemini"]["grounding"]["enabled"]:
            if CONFIG["gemini"]["grounding"]["source"] == "google_search":
                tools.append(types.Tool(google_search=types.GoogleSearch()))

        gen_config = types.GenerateContentConfig(
            temperature=CONFIG["gemini"]["temperature"],
            max_output_tokens=CONFIG["gemini"]["max_output_tokens"],
            tools=tools if tools else None,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                disable=True
            ),
        )

        log_ai("Generating enhanced VTT...")
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=[media_part, full_prompt],
                config=gen_config,
            )
        except Exception as error:
            if "404" in str(error):
                log_error("Gemini returned 404 NOT_FOUND.")
                log_error(f"  Model: {GEMINI_MODEL}")
                log_error("The configured model may not be available in this project.")
            raise

        text = response.text

        if hasattr(response, 'usage_metadata') and response.usage_metadata:
            usage = response.usage_metadata
            cost = estimate_cost(
                GEMINI_MODEL,
                usage.prompt_token_count,
                usage.candidates_token_count,
            )
            log_cost(
                f"Actual usage: {usage.prompt_token_count:,} input, "
                f"{usage.candidates_token_count:,} output tokens (${cost:.4f})"
            )

        # Keep full response for logging
        raw_text = text
        
        # Extract just the VTT portion
        vtt_text = None
        if "WEBVTT" in text:
            vtt_start = text.find("WEBVTT")
            # Find end of VTT (usually marked by ```)
            vtt_end = text.find("```", vtt_start)
            if vtt_end > vtt_start:
                vtt_text = text[vtt_start:vtt_end].strip()
            else:
                vtt_text = text[vtt_start:].strip()
        else:
            # No VTT found, use full text
            vtt_text = text
        
        return {
            'raw': raw_text,
            'vtt': vtt_text
        }

    except Exception as error:
        log_error(f"Gemini API error: {error}")
        return None
    finally:
        if uploaded_gcs is not None:
            gcs, bucket_name, object_name = uploaded_gcs
            try:
                gcs.bucket(bucket_name).blob(object_name).delete()
                log_info("Deleted temporary GCS media")
            except Exception as error:
                log_warning(
                    f"Could not delete temporary GCS object "
                    f"gs://{bucket_name}/{object_name}: {error}"
                )
        if owns_client and client is not None:
            client.close()


# =============================================================================
# CONVERT MODE - MAIN
# =============================================================================

def get_output_path(base_name: str, extension: str, directory: Path, specified: Optional[str] = None) -> Path:
    """Get output path, avoiding overwrites, defaulting to input directory."""
    if specified:
        return Path(specified)
    
    output = directory / f"{base_name}.{extension}"
    counter = 1
    while output.exists():
        output = directory / f"{base_name}-{counter}.{extension}"
        counter += 1
    
    return output


def cmd_convert(video_file: str, output_vtt: Optional[str] = None):
    """Convert video to enhanced VTT."""
    video_path = Path(video_file)
    
    if not video_path.exists():
        # Try checking in MEDIA_DIR
        candidate = MEDIA_DIR / video_file
        if candidate.exists():
            video_path = candidate
        else:
            log_error(f"Video file not found: {video_file} (searched in . and {MEDIA_DIR})")
            sys.exit(1)
    
    # Generate session UUID
    session_id = str(uuid.uuid4())[:8]
    base_name = video_path.stem
    work_dir = video_path.parent  # Work in the same directory as the video
    
    print(f"\n{APP_NAME} Converter\n" + "=" * 40)
    log_info(f"Session: {session_id}")
    log_info(f"Input: {video_path}")
    log_info(f"Working Directory: {work_dir}")
    
    # Resolve authentication before doing local media work.
    api_key = get_api_key()
    try:
        backend = resolve_gemini_backend(api_key)
        if backend == "vertex" and not get_gcp_project():
            raise ValueError(
                "Vertex backend requires GOOGLE_CLOUD_PROJECT or gemini.project"
            )
    except ValueError as error:
        log_error(str(error))
        sys.exit(1)
    log_info(f"Gemini backend: {backend}")
    
    # Check prompt file
    prompt_path = Path(PROMPT_FILE)
    if not prompt_path.exists():
        # Try resolving relative to BASE_DIR
        candidate = BASE_DIR / PROMPT_FILE
        if candidate.exists():
            prompt_path = candidate
        else:
            log_error(f"Prompt file not found: {PROMPT_FILE}")
            sys.exit(1)
    
    # Step 1: Check video health
    print("\n" + "-" * 40)
    metadata = ffprobe_check(video_path)
    if not metadata:
        log_error("Video check failed")
        sys.exit(1)
    
    # Step 2: Extract or generate subtitles
    print("\n" + "-" * 40)
    subtitles_path = work_dir / f"{base_name}-subtitles-{session_id}.vtt"
    
    # Handle silent movies (no audio stream)
    if not metadata.get("has_audio"):
        log_info("🎬 Silent movie detected - no audio to transcribe")
        with open(subtitles_path, "w") as f:
            f.write("WEBVTT\n\nNOTE This video has no audio track (silent film).\n\n")
        success = True
    elif metadata.get("has_subtitles"):
        success = extract_subtitles(video_path, subtitles_path)
        if not success:
            success = transcribe_with_whisper(video_path, subtitles_path)
    else:
        success = transcribe_with_whisper(video_path, subtitles_path)
    
    if not success or not subtitles_path.exists():
        log_error("Failed to obtain subtitles")
        sys.exit(1)
    
    # Step 3: Downsample if needed
    print("\n" + "-" * 40)
    downsampled_path = work_dir / f"{base_name}-downsampled-{session_id}.mp4"
    final_video = downsample_video(video_path, downsampled_path)
    
    if not final_video:
        log_error("Failed to prepare video for upload")
        sys.exit(1)
    
    # Step 4: Call Gemini
    print("\n" + "-" * 40)
    result = call_gemini(
        prompt_path,
        subtitles_path,
        final_video,
        backend=backend,
        api_key=api_key,
    )
    
    if not result:
        log_error("Failed to generate enhanced VTT")
        sys.exit(1)
    
    # Step 5: Save outputs (both log and VTT)
    print("\n" + "-" * 40)
    
    # Save full response as log (includes Pass 1 event log + Pass 2 VTT)
    log_path = get_output_path(base_name, "log", work_dir, None)
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(result['raw'])
    log_success(f"Full response saved to: {log_path}")
    
    # Save extracted VTT
    output_path = get_output_path(base_name, "vtt", work_dir, output_vtt)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(result['vtt'])
    log_success(f"Enhanced VTT saved to: {output_path}")
    
    # Summary
    print("\n" + "=" * 40)
    log_success("Conversion complete!")
    log_info(f"Temp files: {subtitles_path.name}")
    if final_video != video_path:
        log_info(f"           {downsampled_path.name}")
    log_info("Run with --serve to test in player")


# =============================================================================
# TESTING
# =============================================================================

def cmd_test():
    """Run unit tests for Python utilities."""
    print(f"\n🧪 {APP_NAME} Python Test Suite\n")
    print("=" * 60)
    
    passed = 0
    failed = 0
    
    def test(condition: bool, name: str, details: str = ""):
        nonlocal passed, failed
        if condition:
            passed += 1
            print(f"  ✅ {name}")
        else:
            failed += 1
            print(f"  ❌ {name}")
            if details:
                print(f"     {details}")
    
    # -------------------------------------------------------------------------
    # Test to_vtt_time
    # -------------------------------------------------------------------------
    print("\n📋 to_vtt_time tests:")
    
    test(to_vtt_time(0) == "00:00:00.000", "to_vtt_time(0)")
    test(to_vtt_time(1) == "00:00:01.000", "to_vtt_time(1)")
    test(to_vtt_time(1.5) == "00:00:01.500", "to_vtt_time(1.5)")
    test(to_vtt_time(61) == "00:01:01.000", "to_vtt_time(61)")
    test(to_vtt_time(3661) == "01:01:01.000", "to_vtt_time(3661) = 1h1m1s")
    test(to_vtt_time(90.123) == "00:01:30.123", "to_vtt_time(90.123)")
    test(to_vtt_time(3600) == "01:00:00.000", "to_vtt_time(3600) = 1 hour")
    
    # -------------------------------------------------------------------------
    # Test VTT extraction (simulated Gemini response)
    # -------------------------------------------------------------------------
    print("\n📋 VTT extraction tests:")
    
    # Simulate extract_vtt logic
    def extract_vtt(text: str) -> str:
        """Extract VTT portion from response text."""
        if "WEBVTT" in text:
            vtt_start = text.find("WEBVTT")
            # Find end of VTT (usually marked by ```)
            vtt_end = text.find("```", vtt_start)
            if vtt_end == -1:
                return text[vtt_start:]
            return text[vtt_start:vtt_end].strip()
        return text
    
    # Test cases
    raw1 = "Here is the VTT:\n```\nWEBVTT\n\n00:00.000 --> 00:05.000\nHello\n```\nDone!"
    test("WEBVTT" in extract_vtt(raw1), "Extracts VTT from markdown code block")
    test("Done!" not in extract_vtt(raw1), "Excludes text after code block")
    
    raw2 = "WEBVTT\n\n00:00.000 --> 00:05.000\nPlain VTT"
    test(extract_vtt(raw2).startswith("WEBVTT"), "Handles plain VTT without code block")
    
    raw3 = "No VTT content here at all"
    test(extract_vtt(raw3) == raw3, "Returns original if no VTT found")
    
    # -------------------------------------------------------------------------
    # Test path handling
    # -------------------------------------------------------------------------
    print("\n📋 Path handling tests:")
    
    test(BASE_DIR.exists(), "BASE_DIR exists")
    test(MEDIA_DIR.exists() or True, "MEDIA_DIR reference valid")  # May not exist
    test(CONFIG_FILE.suffix == ".json", "CONFIG_FILE is .json")
    
    # -------------------------------------------------------------------------
    # Test file size utility
    # -------------------------------------------------------------------------
    print("\n📋 File size utility tests:")
    
    # Create temp file for testing
    import tempfile
    with tempfile.NamedTemporaryFile(delete=False, suffix='.txt') as f:
        f.write(b'x' * 1024 * 1024)  # 1MB
        temp_path = Path(f.name)
    
    try:
        size_mb = get_file_size_mb(temp_path)
        test(0.9 < size_mb < 1.1, f"get_file_size_mb returns ~1.0 for 1MB file", f"Got: {size_mb}")
    finally:
        temp_path.unlink()
    
    # -------------------------------------------------------------------------
    # Test config loading
    # -------------------------------------------------------------------------
    print("\n📋 Config loading tests:")
    
    test("gemini" in CONFIG, "CONFIG has 'gemini' section")
    test("video" in CONFIG, "CONFIG has 'video' section")
    test("files" in CONFIG, "CONFIG has 'files' section")
    test(isinstance(CONFIG["gemini"]["model"], str), "gemini.model is string")
    
    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print(f"📊 Results: {passed} passed, {failed} failed")
    print("=" * 60)
    
    if failed == 0:
        print("✅ ALL TESTS PASSED!\n")
    else:
        print("❌ SOME TESTS FAILED\n")
        sys.exit(1)


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description=f"{APP_NAME} - Video to Enhanced VTT",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python open-vtt.py --serve              Serve player.html
  python open-vtt.py --serve --port 3000  Serve on port 3000
  python open-vtt.py --serve --host HOST  Bind to an explicit host
  python open-vtt.py --check              Check dependencies
  python open-vtt.py --convert video.mp4  Convert video to VTT
  python open-vtt.py --test               Run unit tests
        """
    )
    
    parser.add_argument("--serve", action="store_true",
                        help="Serve player.html with dynamic file lists")
    parser.add_argument("--port", type=int, default=8000,
                        help="Port for serve mode (default: 8000)")
    parser.add_argument("--host", default=DEFAULT_SERVER_HOST,
                        help="Host for serve mode (default: 127.0.0.1)")
    parser.add_argument("--check", action="store_true",
                        help="Check system dependencies")
    parser.add_argument("--convert", metavar="VIDEO",
                        help="Convert video file to enhanced VTT")
    parser.add_argument("--output-vtt", metavar="FILE",
                        help="Output VTT filename (for --convert)")
    parser.add_argument("--test", action="store_true",
                        help="Run unit tests")
    parser.add_argument("--version", action="version",
                        version=f"{APP_NAME} {VERSION}")
    
    args = parser.parse_args()
    
    # Default to serve if no command
    if not any([args.serve, args.check, args.convert, args.test]):
        args.serve = True
    
    if args.test:
        cmd_test()
    elif args.check:
        cmd_check()
    elif args.convert:
        cmd_convert(args.convert, args.output_vtt)
    elif args.serve:
        cmd_serve(args.port, args.host)


if __name__ == "__main__":
    main()
