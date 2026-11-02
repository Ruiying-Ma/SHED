"""Huridocs layout analysis: the header-identification step used in the paper.

The service runs in Docker (https://github.com/huridocs/pdf-document-layout-analysis).
`ensure_service` finds a running one or starts a managed container for you.

Environment variables:
    SHED_HURIDOCS_URL     use this server instead of managing a container
    SHED_HURIDOCS_IMAGE   image for the managed container
    SHED_HURIDOCS_MEMORY  memory cap for the managed container (default 8g)
"""
import json
import os
import shutil
import subprocess
import sys
import time
from typing import Dict, List, Optional

import httpx

DEFAULT_PORT = 5060
DEFAULT_URL = f"http://localhost:{DEFAULT_PORT}"
DEFAULT_IMAGE = "huridocs/pdf-document-layout-analysis:v0.0.35"
DEFAULT_MEMORY = "8g"
CONTAINER_NAME = "shed-huridocs"


class HuridocsUnavailable(RuntimeError):
    pass


def _log(msg: str):
    print(f"[shed] {msg}", file=sys.stderr, flush=True)


def service_url() -> str:
    return os.environ.get("SHED_HURIDOCS_URL", DEFAULT_URL).rstrip("/")


def is_up(url: Optional[str] = None, timeout: float = 3.0) -> bool:
    url = (url or service_url()).rstrip("/")
    try:
        return httpx.get(f"{url}/info", timeout=timeout).status_code == 200
    except httpx.HTTPError:
        return False


def docker_available() -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=15).returncode == 0
    except (subprocess.SubprocessError, OSError):
        return False


def _container_state() -> Optional[str]:
    r = subprocess.run(["docker", "inspect", "-f", "{{.State.Status}}", CONTAINER_NAME],
                       capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def start_container(image: Optional[str] = None, memory: Optional[str] = None, wait: float = 1800.0) -> str:
    """Start (or resume) the managed Huridocs container and wait until it answers."""
    if not docker_available():
        raise HuridocsUnavailable(
            "Docker is not available. Install Docker, or point SHED_HURIDOCS_URL at a running "
            "Huridocs server, or use backend='outline' for PDFs with bookmarks.")
    image = image or os.environ.get("SHED_HURIDOCS_IMAGE", DEFAULT_IMAGE)
    memory = memory or os.environ.get("SHED_HURIDOCS_MEMORY", DEFAULT_MEMORY)
    state = _container_state()
    if state == "running":
        pass
    elif state is not None:
        _log(f"starting existing container {CONTAINER_NAME}")
        subprocess.run(["docker", "start", CONTAINER_NAME], check=True, capture_output=True)
    else:
        _log(f"starting Huridocs ({image}, memory cap {memory}); the first run downloads several GB")
        subprocess.run([
            "docker", "run", "-d", "--name", CONTAINER_NAME,
            "-p", f"{DEFAULT_PORT}:{DEFAULT_PORT}",
            "--memory", memory, "--memory-swap", memory,
            image,
        ], check=True)
    deadline = time.time() + wait
    while time.time() < deadline:
        if is_up(DEFAULT_URL):
            _log("Huridocs is ready")
            return DEFAULT_URL
        time.sleep(5)
    raise HuridocsUnavailable(f"Huridocs did not become ready within {wait:.0f}s; see `docker logs {CONTAINER_NAME}`")


def stop_container():
    if _container_state() is not None:
        subprocess.run(["docker", "rm", "-f", CONTAINER_NAME], check=True, capture_output=True)


def status() -> Dict:
    url = service_url()
    return {
        "url": url,
        "up": is_up(url),
        "docker": docker_available(),
        "managed_container": _container_state() if shutil.which("docker") else None,
    }


def ensure_service(auto_start: bool = True) -> str:
    """Return the URL of a reachable Huridocs server, starting the managed container if needed."""
    url = service_url()
    if is_up(url):
        return url
    if "SHED_HURIDOCS_URL" in os.environ:
        raise HuridocsUnavailable(f"SHED_HURIDOCS_URL={url} is not reachable")
    if not auto_start:
        raise HuridocsUnavailable(f"No Huridocs server at {url}. Run `shed-tools huridocs start`.")
    return start_container()


def analyze(pdf_path: str, url: Optional[str] = None, fast: bool = True, timeout: float = 3600.0) -> List[Dict]:
    """Run layout analysis on a PDF. Returns Huridocs' list of boxes.

    fast=True (default) uses the LightGBM models, which are much faster on a CPU.
    fast=False uses the VGT model, which the paper used; it can find different headers.
    """
    url = (url or ensure_service()).rstrip("/")
    with open(pdf_path, "rb") as f:
        resp = httpx.post(
            f"{url}/",
            files={"file": (os.path.basename(pdf_path), f, "application/pdf")},
            data={"fast": "true" if fast else "false"},
            timeout=timeout,
        )
    resp.raise_for_status()
    result = resp.json()
    if isinstance(result, str):  # some versions double-encode
        result = json.loads(result)
    if not isinstance(result, list):
        raise RuntimeError(f"Unexpected Huridocs response: {str(result)[:300]}")
    return result
