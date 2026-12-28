"""Shared video discovery, deduplication, and ego-vehicle filtering helpers."""

import hashlib
import os
from typing import Dict, Iterable, List, Tuple

VIDEO_EXTENSIONS = (".mp4", ".mov", ".avi", ".mkv")
EXCLUDED_DIRS = {
    "outputs",
    "datasets",
    "models",
    "android-app",
    "docs",
    "firmware",
    "src",
    "runs",
    ".git",
    "__pycache__",
}


def sha256_file(path: str) -> str:
    """Compute SHA-256 hex digest for a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def discover_unique_videos(
    root_dir: str,
    extensions: Iterable[str] = VIDEO_EXTENSIONS,
) -> Tuple[List[str], List[str]]:
    """Find unique video files under root_dir and input subfolders, skipping duplicates."""
    exts = tuple(e.lower() for e in extensions)
    candidates: List[str] = []

    for dirpath, dirnames, filenames in os.walk(root_dir):
        dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDED_DIRS and not d.startswith("."))
        for fname in sorted(filenames):
            if fname.lower().endswith(exts):
                candidates.append(os.path.join(dirpath, fname))

    seen_hashes: Dict[str, str] = {}
    unique_videos: List[str] = []
    skipped_duplicates: List[str] = []

    for path in sorted(candidates):
        digest = sha256_file(path)
        if digest in seen_hashes:
            skipped_duplicates.append(path)
        else:
            seen_hashes[digest] = path
            unique_videos.append(path)

    return unique_videos, skipped_duplicates


def is_ego_mount_box(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    width: int,
    height: int,
    label: str = "",
) -> bool:
    """Detect bottom-edge and bottom-corner boxes caused by handlebar, mirror, arm, or helmet."""
    if width <= 0 or height <= 0:
        return False
    nx1 = x1 / width
    ny1 = y1 / height
    nx2 = x2 / width
    ny2 = y2 / height
    nw = nx2 - nx1

    # Full-width foreground object glued to bottom edge (scooter dashboard / helmet)
    if ny2 >= 0.95 and ny1 >= 0.38 and nw >= 0.72:
        return True

    # Right/left mirror + hand grip falsely tagged as vehicle/person at very bottom edge
    if label in ("motorcycle", "bicycle", "train", "person") and ny2 >= 0.96 and ny1 >= 0.50 and nw >= 0.50:
        return True

    # Bottom-left or bottom-right corner rider sleeve / glove / mirror mount
    if ny2 >= 0.94 and ny1 >= 0.48 and (nx1 <= 0.04 or nx2 >= 0.96) and nw >= 0.24:
        return True

    # Bottom-center rider helmet / scooter dashboard glued to lower edge
    cx = 0.5 * (nx1 + nx2)
    if ny2 >= 0.93 and ny1 >= 0.65 and nw >= 0.40 and 0.25 <= cx <= 0.75:
        return True

    return False
