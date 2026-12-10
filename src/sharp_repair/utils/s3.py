"""S3 helpers. The bucket name comes from the SHARP_BUCKET environment variable."""

from __future__ import annotations

import os
import subprocess


def bucket() -> str:
    name = os.environ.get("SHARP_BUCKET")
    if not name:
        raise RuntimeError("Set SHARP_BUCKET to the project S3 bucket name")
    return name


def sync(src: str, dst: str, *extra: str) -> None:
    """Thin wrapper around `aws s3 sync`."""
    subprocess.run(["aws", "s3", "sync", src, dst, *extra], check=True)
