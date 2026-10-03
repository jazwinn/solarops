"""Download the official vendor documents listed in data/raw/docs/sources.json.

The PDFs are the publishers' copyrighted material, so they are fetched from the
official URLs into data/raw/docs/vendor/ (git-ignored) instead of being committed.
Each download is checked to really be a PDF (an error page served with HTTP 200
would otherwise be ingested as a "document"), and its size and SHA-256 are
recorded in vendor/fetched.json so later runs can detect a changed upstream file.

Usage:
    python -m scripts.fetch_docs            # download missing files
    python -m scripts.fetch_docs --force    # re-download everything
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.logging_utils import get_logger  # noqa: E402
from core.settings import get_settings  # noqa: E402

logger = get_logger(__name__)

USER_AGENT = "solarops-triage-copilot/0.1 (document fetcher)"
MAX_BYTES = 50 * 1024 * 1024  # refuse anything implausibly large for a manual
CHUNK = 1 << 16


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path) -> dict[str, object]:
    """Stream `url` to `dest` atomically after validating it is a PDF."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(req, timeout=120) as resp, tempfile.NamedTemporaryFile(
        dir=dest.parent, suffix=".part", delete=False
    ) as tmp:
        tmp_path = Path(tmp.name)
        total = 0
        first = b""
        while block := resp.read(CHUNK):
            if not first:
                first = block[:8]
            total += len(block)
            if total > MAX_BYTES:
                tmp.close()
                tmp_path.unlink(missing_ok=True)
                raise ValueError(f"{url} exceeds {MAX_BYTES} bytes; refusing")
            tmp.write(block)
    if not first.startswith(b"%PDF-"):
        tmp_path.unlink(missing_ok=True)
        raise ValueError(f"{url} did not return a PDF (starts with {first!r})")
    tmp_path.replace(dest)
    return {"bytes": total, "sha256": _sha256(dest)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="Re-download files that already exist.")
    args = parser.parse_args()

    settings = get_settings()
    manifest = json.loads((settings.docs_dir / "sources.json").read_text(encoding="utf-8"))
    vendor_dir = settings.docs_dir / "vendor"
    record_path = vendor_dir / "fetched.json"
    record: dict[str, dict[str, object]] = (
        json.loads(record_path.read_text(encoding="utf-8")) if record_path.exists() else {}
    )

    failures = 0
    for doc in manifest["documents"]:
        dest = vendor_dir / doc["filename"]
        if dest.exists() and not args.force:
            logger.info("doc_present", extra={"id": doc["id"], "file": dest.name})
            continue
        try:
            info = download(doc["url"], dest)
        except Exception as exc:  # noqa: BLE001 - report every failure, keep going
            failures += 1
            logger.error("doc_download_failed", extra={"id": doc["id"], "error": f"{type(exc).__name__}: {exc}"})
            continue
        previous = record.get(doc["id"], {}).get("sha256")
        record[doc["id"]] = {
            **info,
            "url": doc["url"],
            "file": dest.name,
            "fetched_at": datetime.now(timezone.utc).isoformat(),
        }
        logger.info("doc_downloaded", extra={"id": doc["id"], "file": dest.name, "bytes": info["bytes"],
                                             "changed_upstream": previous is not None and previous != info["sha256"]})

    vendor_dir.mkdir(parents=True, exist_ok=True)
    record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
