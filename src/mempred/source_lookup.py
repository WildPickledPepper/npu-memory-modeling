"""Explicit public source retrieval. Prediction only replays local evidence."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import re
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

from .framework_spec import _digest, _file


SIDES = ("model", "framework", "backend")
MAX_BYTES = 8 * 1024 * 1024


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _check_url(url: str) -> None:
    parsed = urlsplit(url)
    if (parsed.scheme != "https" or parsed.netloc not in {"raw.githubusercontent.com", "raw.gitcode.com"}
            or parsed.query or parsed.fragment or not re.fullmatch(r"/[\w./+-]+\.py", parsed.path)):
        raise ValueError("Use a public HTTPS raw GitHub/GitCode Python URL without credentials or query")
    parts = parsed.path[1:].split("/")
    if len(parts) < 4 or any(p in {"", ".", ".."} for p in parts):
        raise ValueError("Expected owner/repository/revision/path")
    if parsed.netloc == "raw.gitcode.com":
        if len(parts) < 5 or parts[2] != "raw":
            raise ValueError("Expected GitCode owner/repository/raw/revision/path")
        revision = parts[3]
    else:
        revision = parts[2]
    if revision in {"main", "master", "HEAD", "latest"}:
        raise ValueError("Select the target release tag or commit, not a moving default branch")


def fetch_source(side: str, url: str, out: Path) -> dict:
    """One explicit GET, no installation, execution, redirects or TLS downgrade."""
    if side not in SIDES:
        raise ValueError("Invalid source side")
    _check_url(url)
    out.mkdir(parents=True, exist_ok=False)
    record = {"side": side, "url": url}
    try:
        with build_opener(_NoRedirect()).open(url, timeout=20) as response:
            data = response.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES or not ast.parse(data).body:
            raise ValueError("Empty or oversized source")
    except HTTPError as exc:
        record["error"] = f"HTTP {exc.code}"
        exc.close()
    except (OSError, SyntaxError, ValueError) as exc:
        record["error"] = type(getattr(exc, "reason", exc)).__name__
    else:
        with (out / "source.py").open("xb") as stream:
            stream.write(data)
        record["sha256"] = hashlib.sha256(data).hexdigest()
    record["digest"] = _digest(record)
    with (out / "lookup.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(record, stream, indent=2)
    return record


def verify_lookup(lookup: dict, root: Path, facts: dict) -> dict:
    """Record attempts separately from matching the active implementation."""
    if not isinstance(lookup, dict) or set(lookup) != set(SIDES):
        raise ValueError("Source lookup must cover model, framework and backend separately")
    inputs = [facts["request"][key] for key in ("config", "trainer") if facts["request"][key]]
    if not inputs:
        raise ValueError("Index the actual training config or entry with extract-facts")
    report = {"training": {name: facts["files"][name] for name in inputs}}
    for side in SIDES:
        item = lookup[side]
        if not isinstance(item, dict) or not all(
            isinstance(item.get(k), str) and item[k].strip() for k in ("target", "version", "impact")
        ):
            raise ValueError(f"{side}: identify target, version and impact on the estimate")
        fields = set(item) - {"target", "version", "impact"}
        if len(fields) != 1 or not fields <= {"receipt", "file", "restriction"}:
            raise ValueError(f"{side}: supply a fetch-source receipt, local file or explicit restriction")
        key = fields.pop()
        name = item[key]
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{side}: missing {key}")
        row = report[side] = dict(item)
        if key == "restriction":
            if name not in {"user_offline", "private_source", "network_policy"}:
                raise ValueError(f"{side}: missing local files or a failed search is not a restriction")
            row["status"] = "restricted_unverified"
            continue
        if key == "receipt":
            path = _file(root, name)
            record = json.loads(path.read_bytes())
            if not isinstance(record, dict) or record.pop("digest", None) != _digest(record):
                raise ValueError(f"{side}: invalid lookup receipt")
            if record.get("side") != side:
                raise ValueError(f"{side}: wrong lookup side")
            _check_url(record["url"])
            row["url"] = record["url"]
            if record.get("error"):
                row.update(status="fetch_failed", error=record["error"])
                continue
            name = (Path(name).parent / "source.py").as_posix()
            if not record.get("sha256") or record["sha256"] != facts["files"].get(name):
                raise ValueError(f"{side}: index the fetched file with extract-facts --source {name}")
        if name not in facts["request"]["sources"] or not name.endswith(".py"):
            raise ValueError(f"{side}: index implementation code with extract-facts --source {name}")
        row.update(status="indexed_unverified", file=name, sha256=facts["files"][name])
    return report
