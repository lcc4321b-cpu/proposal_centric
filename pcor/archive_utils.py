from __future__ import annotations

import gzip
import json
import os
import sqlite3
import tarfile
from functools import lru_cache
from pathlib import Path
from typing import Any


ARCHIVE_URI_PREFIX = "tar://"
_ARCHIVE_SUFFIXES = (".tgz", ".tar.gz", ".tar")
_MEMBER_INDEX_SCHEMA = """
CREATE TABLE IF NOT EXISTS members (
    member_path TEXT PRIMARY KEY,
    archive_path TEXT NOT NULL,
    member_size INTEGER NOT NULL DEFAULT 0,
    member_offset INTEGER,
    data_offset INTEGER
);
CREATE INDEX IF NOT EXISTS idx_members_archive_path ON members(archive_path);
"""


def expand_path(path: str | Path) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(str(path)))).resolve(strict=False)


def is_archive_file(path: str | Path) -> bool:
    text = str(path).lower()
    return any(text.endswith(suffix) for suffix in _ARCHIVE_SUFFIXES)


def normalize_member_path(member: str | Path) -> str:
    raw = str(member).replace("\\", "/").strip()
    while raw.startswith("./"):
        raw = raw[2:]
    return raw.lstrip("/")


def format_archive_uri(archive_path: str | Path, member: str | Path) -> str:
    archive = expand_path(archive_path)
    return f"{ARCHIVE_URI_PREFIX}{archive}::{normalize_member_path(member)}"


def parse_archive_uri(value: str | Path | None) -> tuple[Path, str] | None:
    if value is None:
        return None
    text = str(value)
    if not text.startswith(ARCHIVE_URI_PREFIX):
        return None
    payload = text[len(ARCHIVE_URI_PREFIX) :]
    if "::" not in payload:
        raise ValueError(f"Malformed archive URI: {value}")
    archive_raw, member_raw = payload.split("::", 1)
    return expand_path(archive_raw), normalize_member_path(member_raw)


@lru_cache(maxsize=8)
def _archive_members_cached(archive_path_str: str) -> dict[str, tarfile.TarInfo]:
    index: dict[str, tarfile.TarInfo] = {}
    with tarfile.open(archive_path_str, mode="r:*") as tf:
        for member in tf:
            if member.isfile():
                index[normalize_member_path(member.name)] = member
    return index


def archive_has_member(archive_path: str | Path, member: str | Path) -> bool:
    archive = str(expand_path(archive_path))
    normalized = normalize_member_path(member)
    return normalized in _archive_members_cached(archive)


def archive_contains_prefix(archive_path: str | Path, prefix: str | Path) -> bool:
    archive = str(expand_path(archive_path))
    normalized = normalize_member_path(prefix).rstrip("/")
    if not normalized:
        return False
    needle = f"{normalized}/"
    return any(member == normalized or member.startswith(needle) for member in _archive_members_cached(archive))


def init_member_index_db(index_path: str | Path) -> sqlite3.Connection:
    path = expand_path(index_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    _ensure_member_index_schema(conn)
    return conn


def _ensure_member_index_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(_MEMBER_INDEX_SCHEMA)
    columns = {row[1] for row in conn.execute("PRAGMA table_info(members)")}
    if "member_offset" not in columns:
        conn.execute("ALTER TABLE members ADD COLUMN member_offset INTEGER")
    if "data_offset" not in columns:
        conn.execute("ALTER TABLE members ADD COLUMN data_offset INTEGER")
    conn.commit()


def lookup_member_in_index(index_path: str | Path, member: str | Path) -> Path | None:
    path = expand_path(index_path)
    if not path.exists():
        return None
    normalized = normalize_member_path(member)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    try:
        _ensure_member_index_schema(conn)
        row = conn.execute(
            "SELECT archive_path FROM members WHERE member_path = ?",
            (normalized,),
        ).fetchone()
    finally:
        conn.close()
    if row is None:
        return None
    return expand_path(row["archive_path"])


def lookup_member_record_in_index(
    index_path: str | Path,
    member: str | Path,
    archive_path: str | Path | None = None,
) -> sqlite3.Row | None:
    path = expand_path(index_path)
    if not path.exists():
        return None
    normalized = normalize_member_path(member)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    try:
        _ensure_member_index_schema(conn)
        if archive_path is None:
            row = conn.execute(
                "SELECT archive_path, member_size, member_offset, data_offset FROM members WHERE member_path = ?",
                (normalized,),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT archive_path, member_size, member_offset, data_offset FROM members "
                "WHERE member_path = ? AND archive_path = ?",
                (normalized, str(expand_path(archive_path))),
            ).fetchone()
    finally:
        conn.close()
    return row


def _read_archive_stream_payload(archive_path: Path, data_offset: int, member_size: int) -> bytes:
    archive_path_str = str(archive_path)
    lowered = archive_path_str.lower()
    opener = gzip.open if lowered.endswith((".tgz", ".tar.gz")) else open
    with opener(archive_path_str, mode="rb") as stream:
        stream.seek(int(data_offset))
        return stream.read(int(member_size))


def _read_archive_bytes_via_index(
    archive_path: str | Path,
    member: str | Path,
    member_index_db: str | Path | None,
) -> bytes | None:
    if member_index_db is None:
        return None
    record = lookup_member_record_in_index(member_index_db, member, archive_path=archive_path)
    if record is None:
        return None
    data_offset = record["data_offset"]
    member_size = record["member_size"]
    if data_offset is None or member_size is None:
        return None
    payload = _read_archive_stream_payload(expand_path(archive_path), int(data_offset), int(member_size))
    if len(payload) != int(member_size):
        raise FileNotFoundError(
            f"Failed to read full archive member payload via index: {archive_path}::{normalize_member_path(member)}"
        )
    return payload


def read_archive_bytes(
    archive_path: str | Path,
    member: str | Path,
    member_index_db: str | Path | None = None,
) -> bytes:
    archive = str(expand_path(archive_path))
    normalized = normalize_member_path(member)
    payload = _read_archive_bytes_via_index(archive, normalized, member_index_db=member_index_db)
    if payload is not None:
        return payload
    members = _archive_members_cached(archive)
    info = members.get(normalized)
    if info is None:
        raise FileNotFoundError(f"Archive member not found: {archive}::{normalized}")
    with tarfile.open(archive, mode="r:*") as tf:
        extracted = tf.extractfile(info)
        if extracted is None:
            raise FileNotFoundError(f"Failed to extract archive member: {archive}::{normalized}")
        with extracted:
            return extracted.read()


def read_archive_json(archive_path: str | Path, member: str | Path) -> Any:
    return json.loads(read_archive_bytes(archive_path, member).decode("utf-8"))


def discover_archives(root: str | Path, extra_roots: list[str | Path] | None = None) -> list[Path]:
    candidates = [root, *(extra_roots or [])]
    found: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        base = expand_path(candidate)
        if base.is_file() and is_archive_file(base):
            resolved = base.resolve(strict=False)
            key = str(resolved)
            if key not in seen:
                seen.add(key)
                found.append(resolved)
            continue
        if not base.exists() or not base.is_dir():
            continue
        for child in sorted(base.iterdir()):
            if child.is_file() and is_archive_file(child):
                resolved = child.resolve(strict=False)
                key = str(resolved)
                if key in seen:
                    continue
                seen.add(key)
                found.append(resolved)
    return found


def locate_member(
    root: str | Path | None,
    member: str | Path,
    archives: list[str | Path] | None = None,
    allow_local: bool = True,
    member_index_db: str | Path | None = None,
) -> str | None:
    normalized = normalize_member_path(member)
    parsed = parse_archive_uri(normalized)
    if parsed is not None:
        archive_path, archive_member = parsed
        if archive_has_member(archive_path, archive_member):
            return format_archive_uri(archive_path, archive_member)
        return None

    if allow_local and root is not None:
        base = expand_path(root)
        if base.is_dir():
            candidate = (base / normalized).resolve(strict=False)
            if candidate.exists():
                return str(candidate)
        elif base.is_file() and is_archive_file(base) and archive_has_member(base, normalized):
            return format_archive_uri(base, normalized)

    if member_index_db is not None:
        archive_path = lookup_member_in_index(member_index_db, normalized)
        if archive_path is not None:
            return format_archive_uri(archive_path, normalized)

    for archive in archives or []:
        if archive_has_member(archive, normalized):
            return format_archive_uri(archive, normalized)
    return None
