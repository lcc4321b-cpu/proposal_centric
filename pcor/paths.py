from __future__ import annotations

from pathlib import Path
import os


def repo_root() -> Path:
    """Return the repository root assuming pcor/ is at the repo root."""
    return Path(__file__).resolve().parents[1]


def resolve_path(path: str | Path, base: Path | None = None) -> Path:
    """Resolve a path with env/user expansion and an optional base for relatives."""
    p = path if isinstance(path, Path) else Path(os.path.expandvars(os.path.expanduser(str(path))))
    if p.is_absolute():
        return p
    base = base or repo_root()
    return (base / p).resolve(strict=False)
