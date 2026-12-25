"""CS skin quantitative forecasting toolkit."""

from pathlib import Path

__all__ = ["__version__"]


def _read_version() -> str:
    ver_file = Path(__file__).resolve().parents[2] / "VERSION"
    if ver_file.exists():
        text = ver_file.read_text(encoding="utf-8").strip()
        if text:
            return text
    return "1.0.0"


__version__ = _read_version()
