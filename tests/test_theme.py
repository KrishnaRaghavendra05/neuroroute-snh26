"""Dashboard theme: inlined local assets follow file changes within one process (no restart needed)."""
import base64
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dashboard"))
import theme  # noqa: E402


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def test_changed_font_reaches_the_stylesheet_in_the_same_process(tmp_path, monkeypatch):
    font = tmp_path / "display.woff2"
    old, new = b"wOF2 first temporary font", b"wOF2 second temporary font, different bytes"
    font.write_bytes(old)
    os.utime(font, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))
    monkeypatch.setattr(theme, "DISPLAY_FONT", font)

    first = theme.css()
    assert _b64(old) in first

    font.write_bytes(new)
    os.utime(font, ns=(1_700_000_100_000_000_000, 1_700_000_100_000_000_000))
    second = theme.css()
    assert _b64(new) in second
    assert _b64(old) not in second


def test_stylesheet_is_reused_while_the_font_is_unchanged(tmp_path, monkeypatch):
    font = tmp_path / "display.woff2"
    font.write_bytes(b"wOF2 unchanged temporary font")
    monkeypatch.setattr(theme, "DISPLAY_FONT", font)
    assert theme.css() is theme.css()


def test_bundled_font_and_art_are_inlined():
    page = theme.css()
    assert '@font-face { font-family: "NR Display"; src: url("data:font/woff2;base64,' in page
    assert _b64(theme.DISPLAY_FONT.read_bytes()) in page
    assert theme._data_uri(theme.HERO_ART, "image/webp").startswith("data:image/webp;base64,")
