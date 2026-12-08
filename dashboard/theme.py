"""Shared look for the dashboard pages: tokens, CSS, top navigation, page headers and the home hero.

Everything is local: the display face (a Latin subset of Inter Black, SIL OFL; see assets/fonts/OFL.txt)
and the hero artwork (assets/hero_neural_route.webp, a supplied image of a lit route) are inlined as
data URIs, so nothing is fetched from the network. Styling targets Streamlit's data-testid attributes, the
st-key-<key> classes of keyed containers, and this module's own nr-* classes, never generated class names.
Every dynamic string placed in HTML here goes through esc().
"""
from __future__ import annotations

import base64
import html
from functools import lru_cache
from pathlib import Path

import streamlit as st

ASSETS = Path(__file__).resolve().parent / "assets"
HERO_ART = ASSETS / "hero_neural_route.webp"
DISPLAY_FONT = ASSETS / "fonts" / "Inter-Black-subset.woff2"

BG, SURFACE, SURFACE_2 = "#19191B", "#212125", "#2A2A30"
TEXT, MUTED, LINE = "#F4EFEA", "#B4ADA6", "rgba(244, 239, 234, 0.12)"
PINK, GOOD, WARN = "#FF408C", "#5FE3A8", "#FFB547"

# (label, relative href, key). Relative links keep working under any base path; "./" is the app root.
PAGES = [
    ("Home", "./", "home"),
    ("Playground", "Playground", "playground"),
    ("Performance", "Performance", "performance"),
    ("How It Works", "How_it_works", "how"),
]
# Earlier page keys (their URLs still work as aliases) and the destination each now belongs to.
ALIASES = {"benchmark": "performance", "runs": "performance", "policy": "performance", "reliability": "performance",
           "explore": "playground", "live": "playground", "tour": "home"}


def esc(v) -> str:
    return html.escape("" if v is None else str(v), quote=True)


def _data_uri(path: Path, mime: str) -> str:
    """The asset inlined as a data URI (no extra request, works offline); re-read when the file changes."""
    return _encoded(path, mime, path.stat().st_mtime_ns) if path.is_file() else ""


@lru_cache(maxsize=8)
def _encoded(path: Path, mime: str, _mtime: int) -> str:
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


# Original monogram: an N drawn as a route, ending in a node. Inlined as an <img> data URI because st.html
# sanitizes inline <svg>.
_MONO_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
    '<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">'
    '<stop offset="0" stop-color="#FF9BC8"/><stop offset="1" stop-color="#FF2E7E"/></linearGradient></defs>'
    '<path d="M7 25.5V7.5l18 17.5V7" fill="none" stroke="url(#g)" stroke-width="5" '
    'stroke-linecap="round" stroke-linejoin="round"/><circle cx="25" cy="7" r="3.4" fill="#FFF3F8"/></svg>'
)
MONOGRAM = (f'<img class="nr-mono" src="data:image/svg+xml;base64,{base64.b64encode(_MONO_SVG.encode()).decode()}" '
            'width="30" height="30" alt="" aria-hidden="true">')


def css() -> str:
    """The page-wide stylesheet. Cached per embedded font, so a changed font file reaches the next render."""
    return _css(_data_uri(DISPLAY_FONT, "font/woff2"))


@lru_cache(maxsize=4)
def _css(font: str) -> str:
    face = (f'@font-face {{ font-family: "NR Display"; src: url("{font}") format("woff2"); font-weight: 900; '
            f'font-style: normal; font-display: swap; }}') if font else ""
    return f"""<style>
{face}
:root {{
  --nr-bg: {BG}; --nr-surface: {SURFACE}; --nr-surface-2: {SURFACE_2};
  --nr-text: {TEXT}; --nr-muted: {MUTED}; --nr-line: {LINE};
  --nr-pink: {PINK}; --nr-pink-soft: rgba(255, 64, 140, 0.13); --nr-good: {GOOD}; --nr-warn: {WARN};
  --nr-pad: clamp(18px, 5vw, 84px);
  --nr-display: "NR Display", "Archivo Black", "Arial Black", "Segoe UI Black", "Helvetica Neue", system-ui, sans-serif;
}}
[data-testid="stApp"] {{ background: var(--nr-bg); color: var(--nr-text); }}
[data-testid="stHeader"] {{ background: transparent; pointer-events: none; }}
[data-testid="stHeader"] [data-testid="stToolbar"] {{ pointer-events: auto; }}
[data-testid="stDecoration"] {{ display: none; }}
[data-testid="stMainBlockContainer"] {{ padding: 0 var(--nr-pad) 72px; max-width: none; }}
[data-testid="stMain"] {{ overflow-x: hidden; }}

/* headings and text */
[data-testid="stHeading"] h1, [data-testid="stHeading"] h2, [data-testid="stHeading"] h3 {{
  font-family: var(--nr-display); font-weight: 900; letter-spacing: -0.02em; color: var(--nr-text); }}
[data-testid="stHeading"] h2 {{ font-size: clamp(24px, 2.4vw, 32px); padding-top: 1.6rem; }}
[data-testid="stHeading"] h3 {{ font-size: clamp(19px, 1.7vw, 23px); }}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {{ color: var(--nr-muted); }}
[data-testid="stMarkdownContainer"] code {{ color: #FFC2DA; background: rgba(255, 64, 140, 0.10); }}

/* surfaces */
[data-testid="stTable"] table {{ background: var(--nr-surface); font-variant-numeric: tabular-nums; }}
[data-testid="stTable"] th {{ color: var(--nr-muted); font-weight: 600; background: #1E1E22; }}
[data-testid="stTable"] {{ overflow-x: auto; }}
[data-testid="stMetric"] {{ background: var(--nr-surface); border: 1px solid var(--nr-line); border-radius: 6px;
  padding: 16px 18px; height: 100%; }}
[data-testid="stMetricValue"] {{ font-variant-numeric: tabular-nums; }}
[data-testid="stMetricDelta"] {{ height: auto; max-width: 100%; }}
[data-testid="stMetricDelta"] div, [data-testid="stMetricDelta"] p {{ white-space: normal !important; overflow: visible !important; text-overflow: clip !important; }}
[data-testid="stAlert"] {{ border-radius: 6px; }}
[data-testid="stCode"] pre {{ border: 1px solid var(--nr-line); }}
[data-testid="stExpander"] details {{ border-color: var(--nr-line); }}

/* focus: always visible, never colour-only */
a:focus-visible, button:focus-visible, [role="radio"]:focus-visible, input:focus-visible, textarea:focus-visible {{
  outline: 3px solid var(--nr-pink) !important; outline-offset: 3px; }}

/* top navigation */
.nr-top {{ display: flex; align-items: center; justify-content: space-between; gap: 18px 28px; flex-wrap: wrap;
  padding: 22px 52px 0 0; min-height: 64px; position: relative; z-index: 3; }}
.nr-brand {{ display: inline-flex; align-items: center; gap: 10px; color: var(--nr-text) !important;
  text-decoration: none !important; font-family: var(--nr-display); font-size: 17px; letter-spacing: -0.01em; }}
.nr-links {{ display: flex; gap: clamp(16px, 2.6vw, 38px); align-items: center; padding: 6px 20px 6px 26px;
  border-radius: 999px; background: rgba(20, 20, 22, 0.62); -webkit-backdrop-filter: blur(10px); backdrop-filter: blur(10px);
  border: 1px solid rgba(244, 239, 234, 0.08); }}
.nr-link {{ color: var(--nr-muted) !important; text-decoration: none !important; font-size: 15px; font-weight: 500;
  position: relative; padding: 6px 0; white-space: nowrap; }}
.nr-link:visited {{ color: var(--nr-muted) !important; }}
.nr-link:hover, .nr-link:visited:hover {{ color: var(--nr-text) !important; }}
.nr-link[aria-current="page"]:visited {{ color: var(--nr-text) !important; }}
.nr-link[aria-current="page"] {{ color: var(--nr-text) !important; font-weight: 700; }}
.nr-link[aria-current="page"]::before {{ content: ""; position: absolute; left: -13px; top: 50%; width: 6px; height: 6px;
  margin-top: -3px; border-radius: 50%; background: var(--nr-pink); }}
.nr-link[aria-current="page"]::after {{ content: ""; position: absolute; left: 0; right: 0; bottom: 0; height: 2px;
  background: var(--nr-pink); }}

/* compact page header */
.nr-pagehead {{ padding: 26px 0 6px; }}
.nr-kicker {{ display: inline-block; color: var(--nr-text); font-size: 14px; letter-spacing: 0.04em; margin: 0 0 14px;
  padding-bottom: 8px; border-bottom: 2px solid var(--nr-pink); }}
.nr-pagetitle {{ font-family: var(--nr-display); font-weight: 900; font-size: clamp(34px, 5vw, 64px); line-height: 0.95;
  letter-spacing: -0.035em; margin: 0; color: #FBF7F2; }}
.nr-lead {{ color: #E4DDD6; max-width: 70ch; font-size: 17px; line-height: 1.5; margin: 14px 0 0; }}

/* hero */
.nr-hero {{ position: relative; isolation: isolate; overflow: hidden; background: var(--nr-bg); display: flex; flex-direction: column;
  margin: 0 calc(-1 * var(--nr-pad)); padding: 0 var(--nr-pad); min-height: clamp(440px, 58vh, 520px); }}
.nr-hero-art {{ position: absolute; z-index: -1; top: 2%; right: 0; width: 63%; height: 104%; max-width: none;
  object-fit: cover; object-position: 50% 50%; pointer-events: none; user-select: none; mix-blend-mode: lighten;
  -webkit-mask-image: linear-gradient(90deg, transparent 0, #000 22%), linear-gradient(180deg, #000 82%, transparent 100%);
  -webkit-mask-composite: source-in;
  mask-image: linear-gradient(90deg, transparent 0, #000 22%), linear-gradient(180deg, #000 82%, transparent 100%);
  mask-composite: intersect; }}
.nr-hero-copy {{ margin: auto 0; padding: 26px 0 44px; position: relative; }}
.nr-wordmark {{ font-family: var(--nr-display); font-weight: 900; font-size: clamp(40px, 11.6vw, 170px); line-height: 0.86;
  letter-spacing: -0.05em; margin: 0 0 0 -0.04em; padding: 0; color: #FBF7F2; white-space: nowrap;
  text-shadow: 0 4px 40px rgba(10, 6, 12, 0.45); }}
.nr-tagline {{ max-width: 36ch; font-size: clamp(17px, 1.45vw, 21px); color: #ECE5DE; margin: 22px 0 28px; line-height: 1.45; }}
.nr-actions {{ display: flex; flex-wrap: wrap; align-items: center; gap: 14px 28px; }}
.nr-cta {{ display: inline-flex; align-items: stretch; border: 1.5px solid var(--nr-pink); border-radius: 2px; overflow: hidden;
  text-decoration: none !important; box-shadow: 0 10px 40px rgba(255, 64, 140, 0.18); }}
.nr-cta-label {{ background: rgba(20, 20, 22, 0.88); color: var(--nr-text); padding: 14px 22px; font-weight: 700; font-size: 16px; }}
.nr-cta-arrow {{ background: var(--nr-pink); color: #19191B; display: flex; align-items: center; padding: 0 18px;
  font-size: 21px; font-weight: 800; }}
.nr-cta:hover .nr-cta-arrow {{ background: #FF6AA6; }}
.nr-quiet {{ color: var(--nr-text) !important; font-weight: 600; text-decoration: none !important;
  border-bottom: 1px solid rgba(244, 239, 234, 0.4); padding-bottom: 2px; }}
.nr-quiet:hover {{ border-bottom-color: var(--nr-pink); }}

/* evidence cards (home strip and Policy progression) */
.nr-section-title {{ font-family: var(--nr-display); font-size: clamp(22px, 2.2vw, 30px); letter-spacing: -0.02em;
  margin: 8px 0 6px; color: var(--nr-text); }}
.nr-sub {{ color: var(--nr-muted); margin: 0 0 16px; font-size: 15px; }}
.nr-steps {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; }}
.nr-step {{ background: var(--nr-surface); border: 1px solid var(--nr-line); border-radius: 8px; padding: 16px 18px 14px;
  position: relative; min-width: 0; }}
.nr-step.is-final {{ border-color: rgba(255, 64, 140, 0.65); box-shadow: inset 0 0 0 1px rgba(255, 64, 140, 0.25); }}
.nr-step-n {{ color: var(--nr-muted); font-size: 13px; letter-spacing: 0.06em; text-transform: uppercase; }}
.nr-step-name {{ color: var(--nr-text); font-weight: 700; font-size: 16px; margin: 4px 0 10px; min-height: 2.6em; }}
.nr-step-score {{ font-family: var(--nr-display); font-size: clamp(38px, 4.2vw, 56px); line-height: 1; letter-spacing: -0.03em; }}
.nr-step-score small {{ font-size: 0.42em; color: var(--nr-muted); letter-spacing: 0; font-family: "Source Sans", "Source Sans Pro", system-ui, sans-serif; font-weight: 600; }}
.nr-step-delta {{ display: inline-block; margin-left: 10px; font-size: 13px; font-weight: 700; padding: 3px 9px; border-radius: 999px;
  vertical-align: middle; font-family: "Source Sans", "Source Sans Pro", system-ui, sans-serif; letter-spacing: 0; }}
.nr-up {{ color: #0F2A1E; background: var(--nr-good); }}
.nr-flat {{ color: var(--nr-text); background: var(--nr-surface-2); }}
.nr-down {{ color: #2A1600; background: var(--nr-warn); }}
.nr-step-meta {{ color: var(--nr-muted); font-size: 14px; margin-top: 10px; line-height: 1.5; font-variant-numeric: tabular-nums; }}
.nr-step-meta b {{ color: var(--nr-text); font-weight: 600; }}
.nr-tag {{ display: inline-block; font-size: 12px; font-weight: 700; letter-spacing: 0.05em; text-transform: uppercase;
  color: var(--nr-pink); border: 1px solid rgba(255, 64, 140, 0.55); border-radius: 999px; padding: 2px 9px; }}
.nr-verdicts {{ display: grid; grid-template-columns: 1.3fr 1fr 1fr; gap: 14px; margin: 6px 0 4px; }}
.nr-verdict {{ background: var(--nr-surface); border: 1px solid var(--nr-line); border-left: 4px solid var(--nr-line);
  border-radius: 6px; padding: 14px 16px; min-width: 0; }}
.nr-verdict.good {{ border-left-color: var(--nr-good); }}
.nr-verdict.tradeoff {{ border-left-color: var(--nr-warn); }}
.nr-verdict.bad {{ border-left-color: #FF6B6B; }}
.nr-verdict-k {{ color: var(--nr-muted); font-size: 13px; letter-spacing: 0.05em; text-transform: uppercase; }}
.nr-verdict-v {{ color: var(--nr-text); font-weight: 700; font-size: 18px; margin-top: 4px; }}
.nr-verdict.primary .nr-verdict-v {{ font-family: var(--nr-display); font-weight: 900; font-size: clamp(26px, 2.6vw, 34px); }}
.nr-verdict-s {{ color: var(--nr-muted); font-size: 14px; margin-top: 4px; }}
.nr-versus {{ display: grid; grid-template-columns: 1fr auto 1fr; gap: 12px; align-items: stretch; margin: 4px 0 14px; }}
.nr-side {{ background: var(--nr-surface); border: 1px solid var(--nr-line); border-radius: 6px; padding: 12px 16px; min-width: 0; }}
.nr-side.is-adaptive {{ border-color: rgba(255, 64, 140, 0.6); }}
.nr-side-k {{ font-size: 12px; letter-spacing: 0.06em; text-transform: uppercase; color: var(--nr-muted); }}
.nr-side-v {{ font-weight: 700; color: var(--nr-text); margin-top: 3px; overflow-wrap: anywhere; }}
.nr-vs {{ align-self: center; font-family: var(--nr-display); color: var(--nr-pink); font-size: 18px; }}
.nr-link-more {{ color: var(--nr-text) !important; font-weight: 700; text-decoration: none !important; border-bottom: 2px solid var(--nr-pink); }}

/* model-call sequence */
.nr-seq {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px 6px; margin: 4px 0 10px; }}
.nr-call {{ background: var(--nr-surface-2); border: 1px solid var(--nr-line); border-radius: 6px; padding: 7px 10px; min-width: 0; }}
.nr-call-t {{ font-weight: 800; color: var(--nr-text); font-size: 14px; }}
.nr-call-m {{ color: var(--nr-muted); font-size: 12.5px; overflow-wrap: anywhere; }}
.nr-call-f {{ font-size: 12.5px; font-weight: 700; }}
.nr-call-f.cut {{ color: var(--nr-warn); }}
.nr-call-f.ok {{ color: var(--nr-good); }}
.nr-hop {{ font-size: 12.5px; font-weight: 700; padding: 3px 8px; border-radius: 999px; white-space: nowrap; }}
.nr-hop.retry {{ color: #CFE9FF; background: rgba(90, 170, 255, 0.16); border: 1px dashed rgba(140, 200, 255, 0.6); }}
.nr-hop.escalate {{ color: #FFD7E7; background: var(--nr-pink-soft); border: 1px solid rgba(255, 64, 140, 0.7); }}
.nr-hop.other {{ color: var(--nr-text); background: var(--nr-surface-2); border: 1px solid var(--nr-line); }}

/* example picker: keyed containers */
[class*="st-key-pp_ex_"] {{ background: var(--nr-surface); border-radius: 8px; }}
[class*="st-key-pp_ex_"][class*="_on"] {{ box-shadow: inset 0 0 0 2px var(--nr-pink); }}
.nr-ex-k {{ font-size: 12px; font-weight: 800; letter-spacing: 0.08em; text-transform: uppercase; color: var(--nr-pink); }}
.nr-ex-id {{ font-family: var(--nr-display); font-size: 19px; color: var(--nr-text); margin: 4px 0 2px; overflow-wrap: anywhere; }}
.nr-ex-d {{ color: var(--nr-muted); font-size: 14px; line-height: 1.4; min-height: 2.8em; }}
.st-key-pp_tiles [data-testid="stColumn"]:first-child [data-testid="stMetricValue"] {{ font-size: 3rem; }}

/* pathway pages: provenance line, outcome card, compact metric strip, scenario picker */
.nr-prov {{ display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 10px; color: var(--nr-muted); font-size: 14px;
  margin: 4px 0 12px; line-height: 1.5; }}
.nr-prov span {{ display: inline-flex; align-items: center; gap: 7px; font-size: 12px; font-weight: 800; letter-spacing: .07em;
  text-transform: uppercase; padding: 3px 10px; border-radius: 999px; border: 1px solid var(--nr-line); white-space: nowrap; }}
.nr-prov span::before {{ content: ""; width: 7px; height: 7px; border-radius: 50%; background: currentColor; }}
.nr-prov.offline_fixture span {{ color: #CDB8FF; border-color: rgba(169, 139, 255, .45); }}
.nr-prov.recorded_live span {{ color: #9FD0FF; border-color: rgba(90, 176, 255, .45); }}
.nr-prov.new_live span {{ color: #FFB3D1; border-color: rgba(255, 64, 140, .55); }}
.nr-outcome {{ border-radius: 12px; padding: 16px 20px; margin: 6px 0 14px; background: var(--nr-surface);
  border: 1px solid var(--nr-line); border-left: 4px solid var(--nr-line); }}
.nr-outcome.released {{ border-left-color: var(--nr-good); }}
.nr-outcome.clarification, .nr-outcome.withheld {{ border-left-color: var(--nr-warn); }}
.nr-outcome.failed {{ border-left-color: #FF6B6B; }}
.nr-outcome-k {{ font-size: 12px; font-weight: 800; letter-spacing: .07em; text-transform: uppercase; color: var(--nr-muted); margin: 0 0 6px; }}
.nr-outcome.released .nr-outcome-k {{ color: var(--nr-good); }}
.nr-outcome.clarification .nr-outcome-k, .nr-outcome.withheld .nr-outcome-k {{ color: var(--nr-warn); }}
.nr-outcome.failed .nr-outcome-k {{ color: #FF8A8A; }}
.nr-outcome-v {{ font-size: clamp(17px, 1.5vw, 20px); font-weight: 600; color: var(--nr-text); margin: 0; white-space: pre-wrap;
  overflow-wrap: anywhere; line-height: 1.45; }}
.nr-outcome-s {{ color: var(--nr-muted); font-size: 14px; margin: 8px 0 0; overflow-wrap: anywhere; }}
.nr-mstrip {{ display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 1px; background: var(--nr-line);
  border: 1px solid var(--nr-line); border-radius: 12px; overflow: hidden; margin: 0 0 18px; }}
.nr-mprimary .nr-mstrip {{ grid-template-columns: repeat(3, minmax(0, 1fr)) !important; }}
.nr-mdetail .nr-mstrip {{ background: var(--nr-surface); margin: 0; }}
.nr-mdetail .nr-m {{ box-shadow: 0 0 0 1px var(--nr-line); }}
.nr-m {{ background: var(--nr-surface); padding: 11px 14px 10px; display: flex; flex-direction: column; min-width: 0; }}
.nr-m-k {{ font-size: 11.5px; font-weight: 700; letter-spacing: .06em; text-transform: uppercase; color: var(--nr-muted); }}
.nr-m-v {{ font-size: 19px; font-weight: 700; color: var(--nr-text); margin: 3px 0 1px; overflow-wrap: anywhere;
  font-variant-numeric: tabular-nums; line-height: 1.25; }}
.nr-m-n {{ font-size: 12px; color: var(--nr-muted); overflow-wrap: anywhere; }}
.nr-scn {{ background: var(--nr-surface); border: 1px solid var(--nr-line); border-radius: 12px; padding: 14px 18px; margin: 4px 0 14px; }}
.nr-scn-t {{ font-family: var(--nr-display); font-size: clamp(20px, 2vw, 26px); letter-spacing: -.02em; margin: 0 0 4px; color: var(--nr-text); }}
.nr-scn-b {{ color: #E4DDD6; margin: 0 0 8px; font-size: 15px; }}
.nr-scn-q {{ margin: 0; color: var(--nr-text); font-size: 15px; overflow-wrap: anywhere; }}
.nr-scn-q b {{ color: var(--nr-muted); font-weight: 600; }}
.nr-scn-p {{ margin: 6px 0 0; color: var(--nr-muted); font-size: 13px; }}
.nr-h2 {{ font-family: var(--nr-display); font-size: clamp(20px, 1.9vw, 25px); letter-spacing: -.02em; margin: 22px 0 8px;
  color: var(--nr-text); }}
.nr-loading {{ display: flex; align-items: center; gap: 12px; padding: 14px 18px; border-radius: 12px; background: var(--nr-surface);
  border: 1px solid rgba(255, 64, 140, .35); color: var(--nr-text); margin: 6px 0 14px; }}
.nr-loading i {{ width: 10px; height: 10px; border-radius: 50%; background: var(--nr-pink); flex: none;
  animation: nr-breathe 1.4s ease-in-out infinite; }}
@keyframes nr-breathe {{ 50% {{ opacity: .25; transform: scale(.7); }} }}
@media (prefers-reduced-motion: reduce) {{ .nr-loading i {{ animation: none; }} }}

/* live ask: input modes, attachment card, measurement card */
.nr-cap {{ color: var(--nr-muted); font-size: 14.5px; line-height: 1.5; margin: 2px 0 10px; max-width: 72ch; }}
.nr-att {{ background: var(--nr-surface); border: 1px solid var(--nr-line); border-left: 4px solid var(--nr-good);
  border-radius: 12px; padding: 12px 16px; margin: 0 0 10px; }}
.nr-att.bad {{ border-left-color: #FF6B6B; }}
.nr-att-k {{ font-size: 12px; font-weight: 800; letter-spacing: .07em; text-transform: uppercase; color: var(--nr-good); margin: 0 0 6px; }}
.nr-att.bad .nr-att-k {{ color: #FF8A8A; }}
.nr-att dl, .nr-meas-rows {{ display: grid; grid-template-columns: max-content minmax(0, 1fr); gap: 4px 14px; margin: 0; font-size: 14px; }}
.nr-att dt, .nr-meas-rows dt {{ color: var(--nr-muted); }}
.nr-att dd, .nr-meas-rows dd {{ margin: 0; color: var(--nr-text); overflow-wrap: anywhere; font-variant-numeric: tabular-nums; }}
.nr-meas {{ background: var(--nr-surface); border: 1px solid var(--nr-line); border-radius: 12px; padding: 16px 20px; margin: 0 0 16px; }}
.nr-meas.nr-meas-bad {{ border-color: #FF6B6B; }}
.nr-meas-k {{ font-size: 12px; font-weight: 800; letter-spacing: .07em; text-transform: uppercase; color: #9FD0FF; margin: 0 0 4px; }}
.nr-meas-v {{ font-size: clamp(17px, 1.5vw, 20px); font-weight: 700; color: var(--nr-text); margin: 0 0 12px; }}
.nr-mbars {{ display: grid; gap: 8px; margin: 0 0 8px; }}
.nr-mb {{ display: grid; grid-template-columns: 96px minmax(0, 1fr) minmax(110px, max-content); gap: 12px; align-items: center; font-size: 14px; }}
.nr-mb-l {{ color: var(--nr-muted); }}
.nr-mb-t {{ position: relative; height: 14px; background: #18181B; border: 1px solid var(--nr-line); border-radius: 999px; overflow: hidden; }}
.nr-mb-t i {{ position: absolute; inset: 0 auto 0 0; border-radius: 999px; }}
.nr-mb-v {{ color: var(--nr-text); font-weight: 700; font-variant-numeric: tabular-nums; text-align: right; }}
.nr-meas-n, .nr-meas-src {{ color: var(--nr-muted); font-size: 13px; margin: 6px 0 10px; }}
.nr-meas-src {{ margin: 10px 0 0; }}
@media (max-width: 640px) {{
  .nr-mb {{ grid-template-columns: 72px minmax(0, 1fr); }}
  .nr-mb-v {{ grid-column: 1 / -1; text-align: left; }}
  .nr-att dl, .nr-meas-rows {{ grid-template-columns: minmax(0, 1fr); gap: 0; }}
  .nr-att dd, .nr-meas-rows dd {{ margin: 0 0 6px; }}
}}

/* reliability study: two separate studies, comparison rows, limitations */
.nr-study {{ display: flex; gap: 18px; align-items: flex-start; margin: 34px 0 14px; padding-top: 24px;
  border-top: 1px solid var(--nr-line); }}
.nr-study-n {{ font-family: var(--nr-display); font-size: clamp(40px, 4vw, 56px); line-height: .86; color: transparent;
  -webkit-text-stroke: 1.2px rgba(255, 64, 140, .75); flex: none; }}
.nr-study-t {{ font-family: var(--nr-display); font-size: clamp(22px, 2.2vw, 30px); letter-spacing: -.02em; margin: 0 0 6px;
  color: var(--nr-text); line-height: 1.1; }}
.nr-study-s {{ color: var(--nr-muted); margin: 0; font-size: 14.5px; line-height: 1.5; max-width: 80ch; }}
.nr-chips {{ display: flex; flex-wrap: wrap; gap: 6px; margin: 10px 0 0; }}
.nr-chip {{ font-size: 12px; font-weight: 700; padding: 3px 10px; border-radius: 999px; color: #E4DDD6;
  background: rgba(244, 239, 234, .06); white-space: nowrap; }}
.nr-legend2 {{ display: flex; gap: 18px; flex-wrap: wrap; font-size: 13px; color: var(--nr-muted); margin: 4px 0 6px; }}
.nr-legend2 i {{ display: inline-block; width: 22px; height: 8px; border-radius: 4px; margin-right: 7px; vertical-align: middle; }}
.nr-cmp {{ background: var(--nr-surface); border-radius: 14px; padding: 4px 20px; margin: 6px 0 14px; }}
.nr-cmp-row {{ display: grid; grid-template-columns: minmax(190px, 1fr) minmax(240px, 1.9fr) minmax(130px, auto);
  gap: 8px 22px; align-items: center; padding: 13px 0; border-bottom: 1px solid var(--nr-line); }}
.nr-cmp-row:last-child {{ border-bottom: 0; }}
.nr-cmp-k {{ color: var(--nr-text); font-weight: 650; font-size: 15px; line-height: 1.3; }}
.nr-cmp-k small {{ display: block; color: var(--nr-muted); font-weight: 400; font-size: 12.5px; margin-top: 2px; }}
.nr-bars {{ display: grid; gap: 7px; }}
.nr-bar {{ display: grid; grid-template-columns: 78px minmax(0, 1fr) 92px; align-items: center; gap: 10px; font-size: 12.5px;
  color: var(--nr-muted); }}
.nr-bar b {{ color: var(--nr-text); font-weight: 700; text-align: right; font-variant-numeric: tabular-nums; font-size: 14px; }}
.nr-track {{ height: 10px; border-radius: 6px; background: rgba(244, 239, 234, .07); overflow: hidden; }}
.nr-fill {{ height: 100%; border-radius: 6px; min-width: 2px; }}
.nr-fill.optimized, .nr-legend2 i.optimized {{ background: linear-gradient(90deg, #7A5CFF, #B39BFF); }}
.nr-fill.reliable, .nr-legend2 i.reliable {{ background: linear-gradient(90deg, #FF408C, #FF9BC8); }}
.nr-fill.adaptive, .nr-legend2 i.adaptive {{ background: linear-gradient(90deg, #FF408C, #FF9BC8); }}
.nr-fill.always_large, .nr-legend2 i.always_large {{ background: linear-gradient(90deg, #5A6273, #8C95A8); }}
.nr-delta {{ justify-self: start; font-size: 12.5px; font-weight: 700; padding: 4px 10px; border-radius: 8px; line-height: 1.3;
  background: rgba(244, 239, 234, .06); color: #E4DDD6; }}
.nr-delta.better {{ color: var(--nr-good); background: rgba(95, 227, 168, .1); }}
.nr-delta.worse {{ color: var(--nr-warn); background: rgba(255, 181, 71, .12); }}
.nr-sig {{ display: grid; grid-template-columns: auto 1fr; gap: 6px 18px; align-items: baseline; background: var(--nr-surface);
  border-radius: 14px; padding: 16px 20px; margin: 0 0 14px; border-left: 4px solid var(--nr-warn); }}
.nr-sig-h {{ font-family: var(--nr-display); font-size: 19px; color: var(--nr-text); margin: 0; }}
.nr-sig p {{ margin: 0; color: #E4DDD6; font-size: 14px; line-height: 1.5; }}
.nr-lim {{ background: var(--nr-surface); border-radius: 14px; padding: 16px 22px 8px; margin: 0 0 14px; }}
.nr-lim h3 {{ font-size: 12px; font-weight: 800; letter-spacing: .08em; text-transform: uppercase; color: var(--nr-warn); margin: 0 0 8px; }}
.nr-lim ul {{ margin: 0; padding-left: 18px; }}
.nr-lim li {{ color: #E4DDD6; font-size: 14.5px; line-height: 1.5; margin: 0 0 8px; }}
.nr-lim li b {{ color: var(--nr-text); }}
.nr-dtab {{ width: 100%; border-collapse: collapse; font-size: 14px; background: var(--nr-surface); border-radius: 14px; overflow: hidden; }}
.nr-dtab th {{ text-align: left; font-size: 11.5px; font-weight: 700; letter-spacing: .06em; text-transform: uppercase;
  color: var(--nr-muted); padding: 11px 14px; border-bottom: 1px solid var(--nr-line); }}
.nr-dtab td {{ padding: 10px 14px; border-bottom: 1px solid var(--nr-line); color: #E4DDD6; font-variant-numeric: tabular-nums; }}
.nr-dtab tr:last-child td {{ border-bottom: 0; }}
.nr-dtab td:first-child {{ color: var(--nr-text); font-weight: 600; }}
.nr-scroll {{ overflow-x: auto; margin: 0 0 14px; border-radius: 14px; }}
.nr-link2 {{ color: #FF9BC8; text-decoration: none; font-weight: 700; border-bottom: 1px solid rgba(255, 155, 200, .4); }}
.nr-link2:hover {{ color: #fff; }}
@media (max-width: 720px) {{
  .nr-cmp {{ padding: 2px 14px; }}
  .nr-cmp-row {{ grid-template-columns: 1fr; gap: 8px; }}
  .nr-bar {{ grid-template-columns: 70px minmax(0, 1fr) 80px; }}
  .nr-sig {{ grid-template-columns: 1fr; }}
  .nr-study {{ gap: 12px; }}
}}

/* redesign: tagline pair, highlights, playground, guided demo, how it works */
.nr-tagline-lead {{ font-size: clamp(20px, 1.9vw, 27px); font-weight: 700; color: #FBF7F2; margin: 22px 0 8px; max-width: 30ch;
  line-height: 1.3; }}
.nr-tagline-sub {{ margin: 0 0 30px; }}
.nr-tour {{ color: #FF9BC8 !important; border-bottom-color: rgba(255, 155, 200, .45); }}
.nr-hl {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 0; margin: 8px 0 10px;
  border-top: 1px solid var(--nr-line); border-bottom: 1px solid var(--nr-line); }}
.nr-hl-i {{ padding: 26px 26px 24px 0; min-width: 0; }}
.nr-hl-i + .nr-hl-i {{ padding-left: 26px; border-left: 1px solid var(--nr-line); }}
.nr-hl-v {{ font-family: var(--nr-display); font-size: clamp(40px, 4.6vw, 66px); line-height: .95; letter-spacing: -.035em;
  color: #FBF7F2; }}
.nr-hl-v em {{ font-style: normal; color: var(--nr-pink); }}
.nr-hl-k {{ color: #E4DDD6; font-size: 15.5px; margin: 10px 0 0; line-height: 1.4; }}
.nr-hl-foot {{ color: var(--nr-muted); font-size: 14px; margin: 10px 0 0; line-height: 1.5; }}
.nr-welcome {{ padding: 30px 0 4px; max-width: 760px; }}
.nr-welcome h1 {{ font-family: var(--nr-display); font-weight: 900; font-size: clamp(30px, 3.6vw, 46px); letter-spacing: -.03em;
  line-height: 1.02; margin: 0 0 10px; color: #FBF7F2; }}
.nr-welcome p {{ color: #E4DDD6; font-size: 16.5px; margin: 0; line-height: 1.5; }}
.nr-status {{ display: inline-flex; align-items: center; gap: 8px; font-size: 13.5px; color: var(--nr-muted); margin: 10px 0 0; }}
.nr-status i {{ width: 8px; height: 8px; border-radius: 50%; background: var(--nr-muted); }}
.nr-status.up i {{ background: var(--nr-good); }}
.nr-status.down i {{ background: var(--nr-warn); }}
.nr-route {{ color: #E4DDD6; font-size: 15.5px; line-height: 1.55; margin: 2px 0 16px; max-width: 90ch; }}
.nr-route b {{ color: var(--nr-text); }}
.nr-tourbar {{ display: flex; align-items: center; gap: 10px; margin: 26px 0 10px; }}
.nr-tourbar span {{ height: 4px; flex: 1; border-radius: 4px; background: rgba(244, 239, 234, .1); }}
.nr-tourbar span.on {{ background: var(--nr-pink); }}
.nr-tour-k {{ font-size: 12.5px; font-weight: 800; letter-spacing: .08em; text-transform: uppercase; color: var(--nr-pink); margin: 0 0 6px; }}
.nr-tour-t {{ font-family: var(--nr-display); font-size: clamp(26px, 3vw, 40px); letter-spacing: -.03em; line-height: 1.05; margin: 0 0 10px;
  color: #FBF7F2; }}
.nr-tour-why {{ font-size: 17px; color: #E4DDD6; line-height: 1.5; margin: 0 0 14px; max-width: 70ch; }}
.nr-flow {{ display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 10px; margin: 18px 0 8px; padding: 0 !important; list-style: none; counter-reset: st; }}
.nr-flow-s::marker {{ content: ""; }}
.nr-flow-s {{ position: relative; background: var(--nr-surface); border-radius: 12px; padding: 16px 16px 18px; min-width: 0;
  border-top: 3px solid var(--nr-pink); }}
.nr-flow-s::before {{ counter-increment: st; content: counter(st, decimal-leading-zero); display: block; color: var(--nr-muted);
  font-size: 12px; font-weight: 800; letter-spacing: .08em; margin: 0 0 8px; }}
.nr-flow-t {{ font-weight: 800; color: var(--nr-text); font-size: 15.5px; line-height: 1.25; margin: 0 0 6px; }}
.nr-flow-d {{ color: var(--nr-muted); font-size: 13.5px; line-height: 1.45; margin: 0; }}
.nr-qa {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px 34px; margin: 8px 0 10px; }}
.nr-qa h3 {{ font-size: 16px; font-weight: 800; color: var(--nr-text); margin: 14px 0 4px; }}
.nr-qa p {{ color: #E4DDD6; font-size: 15px; line-height: 1.55; margin: 0; }}
.nr-sectnav {{ color: var(--nr-muted); font-size: 14px; margin: 6px 0 0; }}
.nr-perf-lead {{ font-size: 18px; line-height: 1.55; color: #E4DDD6; max-width: 78ch; margin: 18px 0 8px; }}
.nr-perf-lead b {{ color: var(--nr-text); }}
.nr-cta.nr-cta-sm .nr-cta-label {{ padding: 8px 14px; font-size: 15px; white-space: nowrap; }}
.nr-cta.nr-cta-sm .nr-cta-arrow {{ padding: 0 12px; font-size: 17px; }}
@media (max-width: 1100px) {{ .nr-flow {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }} }}
@media (max-width: 720px) {{
  .nr-hl {{ grid-template-columns: 1fr; }}
  .nr-hl-i, .nr-hl-i + .nr-hl-i {{ padding: 18px 0; border-left: 0; }}
  .nr-hl-i + .nr-hl-i {{ border-top: 1px solid var(--nr-line); }}
  .nr-flow {{ grid-template-columns: 1fr 1fr; }}
  .nr-qa {{ grid-template-columns: 1fr; }}
}}
@media (prefers-reduced-motion: no-preference) {{
  .nr-cta, .nr-link, .nr-quiet {{ transition: color .15s ease, border-color .15s ease, background .15s ease; }}
}}

@media (min-width: 721px) and (max-width: 1180px) {{
  .nr-hero-art {{ width: 56%; }}  /* tablet: start the art after the quiet link */
  .nr-mstrip {{ grid-template-columns: repeat(5, minmax(0, 1fr)); }}
  .nr-m-v {{ font-size: 17px; }}
}}
@media (max-width: 900px) {{
  .nr-steps {{ grid-template-columns: 1fr; }}
  .nr-step-name {{ min-height: 0; }}
  .nr-verdicts {{ grid-template-columns: 1fr; }}
}}
@media (max-width: 720px) {{
  .nr-top {{ padding: 12px 44px 0 0; gap: 8px; min-height: 0; }}
  .nr-brand {{ min-height: 44px; }}
  .nr-links {{ width: 100%; display: grid; grid-template-columns: 1fr 1fr; gap: 0 18px; padding: 2px 16px 2px 26px;
    border-radius: 16px; }}
  .nr-link {{ font-size: 14.5px; min-height: 44px; display: flex; align-items: center; }}
  .nr-link[aria-current="page"]::after {{ bottom: 8px; }}
  .nr-hero {{ min-height: 0; }}
  .nr-hero-art {{ top: 84px; right: -66%; width: 150%;  /* 84 = 40 + the third nav row (five links) */ height: 460px; object-fit: cover; object-position: 60% 40%;
    -webkit-mask-image: linear-gradient(180deg, transparent 0, #000 16%, #000 60%, transparent 96%),
      linear-gradient(100deg, rgba(0, 0, 0, 0.4) 18%, #000 52%);
    -webkit-mask-composite: source-in;
    mask-image: linear-gradient(180deg, transparent 0, #000 16%, #000 60%, transparent 96%),
      linear-gradient(100deg, rgba(0, 0, 0, 0.4) 18%, #000 52%);
    mask-composite: intersect; }}
  .nr-hero-copy {{ margin: 0; padding: 30px 0 34px; }}
  .nr-kicker {{ margin-bottom: 12px; }}
  .nr-tagline {{ margin: 14px 0 22px; max-width: 30ch; text-shadow: 0 1px 14px rgba(10, 6, 12, 0.9); }}
  .nr-quiet {{ display: inline-flex; align-items: center; min-height: 44px; padding-bottom: 0; }}
  .nr-versus {{ grid-template-columns: 1fr; }}
  .nr-vs {{ justify-self: start; }}
  .nr-mstrip {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .nr-m-v {{ font-size: 17px; }}
}}
</style>"""


def inject() -> None:
    """Page-wide styles (a style-only st.html takes no space on the page)."""
    st.html(css())


def nav_html(current: str) -> str:
    here = ' aria-current="page"'
    current = ALIASES.get(current, current)
    links = "".join(
        f'<a class="nr-link" href="{href}" target="_self"{here if key == current else ""}>{esc(label)}</a>'
        for label, href, key in PAGES)
    return (f'<nav class="nr-top" aria-label="NeuroRoute pages">'
            f'<a class="nr-brand" href="./" target="_self" aria-label="NeuroRoute home">{MONOGRAM}<span>NeuroRoute</span></a>'
            f'<div class="nr-links">{links}</div></nav>')


def page_header(current: str, title: str, kicker: str | None = None, lead: str | None = None) -> None:
    """Compact header for data pages: navigation, a kicker line, the page title and an optional lead."""
    inject()
    st.html(nav_html(current) + '<header class="nr-pagehead">'
            + (f'<p class="nr-kicker">{esc(kicker)}</p>' if kicker else "")
            + f'<h1 class="nr-pagetitle">{esc(title)}</h1>'
            + (f'<p class="nr-lead">{esc(lead)}</p>' if lead else "") + "</header>")


def hero() -> None:
    """The home screen's opening composition: navigation over the artwork, the wordmark and two actions."""
    inject()
    art = _data_uri(HERO_ART, "image/webp")
    img = f'<img class="nr-hero-art" src="{art}" alt="" aria-hidden="true" draggable="false">' if art else ""
    st.html(
        f'<section class="nr-hero" aria-label="NeuroRoute">{img}{nav_html("home")}'
        '<div class="nr-hero-copy">'
        '<h1 class="nr-wordmark">NeuroRoute</h1>'
        '<p class="nr-tagline nr-tagline-lead">An AI that decides how much thinking your question needs.</p>'
        '<p class="nr-tagline nr-tagline-sub">Automatically selects models, tools and verification strategies for '
        'every request.</p>'
        '<div class="nr-actions">'
        '<a class="nr-cta" href="Playground" target="_self">'
        '<span class="nr-cta-label">Try NeuroRoute</span><span class="nr-cta-arrow" aria-hidden="true">→</span></a>'
        '<a class="nr-quiet" href="Performance" target="_self">See Performance</a>'
        '<a class="nr-quiet nr-tour" href="Guided_demo" target="_self">▶ 60-second guided demo</a>'
        '</div></div></section>')


def section(title: str, sub: str | None = None) -> None:
    st.html(f'<h2 class="nr-section-title">{esc(title)}</h2>' + (f'<p class="nr-sub">{esc(sub)}</p>' if sub else ""))
