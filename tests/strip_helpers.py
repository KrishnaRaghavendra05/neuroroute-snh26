"""AppTest helpers for the pathway pages: the metric strip (st.html) and the pathway component's data."""
import html
import json
import re

CELL = re.compile(r'<div class="nr-m"><span class="nr-m-k">(.*?)</span><span class="nr-m-v">(.*?)</span>'
                  r'<span class="nr-m-n">(.*?)</span></div>', re.S)


def _strips(at) -> list[str]:
    return [h.proto.body for h in at.get("html") if 'class="nr-mstrip"' in h.proto.body]


def metric_strip(at) -> dict[str, str]:
    """{label: value} of every metric the page shows: the primary strip and, where the page splits them, the
    "Detailed metrics" strip inside its collapsed expander. {} when the page shows none."""
    return {html.unescape(k): html.unescape(v) for b in _strips(at) for k, v, _ in CELL.findall(b)}


def metric_notes(at) -> dict[str, str]:
    return {html.unescape(k): html.unescape(n) for b in _strips(at) for k, _, n in CELL.findall(b)}


def primary_metrics(at) -> dict[str, str]:
    """{label: value} of the strip shown immediately (the first one on the page)."""
    s = _strips(at)
    return {html.unescape(k): html.unescape(v) for k, v, _ in CELL.findall(s[0])} if s else {}


def detailed_metrics(at) -> dict[str, str]:
    """{label: value} of the strip inside the collapsed "Detailed metrics" expander; {} when there is none."""
    for e in at.expander:
        if e.label == "Detailed metrics":
            assert not e.proto.expanded  # collapsed by default
            return {html.unescape(k): html.unescape(v) for h in e.get("html") for k, v, _ in CELL.findall(h.proto.body)}
    return {}


def html_text(at) -> str:
    """Visible text of the st.html blocks (the page-wide <style> block is skipped)."""
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", h.proto.body)) for h in at.get("html")
                    if not h.proto.body.lstrip().startswith("<style"))


def components(at) -> list[dict]:
    """The data each pathway component instance received (view, graph, ...)."""
    out = []
    for c in at.get("bidi_component"):
        p = c.proto
        out.append({"key": p.id, "name": p.component_name, "data": json.loads(p.json) if p.WhichOneof("data") == "json" else None})
    return out
