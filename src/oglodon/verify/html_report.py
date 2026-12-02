"""A self-contained HTML page and an SVG badge for a verification report.

Both are plain strings: no JavaScript, no network requests, no external fonts. Every value that comes from the model
or the report is HTML-escaped. The badge states what happened (``18 pass`` / ``2 fail``), never more.
"""

from __future__ import annotations

from html import escape

from ..validation.report import ValidationReport
from .explain import diagnose

REPO_URL = "https://github.com/Dhruvg0/oglodon"

_COLORS = {"ok": "#2e7d32", "warn": "#b26a00", "bad": "#c62828", "grey": "#616161"}


def badge_text(report: ValidationReport) -> tuple[str, str]:
    """``(message, colour key)``: green only when nothing failed, at least one check passed and nothing was skipped."""
    n = report.counts()
    if report.failures:
        return f"{n['fail']} fail", "bad"
    if not report.passes:
        return "nothing passed", "grey"
    msg = f"{n['pass']}/{len(report.checks)} pass"
    if report.warnings or not report.complete:
        return msg, "warn"
    return msg, "ok"


def render_badge(report: ValidationReport) -> str:
    """A small SVG badge: ``oglodon verify | 18/18 pass``."""
    msg, key = badge_text(report)
    label = "oglodon verify"
    lw, rw = 7 * len(label) + 14, 7 * len(msg) + 14
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{lw + rw}" height="20" role="img" '
        f'aria-label="{escape(label)}: {escape(msg)}">'
        f'<rect width="{lw}" height="20" fill="#37474f"/>'
        f'<rect x="{lw}" width="{rw}" height="20" fill="{_COLORS[key]}"/>'
        '<g fill="#fff" font-family="Verdana,DejaVu Sans,sans-serif" font-size="11" text-anchor="middle">'
        f'<text x="{lw / 2:.0f}" y="14">{escape(label)}</text>'
        f'<text x="{lw + rw / 2:.0f}" y="14">{escape(msg)}</text></g></svg>\n'
    )


_CSS = """
:root{--bg:#fafaf8;--fg:#1b1b1b;--mut:#666;--card:#fff;--line:#e3e3df;--pass:#2e7d32;--fail:#c62828;--warn:#b26a00;--grey:#616161}
@media (prefers-color-scheme:dark){:root{--bg:#141414;--fg:#ececec;--mut:#9a9a9a;--card:#1d1d1d;--line:#333;--pass:#66bb6a;--fail:#ef5350;--warn:#ffb74d;--grey:#9e9e9e}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif}
main{max-width:980px;margin:0 auto;padding:24px 16px 48px}h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:28px 0 8px}
.mut{color:var(--mut)}.sum{display:flex;flex-wrap:wrap;gap:8px;margin:14px 0}
.chip{border:1px solid var(--line);background:var(--card);border-radius:8px;padding:6px 12px}
.chip b{font-size:18px;display:block}table{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line)}
th,td{text-align:left;padding:6px 10px;border-bottom:1px solid var(--line);vertical-align:top;font-size:14px}
td.n{min-width:250px;font-family:ui-monospace,monospace;font-size:13px;word-break:break-word}
.s{font-weight:600;white-space:nowrap}.pass{color:var(--pass)}.fail{color:var(--fail)}.warning{color:var(--warn)}
.skipped,.unsupported{color:var(--grey)}.hint{background:var(--card);border:1px solid var(--line);border-left:4px solid var(--warn);padding:10px 14px;margin:8px 0}
.hint ul{margin:4px 0 0 18px;padding:0}dl{display:grid;grid-template-columns:max-content 1fr;gap:2px 14px;margin:0}dt{color:var(--mut)}dd{margin:0;word-break:break-word}
footer{margin-top:32px;color:var(--mut);font-size:13px}@media (max-width:600px){th:nth-child(3),td:nth-child(3){display:none}}
"""


def render_html(report: ValidationReport, *, title: str = "Oglodon verification report") -> str:
    """The whole report as one HTML document (no scripts, nothing fetched)."""
    e = escape
    m = report.metadata
    n = report.counts()
    msg, key = badge_text(report)
    verdict = {"ok": "all checks ran and passed", "warn": "no failures, but not everything ran cleanly"}.get(
        key, "at least one check failed" if report.failures else "no check passed"
    )
    chips = "".join(
        f'<div class="chip"><b class="{s}">{n[s]}</b>{s}</div>'
        for s in ("pass", "fail", "warning", "skipped", "unsupported")
    )
    rows = "".join(
        f'<tr><td class="s {c.status.value}">{e(c.status.value.upper())}</td><td class="n">{e(c.name)}</td>'
        f"<td>{e(c.detail)}</td></tr>"
        for c in report.checks
    )
    hints = ""
    for d in diagnose(report):
        causes = "".join(f"<li>{e(x)}</li>" for x in d.likely_causes)
        hints += (
            f'<div class="hint"><b>{e(d.problem)}</b><div class="mut">evidence: {e(", ".join(d.evidence))}</div>'
            f"<ul>{causes}</ul></div>"
        )
    if hints:
        hints = (
            '<h2>Likely causes</h2><p class="mut">Hints from which checks failed, not a proof.</p>' + hints
        )
    keys = (
        "source",
        "oglodon_version",
        "torch_version",
        "python_version",
        "device",
        "dtype",
        "seed",
        "timestamp_utc",
    )
    meta = "".join(f"<dt>{e(k)}</dt><dd>{e(str(m[k]))}</dd>" for k in keys if k in m)
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{e(title)}</title><style>{_CSS}</style></head><body><main>"
        f'<h1>{e(title)}</h1><div class="mut">{e(msg)}: {e(verdict)}'
        f"{'' if report.complete else ' (some checks were skipped or unsupported and are not counted as passed)'}</div>"
        f'<div class="sum">{chips}</div><h2>Checks</h2>'
        f"<table><thead><tr><th>Status</th><th>Check</th><th>Detail</th></tr></thead><tbody>{rows}</tbody></table>"
        f"{hints}<h2>Run</h2><dl>{meta}</dl>"
        f'<footer>Generated by <a href="{REPO_URL}">Oglodon</a> <code>oglodon verify</code>. '
        "Passing these checks does not prove a model is correct; see what verify cannot catch in the "
        f'<a href="{REPO_URL}/blob/main/docs/verify.md">docs</a>. Independent project, not affiliated with any hardware vendor.'
        "</footer></main></body></html>\n"
    )


__all__ = ["badge_text", "render_badge", "render_html"]
