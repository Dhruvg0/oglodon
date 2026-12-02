"""``verify --html`` and ``--badge``: self-contained, escaped, honest about what ran."""

import re

from oglodon.cli import main
from oglodon.validation.report import CheckResult, Status, ValidationReport
from oglodon.verify.html_report import badge_text, render_badge, render_html
from oglodon.verify.zoo import ZooLM


def _report(*statuses, detail="ok"):
    return ValidationReport(
        checks=[CheckResult(f"c.{i}", "c", s, detail) for i, s in enumerate(statuses)],
        metadata={"source": "factory:x", "seed": 0},
    )


def test_badge_never_green_when_something_failed_or_was_skipped():
    assert badge_text(_report(Status.PASS, Status.PASS)) == ("2/2 pass", "ok")
    assert badge_text(_report(Status.PASS, Status.FAIL))[1] == "bad"
    assert badge_text(_report(Status.PASS, Status.SKIPPED))[1] == "warn"
    assert badge_text(_report(Status.SKIPPED))[1] == "grey"
    assert "<svg" in render_badge(_report(Status.PASS))


def test_html_escapes_untrusted_text_and_has_no_scripts_or_remote_urls():
    html = render_html(_report(Status.FAIL, detail="<script>alert(1)</script> & <b>x</b>"))
    assert "<script" not in html.lower()
    assert "&lt;script&gt;" in html
    urls = set(re.findall(r"(?:src|href)=\"(https?://[^\"]+)\"", html))
    assert all(u.startswith("https://github.com/Dhruvg0/oglodon") for u in urls)


def test_html_for_a_planted_bug_shows_likely_causes():
    from oglodon.verify import verify_causal_lm

    html = render_html(verify_causal_lm(ZooLM("future_leak"), vocab_size=48))
    assert "Likely causes" in html and "causal mask" in html


def test_cli_writes_html_and_badge(tmp_path, monkeypatch):
    (tmp_path / "zf.py").write_text(
        "from oglodon.verify.zoo import ZooLM\ndef make():\n    return ZooLM(None)\n", encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)
    h, b = tmp_path / "r.html", tmp_path / "b.svg"
    code = main(["verify", "--factory", "zf:make", "--vocab-size", "48", "--html", str(h), "--badge", str(b)])
    assert code == 0
    assert "<table>" in h.read_text(encoding="utf-8")
    assert "<svg" in b.read_text(encoding="utf-8")
