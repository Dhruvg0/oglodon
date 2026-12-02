"""The bug zoo: ``verify`` must catch what it claims to catch, miss only what the docs say it misses, and the correct
model must pass everything. ``assert_causal_lm_ok`` must raise on bugs and stay quiet on correct models."""

import json

import pytest
import torch

from oglodon.verify import assert_causal_lm_ok, verify_causal_lm
from oglodon.verify.zoo import BUG_NAMES, BUGS, ZooLM, main, run_zoo

BEHAVIOURAL = [b.name for b in BUGS if b.kind == "behavioural"]
CONVENTION = [b.name for b in BUGS if b.kind == "convention"]


def test_the_correct_model_passes_every_check():
    torch.manual_seed(0)
    r = verify_causal_lm(ZooLM(None))
    assert r.passed and r.complete and not r.failures and not r.warnings, str(r)


@pytest.fixture(scope="module")
def report():
    return run_zoo(seed=0)


def test_control_passed(report):
    assert report.control_passed, report.control_detail


def test_every_behavioural_bug_is_caught_or_flagged_by_verify(report):
    rows = {r.bug: r for r in report.rows}
    missed = [b for b in BEHAVIOURAL if rows[b].verify == "missed"]
    assert not missed, f"verify no longer detects: {missed}"
    # only a dead-gradient bug is allowed to be a warning rather than a failure
    assert [b for b in BEHAVIOURAL if rows[b].verify == "flagged"] == ["detached_embeddings"]


def test_convention_bugs_are_invisible_to_verify_and_visible_to_a_reference(report):
    rows = {r.bug: r for r in report.rows}
    for b in CONVENTION:
        assert rows[b].verify == "missed", f"{b}: behavioural checks are not expected to see this"
        assert rows[b].reference == "caught", f"{b}: a clean reference must expose it"


def test_expected_checks_catch_specific_bugs(report):
    rows = {r.bug: r for r in report.rows}
    expect = {
        "future_leak": "causality.future_independence",
        "off_by_one_leak": "causality.future_independence",
        "ignore_padding_mask": "causality.padding_invariance",
        "batch_mixing": "batching.sample_independence",
        "unshifted_loss": "gradients.loss_convention",
        "cache_wrong_order": "cache.chunked_steps",
        "cache_no_position_offset": "cache.chunked_steps",
        "bad_backward": "gradients.finite_difference",
    }
    for bug, check in expect.items():
        assert check in rows[bug].caught_by, f"{bug} should be caught by {check}, got {rows[bug].caught_by}"


def test_summary_numbers_match_the_documentation(report):
    s = report.summary()
    assert s["total"] == 15
    assert s["behavioural"] == {"total": 11, "caught": 10, "flagged": 1}
    assert s["convention"] == {"total": 4, "verify_caught": 0}
    assert s["missed_by_both"] == 0 and s["flagged_only"] == 1


@pytest.mark.parametrize("seed", [1, 2])
def test_results_do_not_depend_on_the_seed(report, seed):
    other = run_zoo(seed=seed)
    assert other.control_passed
    assert [(r.bug, r.verify, r.reference) for r in other.rows] == [
        (r.bug, r.verify, r.reference) for r in report.rows
    ]


def test_bug_names_are_unique_and_unknown_bugs_are_rejected():
    assert len(set(BUG_NAMES)) == len(BUG_NAMES)
    with pytest.raises(ValueError, match="unknown bug"):
        ZooLM("not_a_bug")


def test_command_line_writes_json(tmp_path, capsys):
    out = tmp_path / "zoo.json"
    assert main(["--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["summary"]["total"] == 15 and len(data["rows"]) == 15
    assert "behavioural bugs: verify caught 10 of 11" in capsys.readouterr().out


# ---------------------------------------------------------------------------- assert_causal_lm_ok
def test_assert_ok_accepts_a_correct_model_and_returns_the_report():
    torch.manual_seed(0)
    r = assert_causal_lm_ok(ZooLM(None), strict=True)
    assert r.passed


@pytest.mark.parametrize("bug", ["future_leak", "ignore_padding_mask", "cache_wrong_order"])
def test_assert_ok_raises_and_names_the_failed_checks(bug):
    torch.manual_seed(0)
    with pytest.raises(AssertionError) as e:
        assert_causal_lm_ok(ZooLM(bug))
    assert "verification checks did not pass" in str(e.value) and "FAIL" in str(e.value)


def test_strict_mode_also_rejects_warnings_but_default_does_not():
    torch.manual_seed(0)
    model = ZooLM("detached_embeddings")
    assert_causal_lm_ok(model)  # a warning is not a failure by default
    with pytest.raises(AssertionError, match="WARNING"):
        assert_causal_lm_ok(model, strict=True)


def test_strict_mode_rejects_skipped_checks():
    class Bare(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = ZooLM(None)
            self.config = self.inner.config

        def forward(self, input_ids):
            return self.inner(input_ids).logits

    assert_causal_lm_ok(Bare())  # skipped checks are fine unless you ask for strict
    with pytest.raises(AssertionError, match="SKIPPED"):
        assert_causal_lm_ok(Bare(), strict=True)
