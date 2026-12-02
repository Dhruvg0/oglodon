"""``oglodon.verify.explain``: every planted bug gets the right likely cause, a correct model gets none, and the
explanation is a hint that never alters a check's status."""

import pytest
import torch

from oglodon import Oglodon
from oglodon.cli import main
from oglodon.validation import Status
from oglodon.validation.report import CheckResult, ValidationReport
from oglodon.verify import assert_causal_lm_ok, diagnose, format_diagnoses, verify_causal_lm
from oglodon.verify.equivalence import verify_conversion
from oglodon.verify.zoo import ZooLM, run_zoo

from .conftest import tiny_config

# bug planted in the zoo  ->  the diagnosis keys that must be reported (and no others)
EXPECTED = {
    "future_leak": ["future_leak"],
    "off_by_one_leak": ["future_leak"],
    "ignore_padding_mask": ["padding_mask"],
    "nan_on_padding": ["padding_mask"],
    "batch_mixing": ["batch_mixing"],
    "unshifted_loss": ["loss_shift"],
    "cache_wrong_order": ["cache"],
    "cache_no_position_offset": ["cache"],
    "dropout_in_eval": ["nondeterminism"],
    "bad_backward": ["backward"],
    "detached_embeddings": ["dead_parameters"],
}


def keys(model):
    torch.manual_seed(0)
    return [d.key for d in diagnose(verify_causal_lm(model))]


@pytest.mark.parametrize(("bug", "expected"), EXPECTED.items())
def test_each_planted_bug_is_explained_by_the_right_cause_and_nothing_else(bug, expected):
    assert keys(ZooLM(bug)) == expected


def test_correct_models_get_no_explanation():
    assert keys(ZooLM(None)) == []
    assert diagnose(verify_causal_lm(Oglodon(tiny_config()))) == []


def test_nan_masking_is_pointed_out_first():
    torch.manual_seed(0)
    (d,) = diagnose(verify_causal_lm(ZooLM("nan_on_padding")))
    assert "-inf" in d.likely_causes[0] and "finfo" in d.likely_causes[0]


def test_a_leak_does_not_also_blame_the_cache_and_nondeterminism_suppresses_the_rest():
    # a model that sees the future always disagrees with its own cache; only the root cause is reported
    assert "cache" not in keys(ZooLM("future_leak"))
    # dropout in eval fails nearly every check; only the root cause is reported, with a note to run again
    torch.manual_seed(0)
    (d,) = diagnose(verify_causal_lm(ZooLM("dropout_in_eval")))
    assert "fix this first" in d.likely_causes[-1]


def test_explanation_never_changes_a_status():
    torch.manual_seed(0)
    r = verify_causal_lm(ZooLM("future_leak"))
    before = [(c.name, c.status) for c in r.checks]
    diagnose(r)
    assert before == [(c.name, c.status) for c in r.checks]


def test_a_crashed_check_is_not_used_as_evidence():
    r = ValidationReport(metadata={})
    r.checks.append(
        CheckResult(
            "causality.future_independence", "causality", Status.FAIL, detail="crashed: KeyError: 'x'"
        )
    )
    assert diagnose(r) == []


def test_skipped_and_unsupported_checks_are_not_explained():
    r = ValidationReport(metadata={})
    r.checks.append(CheckResult("cache.chunked_steps", "cache", Status.SKIPPED, detail="no cache"))
    r.checks.append(CheckResult("numerics.float64_consistency", "numerics", Status.UNSUPPORTED, detail="x"))
    assert diagnose(r) == []


@pytest.mark.parametrize(
    "bug", ["rope_halfsplit", "gqa_wrong_grouping", "missing_attention_scale", "wrong_rope_base"]
)
def test_convention_bugs_found_by_a_cross_check_are_explained(bug):
    torch.manual_seed(0)
    src = ZooLM(None)

    def convert(m):
        out = ZooLM(bug)
        out.load_state_dict(m.state_dict())
        return out

    d = {x.key: x for x in diagnose(verify_conversion(src, convert))}
    assert "convention_mismatch" in d
    text = " ".join(d["convention_mismatch"].likely_causes).lower()
    for cue in ("rope pairing", "grouped-query", "attention scale", "rope base"):
        assert cue in text  # the checklist names every convention that can differ


def test_zoo_rows_carry_the_diagnosis_for_every_behavioural_bug():
    rows = {r.bug: r for r in run_zoo(seed=0).rows}
    for bug, expected in EXPECTED.items():
        assert rows[bug].diagnosis == expected
    assert rows["rope_halfsplit"].diagnosis == []  # verify alone cannot see it; the docs say so


def test_assert_helper_includes_the_hints():
    torch.manual_seed(0)
    with pytest.raises(AssertionError, match="Likely causes") as e:
        assert_causal_lm_ok(ZooLM("future_leak"))
    assert "causal mask" in str(e.value)


def test_format_is_empty_for_nothing_and_readable_otherwise():
    assert format_diagnoses([]) == ""
    torch.manual_seed(0)
    text = format_diagnoses(diagnose(verify_causal_lm(ZooLM("unshifted_loss"))))
    assert text.startswith("Likely causes") and "labels[i+1]" in text and "not a proof" in text


def test_command_line_prints_likely_causes(tmp_path, monkeypatch, capsys):
    (tmp_path / "leaky_factory.py").write_text(
        "from oglodon.verify.zoo import ZooLM\n\n\ndef make():\n    return ZooLM('future_leak')\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    code = main(["verify", "--factory", "leaky_factory:make"])
    out = capsys.readouterr().out
    assert code == 1 and "Likely causes" in out and "causal mask" in out
