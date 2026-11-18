"""The gateway policy loader and the model-free output checks.

The loader's tests are about failing loudly: every way a policy can be wrong without
looking wrong - a misspelling, a missing check, YAML turning `off` into `false` - must
be an error, because a check that never loaded is indistinguishable from one that found
nothing.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from llm_reliability.config import REPO_ROOT
from llm_reliability.gateway.output_checks import check_citations
from llm_reliability.gateway.policy import load_policy
from llm_reliability.rag.prompts import ABSTAIN_PHRASE

POLICY = REPO_ROOT / "config" / "gateway-policy.yaml"


def _write(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "policy.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def _valid() -> dict:
    return yaml.safe_load(POLICY.read_text(encoding="utf-8"))


# --- the policy ----------------------------------------------------------------------


def test_the_committed_policy_loads_as_documented():
    policy = load_policy(POLICY)
    assert policy.input.injection.action == "block"
    assert policy.input.scope.action == "block"
    assert policy.input.pii.action == "redact"
    assert policy.input.pii.per_entity == {"PHONE_NUMBER": 0.4}
    assert policy.output.citations.action == "flag"
    # Flag, not block: 6/78 correct answers were wrongly blocked (decisions.md #37).
    assert policy.output.groundedness.action == "flag"


def test_a_bare_off_is_refused_with_an_explanation(tmp_path: Path):
    text = POLICY.read_text(encoding="utf-8").replace(
        "groundedness:\n    action: flag", "groundedness:\n    action: off"
    )
    assert "action: off" in text  # the replacement must actually have happened
    path = tmp_path / "policy.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="in quotes"):
        load_policy(path)


def _mutate(path: list[str], value):
    data = _valid()
    node = data
    for key in path[:-1]:
        node = node[key]
    if value is _DELETE:
        del node[path[-1]]
    else:
        node[path[-1]] = value
    return data


_DELETE = object()


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (["input", "injection", "action"], "redact"),  # an injection cannot be redacted
        (["output", "citations", "action"], "redact"),
        (["input", "injection"], _DELETE),  # every check must be listed
        (["output", "pii"], _DELETE),
        (["input", "injektion"], {"action": "block"}),  # a misspelled check
        (["input", "pii", "entities"], ["EMAIL_ADDRESS", "DATE_TIME"]),  # flags every date
        (["input", "pii", "per_entity"], {"IBAN_CODE": 0.4, "PERSON": 0.3}),
        (["input", "pii", "threshold"], 1.5),
        (["version"], 2),
    ],
)
def test_bad_policies_are_refused(tmp_path: Path, path: list[str], value):
    with pytest.raises(ValueError, match="invalid policy"):
        load_policy(_write(tmp_path, _mutate(path, value)))


def test_invalid_yaml_is_refused(tmp_path: Path):
    path = tmp_path / "policy.yaml"
    path.write_text("version: 1\ninput: [unclosed", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid YAML"):
        load_policy(path)


# --- citations -----------------------------------------------------------------------


def test_a_properly_cited_answer_passes():
    report = check_citations("Cash was $5,488 million [1, 3].", excerpt_count=5)
    assert report.ok and report.cited == (1, 3)


def test_citing_an_excerpt_that_does_not_exist_is_caught():
    report = check_citations("Cash was $5,488 million [7].", excerpt_count=5)
    assert report.missing == (7,) and not report.ok


def test_figures_with_no_citation_at_all_are_caught():
    report = check_citations("Cash was $5,488 million.", excerpt_count=5)
    assert report.uncited_figures and not report.ok


def test_a_decline_needs_no_citation_even_when_it_mentions_a_figure():
    text = f"{ABSTAIN_PHRASE}. Accrued wages were $1,267 million, but no salary is given."
    assert check_citations(text, excerpt_count=5).ok


def test_prose_without_figures_needs_no_citation():
    assert check_citations("Kroger operates supermarkets.", excerpt_count=5).ok
