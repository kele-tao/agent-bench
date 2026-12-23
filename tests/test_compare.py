"""The compare command and the --baseline regression gate."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from agent_bench.cli import main
from agent_bench.compare import compare_payloads, metric_rows, render_markdown

PAYLOAD = {
    "tool": "agent-bench",
    "version": "1.1.0",
    "suite": "core",
    "repeats": 1,
    "tasks": 2,
    "policies": [
        {
            "policy": "scripted",
            "success_rate": 1.0,
            "mean_score": 1.0,
            "efficiency": 1.5,
            "wasted_rate": 0.1,
            "recovery_rate": 1.0,
            "injected_faults": 2,
            "categories": [
                {"category": "tool-selection", "episodes": 1, "success_rate": 1.0},
                {"category": "error-recovery", "episodes": 1, "success_rate": 1.0},
            ],
        },
        {
            "policy": "scripted-hasty",
            "success_rate": 0.5,
            "mean_score": 0.75,
            "efficiency": 1.0,
            "wasted_rate": 0.2,
            "recovery_rate": 0.0,
            "injected_faults": 2,
            "categories": [
                {"category": "error-recovery", "episodes": 1, "success_rate": 0.0},
            ],
        },
    ],
}


def _payload() -> dict:
    return copy.deepcopy(PAYLOAD)


def _with(payload: dict, policy: str, **changes: object) -> dict:
    clone = copy.deepcopy(payload)
    for entry in clone["policies"]:
        if entry["policy"] == policy:
            entry.update(changes)
    return clone


def run_results(tmp_path: Path, name: str, persona: str = "careful", suite: str = "core") -> Path:
    out = tmp_path / name
    code = main(
        [
            "run",
            "--suite",
            suite,
            "--repeat",
            "1",
            "--out",
            str(out),
            "--persona",
            persona,
            "--quiet",
        ]
    )
    assert code == 0
    return out / "results.json"


def test_identical_payloads_have_no_regression() -> None:
    comparison = compare_payloads(_payload(), _payload(), "before.json", "after.json")
    assert comparison.suites_match
    assert comparison.regressions(0.0) == []
    assert [entry.policy for entry in comparison.paired()] == ["scripted", "scripted-hasty"]
    assert comparison.added() == []
    assert comparison.removed() == []


def test_success_drop_is_a_regression() -> None:
    head = _with(_payload(), "scripted", success_rate=0.5)
    comparison = compare_payloads(_payload(), head)
    regressed = comparison.regressions(0.0)
    assert [entry.policy for entry in regressed] == ["scripted"]
    assert regressed[0].success_delta() == pytest.approx(-0.5)


def test_tolerance_absorbs_a_small_drop() -> None:
    head = _with(_payload(), "scripted", success_rate=0.95)
    comparison = compare_payloads(_payload(), head)
    assert [entry.policy for entry in comparison.regressions(0.0)] == ["scripted"]
    assert comparison.regressions(0.1) == []


def test_improvement_is_not_a_regression() -> None:
    base = _with(_payload(), "scripted-hasty", success_rate=0.25)
    comparison = compare_payloads(base, _payload())
    assert comparison.regressions(0.0) == []
    hasty = next(entry for entry in comparison.paired() if entry.policy == "scripted-hasty")
    assert hasty.improved()
    assert not hasty.regressed()


def test_added_and_removed_policies_are_reported_not_gated() -> None:
    head = _payload()
    head["policies"] = [entry for entry in head["policies"] if entry["policy"] != "scripted-hasty"]
    head["policies"].append({"policy": "brand-new", "success_rate": 1.0, "categories": []})
    comparison = compare_payloads(_payload(), head)
    assert [entry.policy for entry in comparison.added()] == ["brand-new"]
    assert [entry.policy for entry in comparison.removed()] == ["scripted-hasty"]
    assert comparison.regressions(0.0) == []


def test_category_changes_are_tracked() -> None:
    head = _with(_payload(), "scripted", success_rate=0.5)
    for entry in head["policies"]:
        if entry["policy"] == "scripted":
            entry["categories"][1]["success_rate"] = 0.0
    comparison = compare_payloads(_payload(), head)
    scripted = next(entry for entry in comparison.paired() if entry.policy == "scripted")
    changes = scripted.changed_categories()
    assert len(changes) == 1
    assert changes[0].category == "error-recovery"
    assert changes[0].delta == pytest.approx(-1.0)


def test_metric_directions_respect_polarity() -> None:
    base = _payload()["policies"][0]
    head = dict(base, efficiency=1.0, wasted_rate=0.2, success_rate=1.0)
    rows = {row.key: row for row in metric_rows(base, head)}
    assert rows["efficiency"].direction == "improved"
    assert rows["wasted_rate"].direction == "regressed"
    assert rows["success_rate"].direction == "unchanged"


def test_recovery_is_unavailable_without_injected_faults() -> None:
    base = {"policy": "p", "success_rate": 1.0, "injected_faults": 0, "recovery_rate": 0.0}
    rows = {row.key: row for row in metric_rows(base, base)}
    assert rows["recovery_rate"].render(0.0) == "n/a"
    assert rows["recovery_rate"].direction == "unchanged"


def test_markdown_diff_table_and_verdict() -> None:
    head = _with(_payload(), "scripted", success_rate=0.5)
    text = render_markdown(compare_payloads(_payload(), head, "before.json", "after.json"))
    assert text.startswith("# agent-bench comparison")
    assert "| scripted | task success | 100.0% | 50.0% | -50.0 pts | regressed |" in text
    assert "**Regressed**" in text
    assert "scripted-hasty" in text


def test_compare_cli_identical_runs_exit_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first = run_results(tmp_path, "a")
    second = run_results(tmp_path, "b")
    assert main(["compare", "--base", str(first), "--head", str(second)]) == 0
    out = capsys.readouterr().out
    assert "verdict: no regression" in out
    assert "[unchanged]" in out


def test_compare_cli_reports_a_regression(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    baseline = run_results(tmp_path, "base", persona="careful")
    head = tmp_path / "head.json"
    payload = json.loads(baseline.read_text(encoding="utf-8"))
    payload["policies"][0]["success_rate"] = 0.5
    head.write_text(json.dumps(payload), encoding="utf-8")
    assert main(["compare", "--base", str(baseline), "--head", str(head)]) == 1
    out = capsys.readouterr().out
    assert "[regressed]" in out
    assert "verdict: 1 policy regression(s)" in out


def test_compare_cli_tolerance_lets_a_small_drop_pass(tmp_path: Path) -> None:
    baseline = run_results(tmp_path, "base", persona="careful")
    head = tmp_path / "head.json"
    payload = json.loads(baseline.read_text(encoding="utf-8"))
    payload["policies"][0]["success_rate"] = 0.95
    head.write_text(json.dumps(payload), encoding="utf-8")
    assert main(["compare", "--base", str(baseline), "--head", str(head)]) == 1
    assert (
        main(["compare", "--base", str(baseline), "--head", str(head), "--tolerance", "0.1"]) == 0
    )


def test_compare_cli_writes_markdown(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    baseline = run_results(tmp_path, "base")
    target = tmp_path / "diff" / "report.md"
    code = main(["compare", "--base", str(baseline), "--head", str(baseline), "--out", str(target)])
    assert code == 0
    assert target.exists()
    assert target.read_text(encoding="utf-8").startswith("# agent-bench comparison")
    assert "wrote" in capsys.readouterr().out


def test_compare_cli_missing_file_is_usage_error(tmp_path: Path) -> None:
    assert main(["compare", "--base", str(tmp_path / "nope.json")]) == 2


def test_compare_cli_rejects_bad_tolerance(tmp_path: Path) -> None:
    baseline = run_results(tmp_path, "base")
    assert main(["compare", "--base", str(baseline), "--tolerance", "1.5"]) == 2


def test_compare_cli_rejects_foreign_json(tmp_path: Path) -> None:
    foreign = tmp_path / "other.json"
    foreign.write_text('{"hello": "world"}', encoding="utf-8")
    assert main(["compare", "--base", str(foreign)]) == 2


def test_run_baseline_gate_passes_for_an_identical_run(tmp_path: Path) -> None:
    baseline = run_results(tmp_path, "base")
    code = main(
        [
            "run",
            "--suite",
            "core",
            "--repeat",
            "1",
            "--out",
            str(tmp_path / "next"),
            "--baseline",
            str(baseline),
            "--quiet",
        ]
    )
    assert code == 0


def test_run_baseline_gate_fails_on_a_regression(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    baseline = run_results(tmp_path, "base", persona="careful")
    payload = json.loads(baseline.read_text(encoding="utf-8"))
    payload["policies"][0]["success_rate"] = 0.9
    tampered = tmp_path / "baseline.json"
    tampered.write_text(json.dumps(payload), encoding="utf-8")
    code = main(
        [
            "run",
            "--suite",
            "core",
            "--repeat",
            "1",
            "--out",
            str(tmp_path / "next"),
            "--baseline",
            str(tampered),
            "--persona",
            "naive",
            "--quiet",
        ]
    )
    # The naive run has no "scripted" policy, so nothing is paired and nothing regresses.
    assert code == 0
    payload["policies"][0]["policy"] = "scripted-naive"
    payload["policies"][0]["success_rate"] = 0.5
    tampered.write_text(json.dumps(payload), encoding="utf-8")
    code = main(
        [
            "run",
            "--suite",
            "core",
            "--repeat",
            "1",
            "--out",
            str(tmp_path / "next2"),
            "--baseline",
            str(tampered),
            "--persona",
            "naive",
            "--quiet",
        ]
    )
    assert code == 1
    assert "baseline gate failed" in capsys.readouterr().out


def test_run_baseline_suite_mismatch_is_usage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    baseline = run_results(tmp_path, "base")
    code = main(
        [
            "run",
            "--suite",
            "hard",
            "--repeat",
            "1",
            "--out",
            str(tmp_path / "next"),
            "--baseline",
            str(baseline),
            "--quiet",
        ]
    )
    assert code == 2
    assert "does not match suite" in capsys.readouterr().err


def test_run_baseline_missing_file_is_usage_error(tmp_path: Path) -> None:
    code = main(
        [
            "run",
            "--suite",
            "core",
            "--out",
            str(tmp_path / "next"),
            "--baseline",
            str(tmp_path / "missing.json"),
            "--quiet",
        ]
    )
    assert code == 2
