"""The self-contained HTML report and the Markdown leaderboard."""

from __future__ import annotations

from agent_bench.metrics import summarise
from agent_bench.models import CheckOutcome, EpisodeRecord
from agent_bench.reports import build_bundle, html_report, markdown_leaderboard


def episode(
    task_id: str,
    category: str,
    passed: bool,
    score: float,
    *,
    policy: str = "scripted",
    repeat: int = 0,
    stop_reason: str = "finish",
    steps: int = 1,
    checks: list[CheckOutcome] | None = None,
    injected: int = 0,
    recovered: int = 0,
) -> EpisodeRecord:
    return EpisodeRecord(
        task_id=task_id,
        category=category,
        repeat=repeat,
        policy=policy,
        answer="",
        stop_reason=stop_reason,
        score=score,
        passed=passed,
        steps=steps,
        checks=list(checks or []),
        injected_faults=injected,
        recovered_faults=recovered,
    )


def bundle_of(*policies: str) -> object:
    """A small bundle; ``policies`` lists the policy names to include."""

    reports = []
    for name in policies or ("scripted",):
        episodes = [
            episode("alpha", "tool-selection", True, 1.0, policy=name, injected=1, recovered=1),
            episode(
                "beta",
                "error-recovery",
                False,
                0.25,
                policy=name,
                injected=1,
                recovered=0,
                checks=[
                    CheckOutcome("tool_called", "retries the endpoint", False, 1.0, "never"),
                    CheckOutcome("answer_contains", "reports the real rate", False, 1.0, "no"),
                ],
            ),
        ]
        reports.append(summarise(name, "core", 1, episodes))
    return build_bundle("core", "suites/core.json", 1, 0, reports, 2, "2026-01-01T00:00:00Z")


def test_report_is_self_contained() -> None:
    html = html_report(bundle_of())
    assert "<script" not in html
    assert "http://" not in html and "https://" not in html
    assert "<svg" in html
    assert "agent-bench report" in html


def test_report_renders_kpi_cards() -> None:
    html = html_report(bundle_of("scripted", "scripted-naive"))
    assert "class='kpis'" in html
    assert "top policy" in html
    assert "separation" in html
    assert "faults recovered" in html
    assert "schema violations" in html


def test_report_is_deterministic() -> None:
    bundle = bundle_of("scripted", "scripted-naive")
    assert html_report(bundle) == html_report(bundle)


def test_report_tints_category_cells_by_rate() -> None:
    html = html_report(bundle_of())
    assert "rgba(52,211,153,0.15)" in html  # 100% cell
    assert "rgba(251,113,133,0.14)" in html  # 0% cell
    assert "1/1" in html and "0/1" in html


def test_report_groups_repeated_failures_into_one_row() -> None:
    episodes = [
        episode(
            "flaky-task",
            "error-recovery",
            False,
            0.3,
            repeat=repeat,
            stop_reason="finish",
            checks=[CheckOutcome("x", "retries the endpoint", False, 1.0, "never")],
        )
        for repeat in range(3)
    ]
    report = summarise("scripted", "core", 3, episodes)
    bundle = build_bundle("core", "suites/core.json", 3, 0, [report], 1, "2026-01-01T00:00:00Z")
    html = html_report(bundle)
    assert html.count("flaky-task") == 1
    assert "0/3" in html


def test_report_escapes_untrusted_text() -> None:
    report = summarise(
        "<b>policy</b>",
        "core",
        1,
        [episode("task", "tool-selection", True, 1.0, policy="<b>policy</b>")],
    )
    bundle = build_bundle("core", "suites/core.json", 1, 0, [report], 1, "2026-01-01T00:00:00Z")
    html = html_report(bundle)
    assert "<b>policy</b>" not in html
    assert "&lt;b&gt;policy&lt;/b&gt;" in html


def test_report_states_when_every_episode_passed() -> None:
    report = summarise("scripted", "core", 1, [episode("alpha", "tool-selection", True, 1.0)])
    bundle = build_bundle("core", "suites/core.json", 1, 0, [report], 1, "2026-01-01T00:00:00Z")
    html = html_report(bundle)
    assert "Every episode passed." in html


def test_separation_section_needs_both_named_policies() -> None:
    assert "Separation check" in html_report(bundle_of("scripted", "scripted-naive"))
    assert "Separation check" not in html_report(bundle_of("scripted"))


def test_report_handles_a_policy_with_zero_episodes() -> None:
    report = summarise("empty", "core", 1, [])
    bundle = build_bundle("core", "suites/core.json", 1, 0, [report], 0, "2026-01-01T00:00:00Z")
    html = html_report(bundle)
    assert "no episodes" in html


def test_markdown_leaderboard_has_one_row_per_policy() -> None:
    text = markdown_leaderboard(bundle_of("scripted", "scripted-naive"))
    rows = [line for line in text.splitlines() if line.startswith("| ") and "policy" not in line]
    assert len(rows) >= 2
    assert "| 1 |" in text and "| 2 |" in text
