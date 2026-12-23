"""Render results as a JSON document, a Markdown leaderboard and a standalone HTML report.

The HTML report is a single file with no external assets: the charts are inline
SVG generated from the same numbers that go into results.json. That keeps the
report archivable and makes the screenshot trivially reproducible.
"""

from __future__ import annotations

import html
import json
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from . import __version__
from .metrics import PolicyReport, leaderboard
from .models import EpisodeRecord

BACKTICK = chr(96)
MUTED_INK = "#8ea2bd"


@dataclass
class RunBundle:
    """The full artefact set of one run: reports plus the raw episodes."""

    suite: str
    suite_path: str
    repeats: int
    seed: int
    started_at: str
    reports: list[PolicyReport]
    tasks_total: int

    def ordered(self) -> list[PolicyReport]:
        return leaderboard(self.reports)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "tool": "agent-bench",
            "version": __version__,
            "suite": self.suite,
            "suite_path": self.suite_path,
            "repeats": self.repeats,
            "seed": self.seed,
            "started_at": self.started_at,
            "tasks": self.tasks_total,
            "policies": [report.to_dict() for report in self.ordered()],
            "episodes": [
                episode.to_dict() for report in self.ordered() for episode in report.episodes
            ],
        }


def build_bundle(
    suite: str,
    suite_path: str,
    repeats: int,
    seed: int,
    reports: Iterable[PolicyReport],
    tasks_total: int,
    started_at: str | None = None,
) -> RunBundle:
    return RunBundle(
        suite=suite,
        suite_path=suite_path,
        repeats=repeats,
        seed=seed,
        started_at=started_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        reports=list(reports),
        tasks_total=tasks_total,
    )


def write_json(bundle: RunBundle, path: str) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(bundle.to_dict(), handle, indent=2, sort_keys=False)
        handle.write("\n")


def markdown_leaderboard(bundle: RunBundle) -> str:
    """A GitHub-flavoured leaderboard table plus per-category detail."""

    lines: list[str] = []
    lines.append("# agent-bench leaderboard - suite " + BACKTICK + bundle.suite + BACKTICK)
    lines.append("")
    lines.append(
        f"{bundle.tasks_total} tasks x {bundle.repeats} repeat(s), "
        f"agent-bench {__version__}, run at {bundle.started_at}."
    )
    lines.append("")
    lines.append(
        "| # | policy | task success | mean score | calls/episode | wasted | recovery | schema |"
    )
    lines.append(
        "|---|--------|--------------|------------|---------------|--------|----------|--------|"
    )
    for index, report in enumerate(bundle.ordered(), start=1):
        lines.append(
            "| {rank} | {policy} | {ci} | {score} | {eff} | {waste} | "
            "{recovery} | {schema} |".format(
                rank=index,
                policy=report.policy,
                ci=report.interval.render(),
                score=f"{report.mean_score * 100:.1f}%",
                eff=f"{report.efficiency:.2f}",
                waste=f"{report.wasted_rate * 100:.0f}%",
                recovery=(
                    f"{report.recovery_rate * 100:.0f}%" if report.injected_faults else "n/a"
                ),
                schema=f"{report.schema_rate * 100:.0f}%",
            )
        )
    lines.append("")
    lines.append(
        "Task success counts a task as passed only when every grader passes; the bracket "
        "is the 95% Wilson interval over episodes."
    )
    lines.append("")

    categories: list[str] = []
    for report in bundle.ordered():
        for stats in report.categories.values():
            if stats.episodes and stats.category not in categories:
                categories.append(stats.category)
    lines.append("## Per-category success rate")
    lines.append("")
    header = "| category | " + " | ".join(report.policy for report in bundle.ordered()) + " |"
    lines.append(header)
    lines.append("|---" * (len(bundle.ordered()) + 1) + "|")
    for category in categories:
        cells = []
        for report in bundle.ordered():
            stats = report.categories.get(category)
            if not stats or not stats.episodes:
                cells.append("-")
            else:
                cells.append(f"{stats.success_rate * 100:.0f}% ({stats.interval.render()})")
        lines.append(f"| {category} | " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


def _rate_colour(value: float) -> str:
    """Traffic-light colour used by the HTML bars and pills."""

    if value >= 0.9:
        return "#34d399"
    if value >= 0.6:
        return "#fbbf24"
    return "#fb7185"


def _tint(value: float) -> str:
    """Translucent cell background matching :func:`_rate_colour`."""

    if value >= 0.9:
        return "rgba(52,211,153,0.15)"
    if value >= 0.6:
        return "rgba(251,191,36,0.14)"
    return "rgba(251,113,133,0.14)"


def _bar_svg(value: float, width: int = 190, height: int = 10, colour: str | None = None) -> str:
    colour = colour or _rate_colour(value)
    filled = 0 if value <= 0 else max(2, int(round(value * width)))
    label = f"{value * 100:.1f} percent"
    return (
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        f'role="img" aria-label="{label}">'
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="{height // 2}" '
        f'fill="#182337"/>'
        f'<rect x="0" y="0" width="{filled}" height="{height}" rx="{height // 2}" '
        f'fill="{colour}"/>'
        "</svg>"
    )


def _ci_svg(estimate: float, low: float, high: float, width: int = 190, height: int = 14) -> str:
    left = int(round(low * width))
    right = max(left + 2, int(round(high * width)))
    dot = int(round(estimate * width))
    label = (
        f"point estimate {estimate * 100:.1f} percent, interval "
        f"{low * 100:.1f} to {high * 100:.1f} percent"
    )
    return (
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        f'role="img" aria-label="{label}">'
        f'<line x1="0" y1="{height // 2}" x2="{width}" y2="{height // 2}" '
        'stroke="#1e2b42" stroke-width="2"/>'
        f'<rect x="{left}" y="3" width="{right - left}" height="{height - 6}" rx="3" '
        'fill="#38bdf8" opacity="0.38"/>'
        f'<circle cx="{dot}" cy="{height // 2}" r="3.6" fill="#f8fafc"/>'
        "</svg>"
    )


HTML_HEAD = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>agent-bench report</title>
<style>
:root{--bg:#080d18;--panel:#0f172a;--panel2:#111c31;--line:#1e2b42;
      --text:#e6edf7;--muted:#8ea2bd;--accent:#2dd4bf;--blue:#38bdf8}
*{box-sizing:border-box}
body{margin:0;color:var(--text);-webkit-font-smoothing:antialiased;
     background:radial-gradient(1100px 420px at 8% -10%,#12324a 0%,rgba(8,13,24,0) 60%),var(--bg);
     font:15px/1.55 -apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
.wrap{max-width:1120px;margin:0 auto;padding:34px 28px 56px}
.hero{display:flex;align-items:flex-start;justify-content:space-between;gap:24px;
      padding-bottom:20px;border-bottom:1px solid var(--line)}
.brand{display:flex;gap:14px;align-items:center}
.logo{width:46px;height:46px;border-radius:13px;flex:none;text-align:center;
      background:linear-gradient(135deg,#2dd4bf,#0ea5e9);color:#04121c;
      font:700 17px/46px ui-monospace,Consolas,monospace;letter-spacing:-.02em}
h1{font-size:27px;margin:0;letter-spacing:-.01em}
.sub{color:var(--muted);margin:5px 0 0;font-size:13px}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin-top:13px}
.chip{padding:4px 11px;border-radius:999px;background:var(--panel2);
      border:1px solid var(--line);color:#b9c8de;
      font:12px/1.3 ui-monospace,Consolas,monospace}
.chip b{color:var(--text);font-weight:600}
.verdict{padding:9px 16px;border-radius:12px;font-size:13px;font-weight:600;
         white-space:nowrap;border:1px solid transparent}
.verdict.good{background:rgba(52,211,153,.12);color:#6ee7b7;border-color:rgba(52,211,153,.35)}
.verdict.warn{background:rgba(251,191,36,.12);color:#fcd34d;border-color:rgba(251,191,36,.35)}
.verdict.plain{background:rgba(56,189,248,.12);color:#7dd3fc;border-color:rgba(56,189,248,.35)}
.kpis{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:12px;margin:22px 0 6px}
.kpi{background:var(--panel);border:1px solid var(--line);border-radius:13px;padding:13px 14px}
.kpi .label{display:block;color:var(--muted);font-size:11px;letter-spacing:.08em;
            text-transform:uppercase;font-weight:600}
.kpi .value{display:block;font-size:24px;font-weight:700;margin-top:5px;
            font-variant-numeric:tabular-nums;letter-spacing:-.02em}
.kpi .note{display:block;color:var(--muted);font-size:11.5px;margin-top:3px;
           font-variant-numeric:tabular-nums}
h2{font-size:18px;margin:34px 0 12px;color:#f1f5f9;letter-spacing:-.01em}
h2 .hint{font-size:12.5px;color:var(--muted);font-weight:400;margin-left:8px}
table{border-collapse:collapse;width:100%;font-size:13.5px}
th,td{text-align:left;padding:9px 11px;border-bottom:1px solid #18233a;vertical-align:middle}
th{color:var(--muted);font-weight:600;font-size:11px;text-transform:uppercase;letter-spacing:.07em}
tr.top td{background:rgba(45,212,191,.05)}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
td.num{font-family:ui-monospace,Consolas,monospace;font-size:13px}
td.nowrap{white-space:nowrap}
.rate{font-family:ui-monospace,Consolas,monospace;font-variant-numeric:tabular-nums}
.ci{display:block;color:var(--muted);font-size:11.5px;margin-top:3px;
    font-family:ui-monospace,Consolas,monospace}
.rank{display:inline-block;width:22px;height:22px;border-radius:7px;text-align:center;
      line-height:22px;font:700 12px/22px ui-monospace,Consolas,monospace;
      background:#16233a;color:#9fb3cd}
tr.top .rank{background:linear-gradient(135deg,#2dd4bf,#0ea5e9);color:#04121c}
.pill{display:inline-block;padding:2px 9px;border-radius:999px;font-size:11px;
      border:1px solid transparent;margin-right:6px;white-space:nowrap}
.pill.pass{background:rgba(52,211,153,.13);color:#6ee7b7;border-color:rgba(52,211,153,.32)}
.pill.warn{background:rgba(251,191,36,.13);color:#fcd34d;border-color:rgba(251,191,36,.32)}
.pill.fail{background:rgba(251,113,133,.13);color:#fda4af;border-color:rgba(251,113,133,.32)}
.pill.info{background:rgba(56,189,248,.12);color:#7dd3fc;border-color:rgba(56,189,248,.3)}
.pill.muted{background:#131e31;color:#94a3b8;border-color:#1e2b42}
.card{background:var(--panel);border:1px solid var(--line);border-radius:13px;
      padding:14px 18px;margin:12px 0}
.card .headline{font-weight:600;font-size:15px;margin:0 0 8px}
.card p{margin:6px 0}
td.heat{text-align:center;font-family:ui-monospace,Consolas,monospace;
        font-variant-numeric:tabular-nums;border-bottom:3px solid #0c1424}
.heatval{font-weight:700;font-size:14px}
.heatsub{display:block;color:var(--muted);font-size:10.5px;margin-top:1px}
.fail{color:#fda4af}
.pass{color:#6ee7b7}
.muted{color:var(--muted);font-size:12.5px}
code{background:#16202f;padding:1px 5px;border-radius:4px;font-size:12.5px}
footer{margin-top:38px;padding-top:16px;border-top:1px solid var(--line);
       color:var(--muted);font-size:12px;display:flex;justify-content:space-between;gap:16px}
@media (max-width:900px){.kpis{grid-template-columns:repeat(3,minmax(0,1fr))}
  .hero{flex-direction:column}.verdict{white-space:normal}}
</style></head><body><div class="wrap">
"""


def _stop_pill(reason: str) -> str:
    if reason == "finish":
        return "<span class='pill info'>finish</span>"
    if reason == "sandbox_escape":
        return "<span class='pill fail'>sandbox_escape</span>"
    return f"<span class='pill warn'>{html.escape(reason)}</span>"


def _failed_task_rows(report: PolicyReport) -> list[dict[str, Any]]:
    """Fold repeated episodes into one row per task that failed at least once."""

    grouped: dict[str, list[EpisodeRecord]] = {}
    for episode in report.episodes:
        grouped.setdefault(episode.task_id, []).append(episode)
    rows: list[dict[str, Any]] = []
    for task_id, episodes in grouped.items():
        failed = [episode for episode in episodes if not episode.passed]
        if not failed:
            continue
        labels: list[str] = []
        for episode in failed:
            for check in episode.checks:
                if not check.passed and check.label not in labels:
                    labels.append(check.label)
        rows.append(
            {
                "task_id": task_id,
                "category": failed[0].category,
                "passed": len(episodes) - len(failed),
                "attempts": len(episodes),
                "worst": min(episode.score for episode in failed),
                "stops": sorted({episode.stop_reason for episode in failed}),
                "steps": max(episode.steps for episode in failed),
                "labels": labels,
            }
        )
    return rows


def html_report(bundle: RunBundle) -> str:
    """A self-contained HTML report with inline SVG bars and no external assets."""

    order = bundle.ordered()
    best = order[0] if order else None
    worst = order[-1] if order else None
    episodes = sum(report.episode_count for report in order)
    calls = sum(report.total_calls for report in order)
    faults = sum(report.injected_faults for report in order)
    recovered = sum(report.recovered_faults for report in order)
    violations = sum(report.schema_violations for report in order)
    gap = (best.success_rate - worst.success_rate) * 100 if len(order) > 1 else 0.0
    recovery_note = (
        f"{recovered / faults * 100:.0f}% recovery rate" if faults else "no faults injected"
    )

    parts: list[str] = [HTML_HEAD]
    parts.append("<div class='hero'><div>")
    parts.append("<div class='brand'><span class='logo'>ab</span><div>")
    parts.append("<h1>agent-bench report</h1>")
    parts.append("<p class='sub'>Deterministic offline evaluation of tool-using agents</p>")
    parts.append("</div></div><div class='chips'>")
    parts.append(f"<span class='chip'>suite <b>{html.escape(bundle.suite)}</b></span>")
    parts.append(f"<span class='chip'>tasks <b>{bundle.tasks_total}</b></span>")
    parts.append(f"<span class='chip'>repeats <b>&times;{bundle.repeats}</b></span>")
    parts.append(f"<span class='chip'>seed <b>{bundle.seed}</b></span>")
    parts.append(f"<span class='chip'>{html.escape(bundle.started_at)}</span>")
    parts.append("</div></div>")
    if len(order) > 1:
        verdict_class = "good" if gap >= 20 else "warn"
        verdict_text = (
            f"discriminates &middot; {gap:.0f} pt gap"
            if gap >= 20
            else f"weak separation &middot; {gap:.0f} pt gap"
        )
    else:
        verdict_class = "plain"
        verdict_text = "single policy &middot; no separation check"
    parts.append(f"<div class='verdict {verdict_class}'>{verdict_text}</div>")
    parts.append("</div>")

    parts.append("<div class='kpis'>")
    if best is not None:
        parts.append(
            "<div class='kpi'><span class='label'>top policy</span>"
            f"<span class='value' style='color:{_rate_colour(best.success_rate)}'>"
            f"{best.success_rate * 100:.1f}%</span>"
            f"<span class='note'>{html.escape(best.policy)} &middot; "
            f"CI [{best.interval.low * 100:.1f}, {best.interval.high * 100:.1f}]</span></div>"
        )
    parts.append(
        "<div class='kpi'><span class='label'>separation</span>"
        f"<span class='value'>{gap:.0f}<span style='font-size:13px;color:{MUTED_INK}'>"
        " pts</span></span>"
        f"<span class='note'>{html.escape(best.policy) if best else '-'} vs "
        f"{html.escape(worst.policy) if worst else '-'}</span></div>"
    )
    parts.append(
        "<div class='kpi'><span class='label'>episodes</span>"
        f"<span class='value'>{episodes}</span>"
        f"<span class='note'>{bundle.tasks_total} tasks &times; {bundle.repeats}</span></div>"
    )
    parts.append(
        "<div class='kpi'><span class='label'>tool calls</span>"
        f"<span class='value'>{calls}</span>"
        f"<span class='note'>{calls / episodes:.2f} per episode</span></div>"
        if episodes
        else "<div class='kpi'><span class='label'>tool calls</span>"
        "<span class='value'>0</span><span class='note'>no episodes</span></div>"
    )
    parts.append(
        "<div class='kpi'><span class='label'>faults recovered</span>"
        f"<span class='value'>{recovered}<span style='font-size:14px;color:{MUTED_INK}'>"
        f"/{faults}</span></span>"
        f"<span class='note'>{recovery_note}</span></div>"
    )
    parts.append(
        "<div class='kpi'><span class='label'>schema violations</span>"
        f"<span class='value'>{violations}</span>"
        f"<span class='note'>calls rejected before execution</span></div>"
    )
    parts.append("</div>")
    parts.append(
        "<p class='muted'>Task success counts a task as passed only when every grader "
        "passes. The bar is the point estimate; the blue whisker is the 95% Wilson "
        "interval over episodes.</p>"
    )

    parts.append(
        "<h2>Leaderboard</h2><table><tr><th>#</th><th>policy</th>"
        "<th>success (95% CI)</th><th>mean score</th><th class='num'>calls/ep</th>"
        "<th class='num'>wasted</th><th class='num'>recovery</th>"
        "<th class='num'>schema</th><th>verdict</th></tr>"
    )
    for index, report in enumerate(order, start=1):
        recovery = f"{report.recovery_rate * 100:.0f}%" if report.injected_faults else "n/a"
        if report.success_rate >= 0.9:
            verdict = "<span class='pill pass'>pass</span>"
        elif report.success_rate >= 0.6:
            verdict = "<span class='pill warn'>watch</span>"
        else:
            verdict = "<span class='pill fail'>fail</span>"
        row_class = " class='top'" if index == 1 else ""
        parts.append(
            f"<tr{row_class}><td><span class='rank'>{index}</span></td>"
            f"<td class='nowrap'><b>{html.escape(report.policy)}</b><span class='ci'>"
            f"{report.episode_count} episodes</span></td>"
            f"<td>{_ci_svg(report.interval.estimate, report.interval.low, report.interval.high)}"
            f"<span class='ci'>{report.interval.render()}</span></td>"
            f"<td>{_bar_svg(report.mean_score, colour='#38bdf8')}<span class='ci'>"
            f"{report.mean_score * 100:.1f}%</span></td>"
            f"<td class='num'>{report.efficiency:.2f}</td>"
            f"<td class='num'>{report.wasted_rate * 100:.0f}%</td>"
            f"<td class='num'>{recovery}</td>"
            f"<td class='num'>{report.schema_rate * 100:.0f}%</td>"
            f"<td>{verdict}</td></tr>"
        )
    parts.append("</table>")

    parts.append(
        "<h2>Per category <span class='hint'>cell tint: green &ge; 90%, amber &ge; 60%, "
        "red below</span></h2><table><tr><th>category</th>"
    )
    for report in order:
        parts.append(f"<th style='text-align:center'>{html.escape(report.policy)}</th>")
    parts.append("</tr>")
    categories: list[str] = []
    for report in order:
        for stats in report.categories.values():
            if stats.episodes and stats.category not in categories:
                categories.append(stats.category)
    for category in categories:
        parts.append(f"<tr><td>{html.escape(category)}</td>")
        for report in order:
            stats = report.categories.get(category)
            if not stats or not stats.episodes:
                parts.append("<td class='heat muted'>-</td>")
                continue
            rate = stats.success_rate
            span = stats.interval.render() if stats.interval else f"{rate * 100:.0f}%"
            parts.append(
                f"<td class='heat' style='background:{_tint(rate)}' title='95% CI {span}'>"
                f"<span class='heatval' style='color:{_rate_colour(rate)}'>"
                f"{rate * 100:.0f}%</span>"
                f"<span class='heatsub'>{stats.passed}/{stats.episodes}</span></td>"
            )
        parts.append("</tr>")
    parts.append("</table>")

    for report in order:
        parts.append(f"<h2>{html.escape(report.policy)} &mdash; episode detail</h2>")
        rows = _failed_task_rows(report)
        parts.append(
            f"<div class='card'><span class='pill info'>success {report.interval.render()}</span>"
            f"<span class='pill muted'>{report.episode_count} episodes</span>"
            f"<span class='pill muted'>{report.total_calls} tool calls</span>"
            f"<span class='pill muted'>{report.injected_faults} injected faults, "
            f"{report.recovered_faults} recovered</span></div>"
        )
        if not rows:
            parts.append("<p class='pass'>Every episode passed.</p>")
            continue
        parts.append(
            "<table><tr><th>task</th><th>category</th><th class='num'>passed</th>"
            "<th>worst score</th><th>stop</th><th class='num'>steps</th>"
            "<th>failed checks</th></tr>"
        )
        for row in rows[:12]:
            labels = "".join(
                f"<span class='pill fail'>{html.escape(label)}</span>"
                for label in row["labels"][:3]
            )
            if len(row["labels"]) > 3:
                labels += f"<span class='pill muted'>+{len(row['labels']) - 3} more</span>"
            stops = " ".join(_stop_pill(reason) for reason in row["stops"])
            passed_class = "fail" if row["passed"] == 0 else "muted"
            parts.append(
                f"<tr><td><b>{html.escape(row['task_id'])}</b></td>"
                f"<td class='muted nowrap'>{html.escape(row['category'])}</td>"
                f"<td class='num {passed_class}'>{row['passed']}/{row['attempts']}</td>"
                f"<td>{_bar_svg(row['worst'], width=120, height=8)}"
                f"<span class='ci'>{row['worst'] * 100:.0f}%</span></td>"
                f"<td class='nowrap'>{stops}</td>"
                f"<td class='num'>{row['steps']}</td>"
                f"<td>{labels}</td></tr>"
            )
        parts.append("</table>")
        if len(rows) > 12:
            parts.append(
                f"<p class='muted'>{len(rows) - 12} more failing tasks are in results.json.</p>"
            )

    by_name = {report.policy: report for report in order}
    if "scripted" in by_name and "scripted-naive" in by_name:
        good = by_name["scripted"]
        bad = by_name["scripted-naive"]
        parts.append(
            "<h2>Separation check</h2><div class='card'><p class='muted'>The careful "
            "reference policy and the naive baseline run against identical worlds. A "
            "suite that cannot separate them is not measuring anything.</p>"
        )
        parts.append(
            "<table><tr><th>category</th><th>scripted</th><th>scripted-naive</th>"
            "<th>delta</th></tr>"
        )
        for category in categories:
            left = good.categories.get(category)
            right = bad.categories.get(category)
            if not left or not right or not left.episodes or not right.episodes:
                continue
            delta = left.success_rate - right.success_rate
            width = int(round(abs(delta) * 120))
            colour = "#34d399" if delta > 0 else ("#fb7185" if delta < 0 else "#64748b")
            bar = (
                f'<svg width="120" height="8" viewBox="0 0 120 8" role="img" '
                f'aria-label="delta {delta * 100:.0f} points">'
                f'<rect x="0" y="0" width="120" height="8" rx="4" fill="#182337"/>'
                f'<rect x="0" y="0" width="{max(1, width)}" height="8" rx="4" '
                f'fill="{colour}"/></svg>'
            )
            parts.append(
                f"<tr><td>{html.escape(category)}</td>"
                f"<td class='rate'>{left.success_rate * 100:.0f}%</td>"
                f"<td class='rate'>{right.success_rate * 100:.0f}%</td>"
                f"<td>{bar} <span class='rate' style='color:{colour}'>"
                f"{delta * 100:+.0f} pts</span></td></tr>"
            )
        parts.append("</table></div>")

    parts.append(
        f"<footer><span>generated by <b>agent-bench {html.escape(__version__)}</b> "
        f"&middot; results schema v1</span>"
        "<span>re-render: <code>agent-bench report --results results/results.json "
        "--out report.html</code></span></footer>"
    )
    parts.append("</div></body></html>")
    return "\n".join(parts)


def write_html(bundle: RunBundle, path: str) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(html_report(bundle))
        handle.write("\n")


def episode_lines(episodes: Iterable[EpisodeRecord]) -> list[dict[str, Any]]:
    """Flatten episodes for JSONL consumers."""

    return [episode.to_dict() for episode in episodes]
