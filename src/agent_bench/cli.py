"""Command line interface.

Exit codes are part of the contract:

* 0 - the run completed and met every requested threshold
* 1 - the run completed but the quality gate (--fail-under) was not met
* 2 - usage error, bad suite, bad adapter or unreadable input
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import __version__
from .adapters import build_adapter
from .compare import Comparison, compare_payloads, metric_rows
from .compare import render_markdown as render_comparison_markdown
from .errors import AgentBenchError, UsageError
from .metrics import PolicyReport, summarise
from .models import CATEGORIES, CallRecord, CheckOutcome, EpisodeRecord
from .reports import build_bundle, markdown_leaderboard, write_html, write_json
from .runner import run_episode
from .suite import (
    discover_suites,
    resolve_suite,
    scaffold_suite,
    validate_tool_catalogue,
)
from .tools import MOCK_TOOLS, TOOL_SCHEMAS
from .world import FAULT_KINDS

BOLD = "\x1b[1m"
DIM = "\x1b[2m"
RED = "\x1b[31m"
GREEN = "\x1b[32m"
YELLOW = "\x1b[33m"
CYAN = "\x1b[36m"
MAGENTA = "\x1b[35m"
RESET = "\x1b[0m"

DEFAULT_OUT = "results"


# ---------------------------------------------------------------------------
# colour helpers (honour NO_COLOR and non-tty stdout, but FORCE_COLOR wins)
# ---------------------------------------------------------------------------


def colour_enabled(stream: object = None) -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    target = stream if stream is not None else sys.stdout
    return bool(getattr(target, "isatty", lambda: False)())


def unicode_enabled(stream: object = None) -> bool:
    """True when the output stream can carry the box-drawing glyphs we prefer."""

    target = stream if stream is not None else sys.stdout
    encoding = getattr(target, "encoding", None) or "utf-8"
    try:
        "█░─·→×".encode(encoding)
    except (UnicodeEncodeError, LookupError):
        return False
    return True


class Style:
    def __init__(self, enabled: bool, unicode: bool = True) -> None:
        self.enabled = enabled
        self.unicode = unicode
        self.sep = "  ·  " if unicode else "  -  "
        self.times = "×" if unicode else "x"
        self.arrow = "→" if unicode else "->"

    def _wrap(self, text: str, code: str) -> str:
        return f"{code}{text}{RESET}" if self.enabled else text

    def bold(self, text: str) -> str:
        return self._wrap(text, BOLD)

    def dim(self, text: str) -> str:
        return self._wrap(text, DIM)

    def red(self, text: str) -> str:
        return self._wrap(text, RED)

    def green(self, text: str) -> str:
        return self._wrap(text, GREEN)

    def yellow(self, text: str) -> str:
        return self._wrap(text, YELLOW)

    def cyan(self, text: str) -> str:
        return self._wrap(text, CYAN)

    def magenta(self, text: str) -> str:
        return self._wrap(text, MAGENTA)

    def rate(self, value: float) -> str:
        text = f"{value * 100:5.1f}%"
        if value >= 0.9:
            return self.green(text)
        if value >= 0.6:
            return self.yellow(text)
        return self.red(text)

    def rule(self, width: int = 72) -> str:
        return self.dim(("─" if self.unicode else "-") * width)

    def bar(self, value: float, width: int = 16, invert: bool = False) -> str:
        """A block progress bar coloured by traffic-light bands.

        ``invert`` flips the bands for metrics where low is good (wasted calls).
        """

        fill, empty = ("█", "░") if self.unicode else ("#", ".")
        filled = 0 if value <= 0 else max(1, min(width, int(round(value * width))))
        if invert:
            band = self.green if value <= 0.1 else (self.yellow if value <= 0.3 else self.red)
        else:
            band = self.green if value >= 0.9 else (self.yellow if value >= 0.6 else self.red)
        painted = band(fill * filled) if filled else ""
        return painted + self.dim(empty * (width - filled))


def make_style() -> Style:
    return Style(colour_enabled(), unicode_enabled())


# ---------------------------------------------------------------------------
# parser
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-bench",
        description=(
            "Offline, deterministic benchmark for tool-using LLM agents: 17 tasks, "
            "12 tools, injected failures, Wilson intervals and a leaderboard."
        ),
        epilog=(
            "examples:\n"
            "  agent-bench list\n"
            "  agent-bench run --adapter scripted --suite core --repeat 3\n"
            "  agent-bench run --suite core --baseline results/baseline.json\n"
            "  agent-bench compare --base before.json --head after.json\n"
            "  agent-bench report --results results/results.json --out report.html\n"
            "  agent-bench new-task --id my-task --category tool-selection\n"
            "\nexit codes: 0 ok, 1 quality gate failed, 2 usage error"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"agent-bench {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    listing = sub.add_parser("list", help="list bundled suites, tasks and mock tools")
    listing.add_argument("--json", action="store_true", help="emit machine readable JSON")
    listing.add_argument("--tools", action="store_true", help="only show the tool catalogue")

    run = sub.add_parser("run", help="run a suite against one or more adapters")
    run.add_argument(
        "--adapter",
        default="scripted",
        help="scripted (reference + naive personas), naive, or openai "
        "(requires AGENT_BENCH_API_KEY); default: scripted",
    )
    run.add_argument("--suite", default="core", help="bundled suite name or path to a suite JSON")
    run.add_argument("--repeat", type=int, default=1, help="repeat every task N times (default 1)")
    run.add_argument("--seed", type=int, default=0, help="seed recorded with the run (default 0)")
    run.add_argument("--out", default=DEFAULT_OUT, help="output directory (default: results)")
    run.add_argument(
        "--persona",
        choices=("both", "careful", "hasty", "naive"),
        default="both",
        help="which scripted personas to run (default: both = careful + hasty + naive)",
    )
    run.add_argument(
        "--fail-under",
        type=float,
        default=None,
        metavar="RATE",
        help="exit 1 when the leading policy's success rate is below RATE (0..1)",
    )
    run.add_argument("--quiet", action="store_true", help="only print the leaderboard")
    run.add_argument(
        "--baseline",
        default=None,
        metavar="RESULTS",
        help="results.json to compare against; exit 1 when a policy regresses",
    )
    run.add_argument(
        "--tolerance",
        type=float,
        default=0.0,
        metavar="RATE",
        help="allowed success-rate drop for --baseline (0..1, default 0)",
    )
    run.add_argument(
        "--json-only",
        action="store_true",
        help="print the results JSON to stdout instead of tables",
    )

    compare = sub.add_parser("compare", help="diff two results.json runs and gate regressions")
    compare.add_argument("--base", required=True, metavar="RESULTS", help="baseline results.json")
    compare.add_argument(
        "--head",
        default=f"{DEFAULT_OUT}/results.json",
        metavar="RESULTS",
        help="candidate results.json (default: results/results.json)",
    )
    compare.add_argument(
        "--tolerance",
        type=float,
        default=0.0,
        metavar="RATE",
        help="allowed success-rate drop before a policy counts as regressed (default 0)",
    )
    compare.add_argument("--out", default=None, help="also write a Markdown diff to this path")

    report = sub.add_parser("report", help="re-render a report from a results.json")
    report.add_argument(
        "--results", default=f"{DEFAULT_OUT}/results.json", help="path to results.json"
    )
    report.add_argument("--out", default="report.html", help="output .html or .md path")
    report.add_argument("--markdown", action="store_true", help="render Markdown instead of HTML")

    new_task = sub.add_parser("new-task", help="scaffold a new task or suite from the template")
    new_task.add_argument("--id", required=True, help="task id, e.g. find-the-invoice")
    new_task.add_argument(
        "--category", default="tool-selection", choices=CATEGORIES, help="task category"
    )
    new_task.add_argument("--out", default=None, help="file to write (default: stdout)")
    new_task.add_argument("--force", action="store_true", help="overwrite an existing file")
    return parser


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------


def cmd_list(args: argparse.Namespace) -> int:
    style = make_style()
    if args.tools:
        return _print_tools(style, as_json=args.json)
    suites = discover_suites()
    if args.json:
        payload = {
            "version": __version__,
            "suites": [
                {
                    "name": suite["name"],
                    "path": suite["path"],
                    "description": suite["description"],
                    "tasks": [task.to_dict() for task in suite["tasks"]],
                }
                for suite in suites
            ],
            "tools": sorted(TOOL_SCHEMAS),
        }
        print(json.dumps(payload, indent=2))
        return 0

    print(style.bold(f"agent-bench {__version__}") + style.dim("  offline agent evaluation"))
    print(style.rule(72))
    print()
    total = 0
    for suite in suites:
        total += len(suite["tasks"])
        print(
            style.cyan(suite["name"].ljust(8))
            + style.dim(suite["path"].ljust(22))
            + style.bold(f"{len(suite['tasks']):>2} tasks")
            + "  "
            + suite["description"]
        )
        print(style.dim("    " + "task".ljust(28) + "category".ljust(24) + "graders / steps"))
        for task in suite["tasks"]:
            print(
                "    "
                + task.id.ljust(28)
                + style.magenta(task.category.ljust(24))
                + style.dim(f"{len(task.graders)} grader(s), {task.max_steps} steps")
            )
        print()
    print(f"{total} tasks across {len(suites)} suites, {len(MOCK_TOOLS)} mock tools.")
    print(style.dim("next: agent-bench run --adapter scripted --suite core --repeat 3"))
    return 0


def _print_tools(style: Style, as_json: bool = False) -> int:
    if as_json:
        print(json.dumps({name: TOOL_SCHEMAS[name] for name in sorted(TOOL_SCHEMAS)}, indent=2))
        return 0
    print(style.bold(f"{len(TOOL_SCHEMAS)} tools") + style.dim("  (strict JSON schemas)"))
    print(style.rule(72))
    header = "  " + "tool".ljust(14) + "required".ljust(28) + "notes"
    print(style.dim(header))
    for name in sorted(TOOL_SCHEMAS):
        schema = TOOL_SCHEMAS[name]
        required = ", ".join(schema.get("required", [])) or "-"
        note = "terminal action" if name == "finish" else "mock tool"
        print("  " + style.cyan(name.ljust(14)) + required.ljust(28) + style.dim(note))
    print()
    print(style.dim("fault kinds: " + ", ".join(FAULT_KINDS)))
    return 0


def _adapter_names(kind: str, persona: str) -> list[str]:
    if kind == "scripted":
        if persona == "careful":
            return ["scripted"]
        if persona == "hasty":
            return ["hasty"]
        if persona == "naive":
            return ["naive"]
        return ["scripted", "hasty", "naive"]
    if kind == "openai":
        if persona != "both":
            raise UsageError("--persona only applies to --adapter scripted")
        return ["openai"]
    return [kind]


def cmd_run(args: argparse.Namespace) -> int:
    style = make_style()
    validate_tool_catalogue()
    if args.repeat < 1 or args.repeat > 50:
        raise UsageError(f"--repeat must be between 1 and 50 (got {args.repeat})")
    if args.fail_under is not None and not 0.0 <= args.fail_under <= 1.0:
        raise UsageError(f"--fail-under must be between 0 and 1 (got {args.fail_under})")
    if not 0.0 <= args.tolerance <= 1.0:
        raise UsageError(f"--tolerance must be between 0 and 1 (got {args.tolerance})")
    baseline = _load_results(Path(args.baseline)) if args.baseline else None

    suite_name, tasks = resolve_suite(args.suite)
    if baseline is not None and baseline.get("suite") != suite_name:
        raise UsageError(
            f"--baseline suite {baseline.get('suite')!r} does not match suite {suite_name!r}",
            hint="pass a baseline recorded on the same suite",
        )
    adapters = [build_adapter(name) for name in _adapter_names(args.adapter, args.persona)]

    reports: list[PolicyReport] = []
    for adapter in adapters:
        episodes = []
        for repeat in range(args.repeat):
            for task in tasks:
                episodes.append(run_episode(task, adapter, repeat=repeat))
        reports.append(summarise(adapter.name, suite_name, args.repeat, episodes))

    bundle = build_bundle(
        suite=suite_name,
        suite_path=args.suite,
        repeats=args.repeat,
        seed=args.seed,
        reports=reports,
        tasks_total=len(tasks),
    )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(bundle, str(out_dir / "results.json"))
    (out_dir / "leaderboard.md").write_text(
        markdown_leaderboard(bundle) + "\n", encoding="utf-8", newline="\n"
    )
    write_html(bundle, str(out_dir / "report.html"))

    if args.json_only:
        print(json.dumps(bundle.to_dict(), indent=2))
    else:
        _render_run(style, bundle, tasks, quiet=args.quiet)
        print(
            style.dim(
                f"wrote {out_dir / 'results.json'}, {out_dir / 'leaderboard.md'}, "
                f"{out_dir / 'report.html'}"
            )
        )

    exit_code = 0
    leading = bundle.ordered()[0]
    if args.fail_under is not None and leading.success_rate < args.fail_under:
        if not args.json_only:
            print(
                style.red(
                    f"quality gate failed: {leading.policy} scored "
                    f"{leading.success_rate * 100:.1f}% < {args.fail_under * 100:.1f}%"
                )
            )
        exit_code = 1
    if baseline is not None:
        comparison = compare_payloads(
            baseline, bundle.to_dict(), Path(args.baseline).as_posix(), "current run"
        )
        if not args.json_only:
            _render_baseline_check(style, comparison, args.tolerance)
        if comparison.regressions(args.tolerance):
            exit_code = 1
    return exit_code


def _recovery_text(report: PolicyReport) -> str:
    return f"{report.recovery_rate * 100:.0f}%" if report.injected_faults else "n/a"


def _recovery_colour(style: Style, report: PolicyReport) -> str:
    """Green when every injected fault was recovered, red when none were."""

    if not report.injected_faults:
        return style.dim("n/a")
    text = _recovery_text(report)
    if report.recovery_rate >= 0.99:
        return style.green(text)
    if report.recovery_rate > 0:
        return style.yellow(text)
    return style.red(text)


def _render_run(style: Style, bundle, tasks, quiet: bool = False) -> None:
    print(style.rule(72))
    print(
        style.bold(f"agent-bench {__version__}")
        + style.dim(style.sep)
        + "suite "
        + style.cyan(bundle.suite)
        + f" ({len(tasks)} tasks)"
        + style.dim(style.sep)
        + f"{style.times}{bundle.repeats}"
        + style.dim(f"{style.sep}seed {bundle.seed}")
    )
    print(style.rule(72))
    print()

    if not quiet:
        for report in bundle.ordered():
            print(style.bold(report.policy) + style.dim(f"  {report.episode_count} episodes"))
            print(
                "  success   "
                + style.bar(report.success_rate, 18)
                + " "
                + style.rate(report.success_rate)
                + style.dim(
                    f"  CI [{report.interval.low * 100:.1f}, {report.interval.high * 100:.1f}]"
                )
                + style.dim("   mean ")
                + f"{report.mean_score * 100:.1f}%"
            )
            print(
                "  cost      "
                + f"{report.efficiency:.2f} calls/task"
                + style.dim("   wasted ")
                + style.bar(report.wasted_rate, 10, invert=True)
                + f" {report.wasted_rate * 100:.1f}%"
                + style.dim("   recovery ")
                + _recovery_colour(style, report)
                + style.dim("   schema ")
                + f"{report.schema_rate * 100:.1f}%"
            )
            failed = [episode for episode in report.episodes if not episode.passed]
            seen_ids: set[str] = set()
            unique_failed = [
                episode
                for episode in failed
                if not (episode.task_id in seen_ids or seen_ids.add(episode.task_id))
            ]
            for episode in unique_failed[:3]:
                labels = "; ".join(check.label for check in episode.checks if not check.passed)
                labels = "; ".join(labels.split("; ")[:2])
                print(style.dim("  missed  ") + style.red(episode.task_id.ljust(26)) + labels)
            if len(unique_failed) > 3:
                print(style.dim(f"  ... {len(unique_failed) - 3} more failing tasks"))
            print()

    print(style.bold("leaderboard"))
    print(
        style.dim(
            "  "
            + "#".ljust(3)
            + "policy".ljust(16)
            + "success".ljust(19)
            + "95% CI".ljust(13)
            + "mean".rjust(7)
            + "calls".rjust(7)
            + "wasted".rjust(8)
            + "recov".rjust(7)
        )
    )
    for index, report in enumerate(bundle.ordered(), start=1):
        print(
            "  "
            + str(index).ljust(3)
            + report.policy[:15].ljust(16)
            + style.bar(report.success_rate, 12)
            + " "
            + style.rate(report.success_rate)
            + style.dim(f" [{report.interval.low * 100:4.1f},{report.interval.high * 100:5.1f}]")
            + f"{report.mean_score * 100:6.1f}%"
            + f" {report.efficiency:5.2f}"
            + f" {report.wasted_rate * 100:6.1f}%"
            + f"{_recovery_text(report):>7}"
        )
    print()

    if len(bundle.reports) > 1:
        ordered = bundle.ordered()
        best, worst = ordered[0], ordered[-1]
        gap = (best.success_rate - worst.success_rate) * 100
        verdict = style.green("discriminates") if gap >= 20 else style.yellow("weak separation")
        print(
            "separation: "
            + verdict
            + f"  {best.policy} {best.success_rate * 100:.0f}% vs "
            + f"{worst.policy} {worst.success_rate * 100:.0f}% "
            + style.dim(f"({gap:+.0f} points)")
        )
    print(style.dim("exit codes: 0 ok, 1 quality gate failed, 2 usage error"))


def _delta(
    style: Style, value: float, good_when_positive: bool = True, suffix: str = " pts"
) -> str:
    """Coloured signed delta; green when the sign points the good way."""

    text = f"{value * 100:+.1f}{suffix}" if suffix == " pts" else f"{value:+.2f}"
    if abs(value) <= 1e-9:
        return style.dim(text)
    good = value > 0 if good_when_positive else value < 0
    return style.green(text) if good else style.red(text)


def _verdict_tag(style: Style, entry, tolerance: float) -> str:
    if not entry.paired:
        return style.yellow("[added]") if entry.base is None else style.yellow("[removed]")
    if entry.regressed(tolerance):
        return style.red("[regressed]")
    if entry.improved():
        return style.green("[improved]")
    return style.dim("[unchanged]")


def _render_compare(style: Style, comparison: Comparison, tolerance: float) -> None:
    """Full side-by-side rendering used by the ``compare`` command."""

    print(style.rule(72))
    print(style.bold("agent-bench compare"))
    print(style.rule(72))
    print(
        style.dim("  base  ")
        + comparison.base_label
        + style.dim(
            f"  suite {comparison.base_suite}, {comparison.base_tasks} tasks, "
            f"{style.times}{comparison.base_repeats}"
        )
    )
    print(
        style.dim("  head  ")
        + comparison.head_label
        + style.dim(
            f"  suite {comparison.head_suite}, {comparison.head_tasks} tasks, "
            f"{style.times}{comparison.head_repeats}"
        )
    )
    if not comparison.suites_match:
        print(
            style.yellow("  note  ")
            + f"suites differ ({comparison.base_suite} vs {comparison.head_suite}); "
            "treat the diff as informational"
        )
    print()

    for entry in comparison.policies:
        tag = _verdict_tag(style, entry, tolerance)
        if not entry.paired:
            present = entry.head if entry.head is not None else entry.base
            assert present is not None
            side = "head only" if entry.base is None else "base only"
            print(
                "  "
                + entry.policy.ljust(18)
                + style.dim(f"{side}  ")
                + f"success {float(present.get('success_rate', 0.0)) * 100:.1f}%  "
                + tag
            )
            continue
        assert entry.base is not None and entry.head is not None
        rows = {row.key: row for row in metric_rows(entry.base, entry.head)}
        success = rows["success_rate"]
        mean = rows["mean_score"]
        calls = rows["efficiency"]
        wasted = rows["wasted_rate"]
        recovery = rows["recovery_rate"]
        print("  " + entry.policy.ljust(18) + tag)
        print(
            style.dim("    success  ")
            + f"{success.render(success.base)} {style.arrow} {success.render(success.head)}  "
            + _delta(style, success.delta)
            + style.dim("   mean  ")
            + f"{mean.render(mean.base)} {style.arrow} {mean.render(mean.head)}  "
            + _delta(style, mean.delta)
        )
        print(
            style.dim("    cost     ")
            + f"{calls.render(calls.base)} {style.arrow} {calls.render(calls.head)} calls  "
            + _delta(style, calls.delta, good_when_positive=False, suffix="")
            + style.dim("   wasted  ")
            + f"{wasted.render(wasted.base)} {style.arrow} {wasted.render(wasted.head)}  "
            + _delta(style, wasted.delta, good_when_positive=False)
            + style.dim("   recovery  ")
            + f"{recovery.render(recovery.base)} {style.arrow} {recovery.render(recovery.head)}"
        )
        for change in entry.changed_categories():
            print(
                style.dim("    category       ")
                + change.category.ljust(24)
                + f"{change.base_rate * 100:.0f}% {style.arrow} {change.head_rate * 100:.0f}%  "
                + _delta(style, change.delta)
            )
    print()

    regressed = comparison.regressions(tolerance)
    if regressed:
        print(
            style.red(
                f"verdict: {len(regressed)} policy regression(s) beyond {tolerance * 100:.1f} pts"
            )
        )
        for entry in regressed:
            delta = entry.success_delta() or 0.0
            print("  " + style.red(entry.policy.ljust(18)) + style.red(f"{delta * 100:+.1f} pts"))
    else:
        print(
            style.green("verdict: no regression")
            + style.dim(f"  (tolerance {tolerance * 100:.1f} pts)")
        )


def _render_baseline_check(style: Style, comparison: Comparison, tolerance: float) -> None:
    """Compact one-screen baseline diff printed at the end of ``run --baseline``."""

    print()
    print(style.bold("baseline") + style.dim(f"  {comparison.base_label}  vs  current run"))
    for entry in comparison.policies:
        tag = _verdict_tag(style, entry, tolerance)
        if not entry.paired:
            print(
                "  "
                + entry.policy.ljust(18)
                + style.dim("not in baseline" if entry.base is None else "not in this run")
                + "  "
                + tag
            )
            continue
        delta = entry.success_delta() or 0.0
        assert entry.base is not None and entry.head is not None
        print(
            "  "
            + entry.policy.ljust(18)
            + f"{float(entry.base.get('success_rate', 0.0)) * 100:5.1f}% {style.arrow} "
            + f"{float(entry.head.get('success_rate', 0.0)) * 100:5.1f}%  "
            + _delta(style, delta)
            + "  "
            + tag
        )
        for change in entry.changed_categories():
            print(
                style.dim("    category  ")
                + change.category.ljust(24)
                + f"{change.base_rate * 100:.0f}% {style.arrow} {change.head_rate * 100:.0f}%  "
                + _delta(style, change.delta)
            )
    regressed = comparison.regressions(tolerance)
    if regressed:
        print(
            style.red(
                f"baseline gate failed: {len(regressed)} policy regression(s) beyond "
                f"{tolerance * 100:.1f} pts"
            )
        )
    else:
        print(
            style.green("baseline gate passed")
            + style.dim(f"  (tolerance {tolerance * 100:.1f} pts)")
        )


def _load_results(path: Path) -> dict:
    """Read a results.json, turning every failure into an actionable usage error."""

    if not path.exists():
        raise UsageError(
            f"results file not found: {path}",
            hint="run 'agent-bench run' first, or pass the right path",
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise UsageError(f"{path} is not valid JSON: {exc}") from exc
    if (
        not isinstance(payload, dict)
        or payload.get("tool") != "agent-bench"
        or "policies" not in payload
    ):
        raise UsageError(f"{path} does not look like an agent-bench results file")
    return payload


def cmd_compare(args: argparse.Namespace) -> int:
    style = make_style()
    if not 0.0 <= args.tolerance <= 1.0:
        raise UsageError(f"--tolerance must be between 0 and 1 (got {args.tolerance})")
    base_path = Path(args.base)
    head_path = Path(args.head)
    comparison = compare_payloads(
        _load_results(base_path),
        _load_results(head_path),
        base_path.as_posix(),
        head_path.as_posix(),
    )
    _render_compare(style, comparison, args.tolerance)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            render_comparison_markdown(comparison, args.tolerance) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        print(style.green("wrote ") + str(out))
    return 1 if comparison.regressions(args.tolerance) else 0


def cmd_report(args: argparse.Namespace) -> int:
    style = make_style()
    path = Path(args.results)
    payload = _load_results(path)

    bundle = _bundle_from_payload(payload)
    out = Path(args.out)
    if args.markdown or out.suffix.lower() == ".md":
        out.write_text(markdown_leaderboard(bundle) + "\n", encoding="utf-8", newline="\n")
    else:
        write_html(bundle, str(out))
    print(style.green("wrote ") + str(out))
    return 0


def _call_from_payload(call: dict) -> CallRecord:
    return CallRecord(
        index=int(call.get("index", 0)),
        tool=str(call.get("tool", "")),
        args=dict(call.get("args", {}) or {}),
        ok=bool(call.get("ok", False)),
        output=call.get("output"),
        error=call.get("error"),
        error_kind=call.get("error_kind"),
        fault_injected=bool(call.get("fault_injected", False)),
        ticks=int(call.get("ticks", 0)),
    )


def _check_from_payload(check: dict) -> CheckOutcome:
    return CheckOutcome(
        kind=str(check.get("kind", "")),
        label=str(check.get("label", "")),
        passed=bool(check.get("passed", False)),
        weight=float(check.get("weight", 1.0)),
        detail=str(check.get("detail", "")),
    )


def _bundle_from_payload(payload: dict) -> object:
    """Rebuild a RunBundle from a results.json without re-running anything.

    The tool-call log is rebuilt too: total calls, wasted rate and schema
    violations are derived from it, so dropping it would make a re-rendered
    report disagree with the run that produced the results file.
    """

    from .metrics import CategoryStats, Interval
    from .reports import RunBundle

    reports: list[PolicyReport] = []
    episodes = payload.get("episodes", [])
    for entry in payload.get("policies", []):
        report = PolicyReport(
            policy=entry["policy"],
            suite=entry["suite"],
            repeats=entry["repeats"],
        )
        for item in episodes:
            if item["policy"] != entry["policy"]:
                continue
            report.episodes.append(
                EpisodeRecord(
                    task_id=item["task_id"],
                    category=item["category"],
                    repeat=item["repeat"],
                    policy=item["policy"],
                    answer=item["answer"],
                    stop_reason=item["stop_reason"],
                    score=item["score"],
                    passed=item["passed"],
                    steps=item["steps"],
                    calls=[_call_from_payload(call) for call in item.get("calls", [])],
                    checks=[_check_from_payload(check) for check in item.get("checks", [])],
                    recovered_faults=item.get("recovered_faults", 0),
                    injected_faults=item.get("injected_faults", 0),
                    claimed_tools=item.get("claimed_tools", []),
                )
            )
        report.categories = {}
        for stats in entry.get("categories", []):
            interval = stats.get("ci") or {}
            report.categories[stats["category"]] = CategoryStats(
                category=stats["category"],
                episodes=stats["episodes"],
                passed=stats["passed"],
                calls=stats.get("calls", 0),
                failed_calls=stats.get("wasted_calls", 0),
                interval=Interval(
                    successes=interval.get("successes", 0),
                    total=interval.get("total", 0),
                    low=interval.get("low", 0.0),
                    high=interval.get("high", 0.0),
                    estimate=interval.get("estimate", 0.0),
                ),
            )
        reports.append(report)

    return RunBundle(
        suite=payload.get("suite", "unknown"),
        suite_path=payload.get("suite_path", ""),
        repeats=payload.get("repeats", 1),
        seed=payload.get("seed", 0),
        started_at=payload.get("started_at", ""),
        reports=reports,
        tasks_total=payload.get("tasks", 0),
    )


def cmd_new_task(args: argparse.Namespace) -> int:
    if not args.id or not all(ch.isalnum() or ch in "-_" for ch in args.id):
        raise UsageError(
            f"task id {args.id!r} must be alphanumeric, '-' or '_'",
            hint="for example: --id find-the-invoice",
        )
    suite = scaffold_suite(args.id, args.category)
    text = json.dumps(suite, indent=2, ensure_ascii=False) + "\n"
    if args.out is None:
        sys.stdout.write(text)
        return 0
    out = Path(args.out)
    if out.exists() and not args.force:
        raise UsageError(
            f"{out} already exists",
            hint="pass --force to overwrite it",
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    style = make_style()
    print(style.green("scaffolded ") + str(out))
    print(
        style.dim(
            f"next: edit intent.steps + graders, then run --suite {out.as_posix()} --repeat 1"
        )
    )
    return 0


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return 0
    handlers = {
        "list": cmd_list,
        "run": cmd_run,
        "compare": cmd_compare,
        "report": cmd_report,
        "new-task": cmd_new_task,
    }
    try:
        return handlers[args.command](args)
    except AgentBenchError as exc:
        print(exc.render(), file=sys.stderr)
        return exc.exit_code
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except BrokenPipeError:
        return 0
    except Exception as exc:  # pragma: no cover - last resort, never a bare traceback
        print(
            f"error [internal]: {type(exc).__name__}: {exc}\n"
            "  hint: this is a bug; please report it with the command you ran",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
