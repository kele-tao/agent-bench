"""Compare two results.json documents and flag regressions.

The comparison works on the serialised `results.json` payload, not on live
reports: a baseline is committed once and compared against later runs without
re-running anything. Only policies present in both documents are gated; a policy
that exists on one side only is reported as added or removed.

A regression is a drop in task success rate larger than the caller's tolerance
(expressed as a fraction of tasks, so ``0.05`` means five points). Cost metrics
are reported alongside but never gate, because a policy that reaches the same
score with fewer calls has not regressed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class CategoryDelta:
    """Success-rate change for one behaviour category under one policy."""

    category: str
    base_rate: float
    head_rate: float
    base_episodes: int
    head_episodes: int

    @property
    def delta(self) -> float:
        return self.head_rate - self.base_rate

    @property
    def changed(self) -> bool:
        return abs(self.delta) > 1e-9


@dataclass
class MetricRow:
    """One metric for one policy, measured on both sides of the comparison."""

    key: str
    label: str
    base: float
    head: float
    higher_is_better: bool
    percent: bool = True
    available: bool = True

    @property
    def delta(self) -> float:
        return self.head - self.base

    @property
    def direction(self) -> str:
        """One of ``improved``, ``regressed`` or ``unchanged``."""

        if not self.available or abs(self.delta) <= 1e-9:
            return "unchanged"
        better = self.delta > 0 if self.higher_is_better else self.delta < 0
        return "improved" if better else "regressed"

    def render(self, value: float) -> str:
        if not self.available:
            return "n/a"
        return f"{value * 100:.1f}%" if self.percent else f"{value:.2f}"


def metric_rows(base: dict[str, Any], head: dict[str, Any]) -> list[MetricRow]:
    """The five headline metrics factored out of two policy payloads."""

    return [
        MetricRow(
            "success_rate",
            "task success",
            float(base.get("success_rate", 0.0)),
            float(head.get("success_rate", 0.0)),
            True,
        ),
        MetricRow(
            "mean_score",
            "mean score",
            float(base.get("mean_score", 0.0)),
            float(head.get("mean_score", 0.0)),
            True,
        ),
        MetricRow(
            "efficiency",
            "calls/episode",
            float(base.get("efficiency", 0.0)),
            float(head.get("efficiency", 0.0)),
            False,
            percent=False,
        ),
        MetricRow(
            "wasted_rate",
            "wasted",
            float(base.get("wasted_rate", 0.0)),
            float(head.get("wasted_rate", 0.0)),
            False,
        ),
        MetricRow(
            "recovery_rate",
            "recovery",
            float(base.get("recovery_rate", 0.0)),
            float(head.get("recovery_rate", 0.0)),
            True,
            available=bool(base.get("injected_faults") or head.get("injected_faults")),
        ),
    ]


@dataclass
class PolicyComparison:
    """A policy as seen in the baseline and in the candidate run."""

    policy: str
    base: dict[str, Any] | None
    head: dict[str, Any] | None
    categories: list[CategoryDelta] = field(default_factory=list)

    @property
    def paired(self) -> bool:
        return self.base is not None and self.head is not None

    def success_delta(self) -> float | None:
        if not self.paired:
            return None
        assert self.base is not None and self.head is not None
        return float(self.head.get("success_rate", 0.0)) - float(self.base.get("success_rate", 0.0))

    def regressed(self, tolerance: float = 0.0) -> bool:
        delta = self.success_delta()
        return delta is not None and delta < -tolerance - 1e-9

    def improved(self) -> bool:
        delta = self.success_delta()
        return delta is not None and delta > 1e-9

    def changed_categories(self) -> list[CategoryDelta]:
        return [change for change in self.categories if change.changed]


@dataclass
class Comparison:
    base_label: str
    head_label: str
    base_suite: str
    head_suite: str
    base_tasks: int
    head_tasks: int
    base_repeats: int
    head_repeats: int
    policies: list[PolicyComparison]

    @property
    def suites_match(self) -> bool:
        return self.base_suite == self.head_suite

    def paired(self) -> list[PolicyComparison]:
        return [entry for entry in self.policies if entry.paired]

    def added(self) -> list[PolicyComparison]:
        return [entry for entry in self.policies if entry.base is None]

    def removed(self) -> list[PolicyComparison]:
        return [entry for entry in self.policies if entry.head is None]

    def regressions(self, tolerance: float = 0.0) -> list[PolicyComparison]:
        return [entry for entry in self.paired() if entry.regressed(tolerance)]


def _category_rates(policy: dict[str, Any]) -> dict[str, tuple[float, int]]:
    rates: dict[str, tuple[float, int]] = {}
    for stats in policy.get("categories", []) or []:
        episodes = int(stats.get("episodes", 0))
        if episodes:
            rates[stats["category"]] = (float(stats.get("success_rate", 0.0)), episodes)
    return rates


def _policy_index(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        entry["policy"]: entry
        for entry in payload.get("policies", []) or []
        if isinstance(entry, dict) and "policy" in entry
    }


def compare_payloads(
    base: dict[str, Any], head: dict[str, Any], base_label: str = "base", head_label: str = "head"
) -> Comparison:
    """Build the structured diff of two results.json payloads."""

    base_index = _policy_index(base)
    head_index = _policy_index(head)
    order = list(head_index) + [name for name in base_index if name not in head_index]

    policies: list[PolicyComparison] = []
    for name in order:
        base_entry = base_index.get(name)
        head_entry = head_index.get(name)
        changes: list[CategoryDelta] = []
        if base_entry is not None and head_entry is not None:
            base_rates = _category_rates(base_entry)
            head_rates = _category_rates(head_entry)
            seen: list[str] = list(base_rates) + [
                category for category in head_rates if category not in base_rates
            ]
            for category in seen:
                base_rate, base_eps = base_rates.get(category, (0.0, 0))
                head_rate, head_eps = head_rates.get(category, (0.0, 0))
                if base_eps and head_eps:
                    changes.append(
                        CategoryDelta(category, base_rate, head_rate, base_eps, head_eps)
                    )
        policies.append(PolicyComparison(name, base_entry, head_entry, changes))

    return Comparison(
        base_label=base_label,
        head_label=head_label,
        base_suite=str(base.get("suite", "unknown")),
        head_suite=str(head.get("suite", "unknown")),
        base_tasks=int(base.get("tasks", 0)),
        head_tasks=int(head.get("tasks", 0)),
        base_repeats=int(base.get("repeats", 1)),
        head_repeats=int(head.get("repeats", 1)),
        policies=policies,
    )


def _verdict(entry: PolicyComparison, tolerance: float) -> str:
    if not entry.paired:
        return "added" if entry.base is None else "removed"
    if entry.regressed(tolerance):
        return "regressed"
    if entry.improved():
        return "improved"
    return "unchanged"


def render_markdown(comparison: Comparison, tolerance: float = 0.0) -> str:
    """A GitHub-flavoured diff table for CI logs and pull request comments."""

    lines: list[str] = ["# agent-bench comparison", ""]
    lines.append(
        f"Baseline `{comparison.base_label}` (suite `{comparison.base_suite}`, "
        f"{comparison.base_tasks} tasks, x{comparison.base_repeats}) vs "
        f"`{comparison.head_label}` (suite `{comparison.head_suite}`, "
        f"{comparison.head_tasks} tasks, x{comparison.head_repeats})."
    )
    lines.append("")
    lines.append("| policy | metric | base | head | delta | direction |")
    lines.append("|--------|--------|------|------|-------|-----------|")
    for entry in comparison.paired():
        assert entry.base is not None and entry.head is not None
        for row in metric_rows(entry.base, entry.head):
            if not row.available:
                delta = "n/a"
            elif row.percent:
                delta = f"{row.delta * 100:+.1f} pts"
            else:
                delta = f"{row.delta:+.2f}"
            lines.append(
                f"| {entry.policy} | {row.label} | {row.render(row.base)} | "
                f"{row.render(row.head)} | {delta} | {row.direction} |"
            )
    lines.append("")
    changed = [entry for entry in comparison.paired() if entry.changed_categories()]
    if changed:
        lines.append("## Category changes")
        lines.append("")
        lines.append("| policy | category | base | head | delta |")
        lines.append("|--------|----------|------|------|-------|")
        for entry in changed:
            for change in entry.changed_categories():
                lines.append(
                    f"| {entry.policy} | {change.category} | "
                    f"{change.base_rate * 100:.0f}% | {change.head_rate * 100:.0f}% | "
                    f"{change.delta * 100:+.0f} pts |"
                )
        lines.append("")
    regressions = comparison.regressions(tolerance)
    if regressions:
        names = ", ".join(entry.policy for entry in regressions)
        lines.append(f"**Regressed** (tolerance {tolerance * 100:.1f} pts): {names}")
    else:
        lines.append(f"**No regression** (tolerance {tolerance * 100:.1f} pts).")
    lines.append("")
    return "\n".join(lines)
