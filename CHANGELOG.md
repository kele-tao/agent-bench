# Changelog

All notable changes to agent-bench are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.1.0] - 2026-12-23

### Added

- `agent-bench compare --base before.json --head after.json`: a side-by-side diff
  of two `results.json` files per policy (success rate, mean score, calls per
  episode, wasted rate, recovery), per-category changes, and an optional
  Markdown diff via `--out`. Exits **1** when a paired policy drops in task
  success rate beyond `--tolerance`.
- `agent-bench run --baseline results.json [--tolerance RATE]`: the same
  regression gate at the end of a run, so CI can fail a commit against a
  committed baseline instead of only a fixed threshold.
- Terminal rendering: ruled header and aligned leaderboard, block progress bars
  for success and wasted rates, traffic-light recovery and cost colouring. Bars
  fall back to ASCII glyphs when the console encoding cannot carry them.
- HTML report: KPI summary cards, a separation verdict badge, a tinted
  per-category matrix (green >= 90%, amber >= 60%, red below), a per-category
  separation table, and failing tasks grouped across repeats with check pills.

### Changed

- `report` and `compare` share one result-file loader with the same friendly
  usage errors for missing, malformed or foreign files.
- The whole source tree is formatted with `ruff format`; `ruff check` and the
  formatter both pass on the published tree.

### Fixed

- `docs/ARCHITECTURE.md` code fences rendered as literal `@BT@` markers.
- The README and architecture diagram claimed 18 grader kinds; the grader runner
  registers 20 strict kinds (14 of them used by the bundled suites).

## [1.0.0] - 2026-11-23

### Added

- 17 deterministic tasks across 8 categories: `suites/core.json` (12) and
  `suites/hard.json` (5).
- 12 mock tools with strict JSON schemas, a seeded in-memory filesystem, mock
  HTTP APIs and an exact decimal calculator.
- Fault injection: timeouts, HTTP 500 responses and malformed JSON payloads,
  configured per task so recovery behaviour is measurable.
- `ScriptedAdapter` with two personas (careful reference policy, naive
  baseline) for offline CI runs, plus an optional OpenAI-compatible adapter.
- Metrics with Wilson 95% confidence intervals, per-category breakdown, wasted
  calls, schema violations, recovery rate and steps-to-solution.
- Anti-hallucination checks: claimed tool calls must have happened and factual
  tokens in the answer must be grounded in tool output.
- Markdown leaderboard and a self-contained HTML report with inline SVG charts.
- `agent-bench list`, `run`, `report` and `new-task` commands.
