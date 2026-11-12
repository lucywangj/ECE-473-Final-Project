# Paris 2026 data provenance

Official draw, match identities, scheduled dates, results and summary statistics:
[Rolex Paris Masters / Fédération Française de Tennis](https://www.rolexparismasters.com/en/draws/).

Recorded score-sequence data:
[TennisRace.ai, Paris Masters 2026](https://www.tennisrace.ai/tournament/paris-atp-2026).
Each match snapshot retains the precise match URL, response hash, retrieval
information, point-difference series, game boundaries and displayed set scores.
These are numerical extracts for the private academic project; no source
photographs, prose articles or third-party forecast probabilities are included.

Transformations: extract point winners from unit differences in the cumulative
point margin; replay scores; normalize player names; orient player1 by the first
server; reconcile with official totals; exclude inconsistent and nonstandard
settlements; export pre-point tables. See coverage.csv and quality_report.json.

The Paris sources retain their own rights. This dataset is not represented as
covered by the separate MCP CC BY-NC-SA 4.0 license. The unchanged historical
MCP attribution remains in data/processed/ATTRIBUTION.md. Neither source
endorses the transformations or the forecasting results.
