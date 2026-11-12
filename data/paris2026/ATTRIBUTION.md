# Derived dataset attribution

Source: Tennis Abstract Match Charting Project, Jeff Sackmann and contributors.
https://github.com/JeffSackmann/tennis_MatchChartingProject

Source commit: see source file hashes.

The source data and this derived dataset are licensed under Creative Commons
Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0):
https://creativecommons.org/licenses/by-nc-sa/4.0/

Changes: normalized metadata, deduplicated modeled records, validated score
progression, classified special point codes, reconciled charted serve counts
with aggregate totals, and exported project-specific tables. The source does
not endorse these changes. See quality_report.json, audit.csv and
M1/DATA_PIPELINE_README.md for processing details.

These matches were read from the charting pages at https://www.tennisabstract.com/charting/ (same project and licence) before
their release in the GitHub repository. Point winners are inferred from the
score sequence; see M1/paris_forecast/tennisabstract.py.
