# ECE-473 Final Project

Men's tennis forecasting and evaluation, with Josh's historical data pipeline
integrated into Emma's model and Lucy's baselines.

From this directory:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python M1/scripts/check_data_integration.py
python M2/scripts/check_handoff.py --dataset historical
python M2/scripts/check_handoff.py --dataset paris
```

See [the forecasting guide](M1/FORECASTING_README.md) for the model,
[the historical pipeline guide](M1/DATA_PIPELINE_README.md) for cleaning,
and [Josh's completed milestone report](M2/MILESTONE_REPORT.md) for coverage,
results, and limitations. The new results are in `M2/results/`; the original
M1 results are retained as historical reference.
