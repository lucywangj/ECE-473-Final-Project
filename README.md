# ECE-473 Final Project

Men's tennis forecasting and evaluation, with Josh's historical data pipeline
integrated into Emma's model and Lucy's baselines.

Start with [Josh's data pipeline guide](M1/DATA_PIPELINE_README.md).
The delivered archive includes the processed dataset in `data/processed/`.

From this directory:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python M1/scripts/check_data_integration.py
```

See [the forecasting guide](M1/FORECASTING_README.md) for the model and
[the progress-report paragraph](M1/JOSH_PROGRESS_REPORT.md) for Josh's writeup.
