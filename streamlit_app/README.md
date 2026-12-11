# FundOpt — Portfolio Research Lab

A Streamlit dashboard for the CSE PPO Agent V2 research project. Six interactive workspaces: overview, performance analytics, allocations, agent diagnostics, historical replay, research & validation. Real saved experiment data only. No new training, checkpoint loading, inference, live trading or network data fetches. The replay rescales historical NAV trajectories, not a new backtest or new allocation policy.

## Install locally (macOS / Linux)

Copy the `streamlit_app/` directory to your existing repo root; keep all existing model files and dashboards. Alternatively, the directory works standalone because it includes a read-only reference snapshot of the V2 outputs. Use Python 3.11 or 3.12 for a new dashboard environment. From the repository root:

```bash
python3 -m venv .venv-dashboard
source .venv-dashboard/bin/activate
python -m pip install -r streamlit_app/requirements.txt
python -m unittest discover -s streamlit_app -p 'test_dashboard.py' -v
python -m unittest discover -s streamlit_app -p 'test_ui.py' -v
cd streamlit_app
python -m streamlit run app.py
```

Open http://localhost:8501. Running inside `streamlit_app` loads its `.streamlit/config.toml` on local Streamlit. Paths in the app are resolved relative to the source file, independent of current working directory. If you already have a compatible Python virtual environment, activate it instead of creating a new one. The original model training requirements remain untouched.

## Data sources

The sidebar offers the bundled reference experiment, `../my_results/` if present, and `../outputs/` if present. The local `my_results` source is preferred when present. Select another source explicitly if required; invalid/incomplete sources stop with an error, not a silent data substitution. Click Refresh saved results after training. The app uses file metadata to invalidate cached data when files change. The bundled data is copied from the supplied V2 outputs, not fabricated. It includes 482 test observations, six seed-level runs, training traces, forecast errors/audit, validation, fee sensitivity and experiment configuration. No raw workbook, checkpoints or private credentials are included in this dashboard-only package.

## Streamlit Community Cloud

1. Add `streamlit_app/` (including hidden `.streamlit/config.toml` and `data/`) to your GitHub repository. Review all research files for publication permission before committing; dashboard export features make the saved data accessible to app viewers. Do not commit `.venv-dashboard`, caches, secrets or unapproved private data. You do not need to publish raw stock data/checkpoints to host this dashboard; use a dashboard-only repo if necessary.
2. Visit https://share.streamlit.io and choose Create app, then select the repository and branch (e.g. `main`).
3. Set the main file path to `streamlit_app/app.py`. If using the dashboard folder contents as a standalone repo root, use `app.py` instead.
4. In Advanced settings, select Python 3.12, then deploy. The app-level `requirements.txt` is found before the existing root training requirements, so PyTorch and Jupyter need not be installed. The app-level theme is in `streamlit_app/.streamlit/config.toml`. If cloud theme overrides occur, merge this theme into the repo root `.streamlit/config.toml` without deleting existing settings.
5. Verify the deployed URL and all six pages. Free hosting has resource and availability limits. No account or deployment is created by this package.

Official docs: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy ; https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies

## Interpretation

Mean metrics are arithmetic means across seed-level results. Mean NAV is a descriptive trajectory, not a real policy. Allocation view requires an individual seed. Full-period cards are not recalculated on date filters; replay returns use the chosen historical window. Drawdown charts use running peak from the full period. Forecast errors concern cumulative 3-observation log returns. Replayed figures are historical simulated results, not financial advice or forecasts. The 2023–2024 window was previously examined in V1, so independent validation remains necessary. The paper-inspired PPO V2 is not an exact replication of the original Q-network study.

## Tests and verification

`TEST_RESULTS.txt` records the current local verification: 8 data/chart tests and 1 Streamlit AppTest page-navigation test pass. The real server was also started locally and its `/_stcore/health` endpoint returned `ok`. The available verification interpreter was Python 3.9, so it used Streamlit 1.42.2 for the smoke run; deployment remains pinned to Streamlit 1.50.0 and Python 3.12 in `requirements.txt`. The CSS is responsive-oriented; perform a final desktop/mobile visual inspection after launching the app before deployment. The application does not claim to implement live inference.
