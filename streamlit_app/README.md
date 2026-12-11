# FundOpt — Portfolio Research Lab

A Streamlit dashboard for the CSE PPO Agent V2 research project. Seven workspaces: overview, performance analytics, allocations, agent diagnostics, historical replay, research & validation, and AI Portfolio Optimizer. The first six use saved research artifacts; the optimizer loads trusted repository checkpoints for deterministic CPU inference on held-out historical dates. There is no retraining, live trading or network data fetch.

## Install locally (macOS / Linux)

Copy the `streamlit_app/` directory to your existing repo root; keep all existing model files and dashboards. Alternatively, the directory works standalone because it includes a read-only reference snapshot of the V2 outputs. Use Python 3.11 or 3.12 for a new dashboard environment. From the repository root:

```bash
python3 -m venv .venv-dashboard
source .venv-dashboard/bin/activate
python -m pip install -r streamlit_app/requirements.txt
python -m unittest discover -s streamlit_app -p 'test_dashboard.py' -v
python -m unittest discover -s streamlit_app -p 'test_ui.py' -v
python -m unittest discover -s streamlit_app -p 'test_inference.py' -v
cd streamlit_app
python -m streamlit run app.py
```

Open http://localhost:8501. Running inside `streamlit_app` loads its `.streamlit/config.toml` on local Streamlit. Paths in the app are resolved relative to the source file, independent of current working directory. If you already have a compatible Python virtual environment, activate it instead of creating a new one. The original model training requirements remain untouched.

## Data sources

The sidebar offers the bundled reference experiment, `../my_results/` if present, and `../outputs/` if present. The local `my_results` source is preferred for V2 saved research results. The AI Portfolio Optimizer's V2 family uses only repository-owned `my_results/` or `outputs/` checkpoint folders and the original workbook; the bundled snapshot intentionally has no checkpoints. The separately trained V3 family uses only the repository-owned `../v3_results/` directory and validates its five-action actor, frozen LSTM reuse, 19-feature normalization and 24-value observation shape. Select a model family explicitly; invalid/incomplete sources stop with an error, not a silent data substitution. The app uses file metadata to invalidate saved-result caches.

## AI Portfolio Optimizer

The V2 optimizer runs the existing `lstm_model.pt` and one of the verified `ppo_lstm_{seed}.pt` or `ppo_no_lstm_{seed}.pt` checkpoints. The V3 optimizer runs the separate `v3_results/ppo_v3_lstm_{seed}.pt` or `ppo_v3_no_lstm_{seed}.pt` checkpoints and exposes five policy outputs, including learned Action 4 HOLD. Both use the original three-fund NAV workbook, saved forecast audit, causal feature ordering and checkpoint-fitted normalization. The selectable inference window is the saved held-out period (2023-01-02 through 2024-12-31 in the supplied run), avoiding dates before the model training cutoff.

Supported modes are a new equal-weight portfolio reset using the supplied capital, or a saved historical continuation using the selected seed's recorded weights and NAV. The policy uses deterministic actor argmax and exposes all four action probabilities. Target weights remain the original `(80,10,10)`, `(10,80,10)`, `(45,45,10)` and `(10,10,80)` fund actions. The displayed post-shift allocation is a zero-market-movement execution preview using the original 30 percentage-point shift cap and 0.125% fee; it is not a future realized holding.

The V2 optimizer does not accept arbitrary stocks, risk tolerance, investment horizon conditioning, uploaded checkpoints, live CSE data or future-performance guarantees. V3 HOLD preserves units, charges no rebalance fee and allows weights to drift with subsequent NAV changes; V3 actions 0–3 retain the V2 gradual target-tracking and fee assumptions. PPO probabilities are not calibrated success probabilities. LSTM values are three-step fund log-return forecasts with simple-return equivalents shown separately. Historical metrics remain research evidence, not predictions.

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

`TEST_RESULTS.txt` records the data, UI and checkpoint-inference verification. The real server was also started locally and its `/_stcore/health` endpoint returned `ok`. The available verification interpreter was Python 3.9, so it used Streamlit 1.42.2 for the smoke run; deployment remains pinned to Streamlit 1.50.0 and Python 3.12 in `requirements.txt`. The CSS is responsive-oriented; perform a final desktop/mobile visual inspection after launching the app before deployment. Inference remains a retrospective historical research demonstration, not live trading.

V3 training and inference are documented in `FUNDOPT_V3_REBALANCING_REPORT.md`. V2 artifacts and research results remain the baseline and are never overwritten by V3 training.
