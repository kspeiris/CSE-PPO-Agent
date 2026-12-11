# CSE Fund PPO Agent V2

Research simulation of gradual fund-level portfolio rebalancing using PPO-Clip and LSTM. Based on Lim, Cao & Quek (2022), DOI 10.1007/s00521-021-06853-3, and Schulman et al. (2017), arXiv:1707.06347. This is an adaptation, not an exact reproduction or a live trading system.

## Run on macOS / Linux

Python 3.10–3.12 recommended. From this folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v test_v2.py
python ppo_v2.py
```

Windows PowerShell activation: `.venv\Scripts\Activate.ps1`. Original workbook included. In VS Code select the environment as Jupyter kernel and open `PPO_V2.ipynb`. Use `python ppo_v2.py --quick --out smoke_outputs` for a reduced smoke experiment (not the reported results). Use a separate output folder to avoid overwriting supplied results. `ppo_agent.py` contains shared V1 helpers; run `ppo_v2.py` for V2.

## FundOpt Streamlit dashboard

`streamlit_app/` contains the **FundOpt — Portfolio Research Lab** dashboard. The six research workspaces remain read-only over saved experiment artifacts; the seventh **AI Portfolio Optimizer** workspace can load trusted local PPO/LSTM checkpoints and run deterministic CPU inference on held-out historical dates. Opening the app never retrains models, fetches network data, or makes live-trading decisions.

The dashboard prefers `my_results/`, supports `outputs/` as an explicitly selectable V2 alternative for saved research results and model artifacts, and includes a bundled reference snapshot under `streamlit_app/data/`. The replay page rescales an existing historical NAV trajectory to a chosen starting balance and date range; it is not a new backtest. The V2 optimizer remains a four-action baseline. The separately trained V3 optimizer in `v3_results/` adds a learned fifth HOLD action and reports HOLD/REBALANCE execution semantics. Both are limited to the trained three-fund universe, verified held-out historical dates, and frozen CPU checkpoints; neither supports arbitrary stocks, live data, risk-tolerance conditioning or investment advice.

For a clean dashboard environment, use Python 3.12 as configured for Streamlit Community Cloud:

```bash
python3.12 -m venv .venv-dashboard
source .venv-dashboard/bin/activate
python -m pip install -r streamlit_app/requirements.txt
python -m unittest discover -s streamlit_app -p 'test_dashboard.py' -v
python -m unittest discover -s streamlit_app -p 'test_ui.py' -v
python -m unittest discover -s streamlit_app -p 'test_inference.py' -v
cd streamlit_app
python -m streamlit run app.py
```

To train the isolated V3 learned-HOLD experiment, run a smoke test first and then the predefined validation/test protocol. V3 never writes to `my_results/` or `outputs/`:

```bash
python -m fundopt_v3.train --smoke --out /private/tmp/fundopt-v3-smoke
python -m fundopt_v3.train --out v3_results
python -m unittest -v fundopt_v3.test_v3 fundopt_v3.test_inference
```

V3 reuses the frozen V2 LSTM checkpoint, expands only the PPO actor to five actions, and stores checkpoints, decision ledgers, allocation paths, validation metrics, baselines and diagnostic charts in `v3_results/`. The dashboard's AI Portfolio Optimizer lets the user select either the V2 four-action baseline or the V3 learned HOLD/REBALANCE family.

For Streamlit Community Cloud, use `streamlit_app/app.py` as the main file path and Python 3.12. Review publication permissions for research data before pushing; the dashboard's CSV downloads expose the selected saved artifacts. No deployment or live service is configured by this repository.

## Data and methodology

- 2,064 observed rows of Growth, Balanced and Income NAVs from `Daily NAV & Drawdown`, 2016-01-04 to 2024-12-31. Each fund is treated as an investable sleeve; no individual stock trading. Workbook NAVs are model-generated; check construction, costs, survivorship and stock selection bias separately. There is a late-2022 gap; horizons are observed rows, not necessarily consecutive exchange trading days. Annualization uses 252 observations/year as an approximation.
- 2016 first 240 rows used for initial LSTM fit/warm-up; PPO episodes start at row 240. Validation uses expanding training through 2020 and validation 2021, then training through 2021 and validation 2022 (through September 30). No cross-boundary returns. Select config by mean validation Sharpe (rf=0), over seeds 42 and 73. Refit through September 30, 2022; evaluate 2023–2024 using seeds 42, 73, 101. The test window was already inspected during V1 research; it is held out from V2 fitting and configuration selection in code, but is not a pristine independent final evaluation. Use new unseen data before final claims.
- LSTM: 32 units, 7 observed daily log-return vectors, direct 3-observation ahead log-return predictions, MSE, Adam 0.001, 8 epochs, standardized using fit history only. Expanding fits every 180 observations generate causal training forecasts; validation/test use frozen fit through corresponding training cutoff. `forecast_audit.csv` records origin and last fit date. Forecasts reconstruct future NAV path to extend EMA/MACD; these are forecast-assisted indicators, not exact paper centering.
- State: observed and predicted EMA(6)/NAV and MACD histogram/NAV across funds, observations since crossing, trailing 5-observation returns and 20-observation volatility, portfolio weights, log portfolio value and drawdown. 24 input features. Feature standardization fit only through PPO training cutoff. No actual future prices in observation; historical future realized NAVs are used only for transition/reward after decision. Reversal on a sign change of any MACD histogram; choose action at reversal or after 10 observations, whichever first. No-LSTM ablation uses observed signals and zero forecast slots. Same selected PPO config for both variants; not separately optimized.
- Four discrete target portfolios: (80,10,10), (10,80,10), (45,45,10), (10,10,80) percent. Initial equal allocations, LKR 300,000. Gradual daily one-way turnover cap 30 percentage points; apply market movement under old holdings, then rebalance at next available closing NAV. Simplified fee of 0.125% of buys plus sells; no shorting/leverage, no taxes/slippage/liquidity constraints. Initial funding and terminal liquidation fees excluded across strategies. End-of-period final trades included in simulation. Target weight floors 10%; initial equal weights and realized close weights maintained after simulated rebalancing. Tradability at next NAV remains an assumption.
- Reward: 100 times sum of net daily log returns minus lambda times absolute negative log returns. Fees already deducted. This replaces original paper reward; no double charge. PPO actor and critic each 100 hidden tanh neurons; categorical policy, GAE, probability-ratio clipping 0.2, Adam, 4 updates/episode, minibatch 64, entropy 0.01, value coefficient 0.5, gradient clipping 0.5. Discount and GAE factors .99 and .95 per observation, raised to interval length; within-interval reward sums daily terms without discount (approximation). Episodes replay the same historical training path, not independent market paths. Config A (20 episodes, lr .0003, lambda .25) vs B (35 episodes, lr .0001, lambda .75); limited comparison, not exhaustive tuning or convergence proof.
- Benchmarks: each fund, equal-weight buy-and-hold, monthly equal-weight with same fee. Report return, volatility, maximum drawdown, annualized Sharpe with risk-free rate zero, cumulative fees. Fee sensitivity replays frozen policies at 0, 0.125%, 0.25% per side. No tuning using test results. Forecast error is for cumulative 3-observation log return, compared against zero-return persistence.

## Reported experiment

See `outputs/test_metrics.csv`, `seed_summary.csv`, `validation_runs.csv`, `forecast_metrics.csv`, `fee_sensitivity.csv`, `training.csv`, `forecast_audit.csv`, per-seed allocations and actions, PNG charts, checkpoint files and `run_config.json`. `run.log` contains training output; `tests.log` shows automated tests. 4 unit tests cover next-close timing and fees, flat market, feature causality, forecast fit causality.

The validation-selected setting was A. PPO + LSTM mean test return 74.18% (sample SD 1.85 percentage points; three seeds), mean Sharpe 2.96, mean drawdown -9.60%. PPO without LSTM mean 65.42% (SD 19.69 pp); buy-and-hold 71.65% and Sharpe 3.05. LSTM beats buy-and-hold on total return in these three runs, but not mean Sharpe or Growth Fund return. Forecast MAE is lower than persistence on all three funds for this window. No statistical significance or future performance is established. More seeds, independently unseen periods, richer benchmarks, realistic costs and separate reward/action ablations are necessary. Continuous actions and exact paper reward are not implemented. This is a research prototype, not investment guidance.

# CSE-PPO-Agent
