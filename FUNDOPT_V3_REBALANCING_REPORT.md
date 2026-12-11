# FundOpt V3 — Learned HOLD/REBALANCE PPO Experiment Report

Experiment date: 2026-12-11  
Repository: `CSE_PPO_Agent_V2`  
Branch: `Bugfix`  
V3 artifact directory: `v3_results/`  
V3 package: `fundopt_v3/`

## 1. Executive result

FundOpt V3 was implemented as a separately versioned five-action PPO experiment. The V2 four-action baseline, workbook, V2 checkpoints, `my_results/`, and `outputs/` were preserved. V3 trained both variants with seeds 42, 73, and 101 and was integrated into the existing dashboard as a selectable model family.

The implementation produces genuine learned HOLD outputs, but HOLD behavior is not stable across all seeds:

- V3 PPO + LSTM: 50, 0, and 0 HOLD decisions for seeds 42, 73, and 101.
- V3 PPO without LSTM: 11, 18, and 32 HOLD decisions for seeds 42, 73, and 101.

Therefore V3 demonstrates the requested learned action semantics, but this run does **not** establish robust seed-invariant HOLD learning or superiority over V2. More seeds, independent evaluation data, and further approved research analysis are required.

## 2. V2 preservation evidence

V2 baseline checksums were recorded before and after V3 work in:

```text
/private/tmp/fundopt-v2-baseline-sha256-before.txt
/private/tmp/fundopt-v2-baseline-sha256-after.txt
```

Among the recorded V2 files, the original workbook, `ppo_agent.py`, `ppo_v2.py`, all `my_results/` artifacts, all `outputs/` artifacts, `streamlit_app/inference_service.py`, and `streamlit_app/requirements.txt` retained their hashes. The only recorded hash change was `streamlit_app/app.py`, which was intentionally extended to expose the separate V3 family while keeping the V2 path and default behavior.

No V2 checkpoint, dataset, result directory, or research result was overwritten. The frozen V2 LSTM checkpoint was copied into `v3_results/lstm_model.pt` for V3 provenance; it was not retrained.

## 3. V2 versus V3 architecture

| Component | V2 baseline | V3 experiment |
| --- | --- | --- |
| Policy actions | Four target allocations | Four target allocations plus learned HOLD |
| Actor output dimension | 4 | 5 |
| Observation dimension | 24 | 24 |
| PPO hidden layers | 100-unit tanh actor/critic | Same |
| LSTM | Seven returns in, three-step forecast out | Frozen V2 LSTM reused for LSTM variant |
| Feature construction | Causal 19-feature V2 path | V2-compatible causal 19-feature path |
| Decision timing | First crossing within ten observed rows, otherwise ten rows | Same |
| Rebalance targets | Four original targets | Same for actions 0–3 |
| HOLD | Not available | Action 4, learned by PPO |
| Training output | `my_results/`, `outputs/` | `v3_results/` only |

The V3 actor does not load a four-action checkpoint. Every V3 PPO checkpoint is trained from a new five-action actor.

## 4. Action-space and execution semantics

| Action | Policy output | Execution |
| ---: | --- | --- |
| 0 | Growth focus | Track `(0.80, 0.10, 0.10)` with V2 constraints |
| 1 | Balanced focus | Track `(0.10, 0.80, 0.10)` with V2 constraints |
| 2 | Growth + Balanced | Track `(0.45, 0.45, 0.10)` with V2 constraints |
| 3 | Income focus | Track `(0.10, 0.10, 0.80)` with V2 constraints |
| 4 | HOLD | No simulated rebalance trades or rebalance fees; fund NAV movement naturally changes weights |

For HOLD, the environment preserves fund units, advances the portfolio through market returns, updates NAV, high-water mark and drawdown, and applies the original downside-risk-adjusted net log-return reward. No arbitrary HOLD bonus or forced penalty was added.

For actions 0–3, V3 preserves V2’s primary execution semantics: market movement occurs under current holdings, the portfolio moves toward the selected target with the 30 percentage-point one-way shift cap, and the 0.125% fee is applied to executed buy-plus-sell turnover. The saved action ledger distinguishes policy action, decision type, turnover, fees, interval length, and nonzero trade events.

## 5. Causal features and timing

V3 reuses the validated V2 methodology:

- historical Growth, Balanced and Income NAVs;
- observed and forecast-assisted EMA/MACD features;
- observations since signal crossing;
- five-observation returns and twenty-observation volatility;
- current portfolio weights, log portfolio value and drawdown;
- training-only feature normalization;
- seven observed return vectors for the frozen LSTM and a three-observation forecast horizon;
- a decision at the next MACD crossing within ten observed rows, or after ten observed rows if no crossing occurs.

The MACD crossing remains a timing condition, not an automatic rebalance gate. The V3 PPO policy chooses HOLD or a target allocation at each valid decision point.

The V3 feature implementation matched the V2 implementation across all 2,064 rows with maximum absolute normalized-feature difference `0.0`.

## 6. Training protocol

The predefined protocol was executed:

```text
validation folds: 2021 and 2022
validation seeds: 42 and 73
config A: 20 episodes, lr 0.0003, downside risk 0.25
config B: 35 episodes, lr 0.0001, downside risk 0.75
selected config: A
test seeds: 42, 73, 101
test period: 2023-01-02 through 2024-12-31
initial NAV: LKR 300,000
```

The smoke run completed first in `/private/tmp/fundopt-v3-smoke`. The full run then completed in `v3_results/`. V3 training never wrote to `my_results/` or `outputs/`.

## 7. V3 seed-level evaluation

| Variant | Seed | Return % | Final NAV (LKR) | Sharpe | Max drawdown % | Fees (LKR) | Decisions | HOLD | Target actions | Nonzero trade events | Total turnover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V3 PPO + LSTM | 42 | 72.958 | 518,875.34 | 2.789 | -10.164 | 16,195.66 | 102 | 50 | 52 | 274 | 17.077 |
| V3 PPO + LSTM | 73 | 77.624 | 532,871.46 | 2.795 | -12.353 | 25,781.56 | 102 | 0 | 102 | 481 | 26.129 |
| V3 PPO + LSTM | 101 | 86.776 | 560,327.40 | 3.479 | -7.730 | 24,049.29 | 102 | 0 | 102 | 481 | 24.499 |
| V3 PPO without LSTM | 42 | 34.832 | 404,497.22 | 1.716 | -13.675 | 10,622.55 | 81 | 11 | 70 | 388 | 12.316 |
| V3 PPO without LSTM | 73 | 73.601 | 520,801.80 | 2.789 | -11.180 | 9,849.70 | 81 | 18 | 63 | 408 | 10.448 |
| V3 PPO without LSTM | 101 | 79.097 | 537,289.70 | 3.058 | -12.186 | 13,312.58 | 81 | 32 | 49 | 275 | 13.260 |

Action distributions:

| Variant / seed | Action 0 | Action 1 | Action 2 | Action 3 | HOLD |
| --- | ---: | ---: | ---: | ---: | ---: |
| V3 PPO + LSTM / 42 | 22 | 0 | 12 | 18 | 50 |
| V3 PPO + LSTM / 73 | 37 | 6 | 45 | 14 | 0 |
| V3 PPO + LSTM / 101 | 43 | 3 | 6 | 50 | 0 |
| V3 PPO without LSTM / 42 | 39 | 3 | 2 | 26 | 11 |
| V3 PPO without LSTM / 73 | 10 | 23 | 29 | 1 | 18 |
| V3 PPO without LSTM / 101 | 13 | 3 | 24 | 9 | 32 |

Mean comparison with the existing V2 saved results:

| Family | Mean return % | Mean Sharpe | Mean max drawdown % | Mean fees (LKR) | Mean HOLD decisions |
| --- | ---: | ---: | ---: | ---: | ---: |
| V2 PPO + LSTM | 74.181 | 2.961 | -9.599 | 21,142.06 | Not applicable |
| V3 PPO + LSTM | 79.119 | 3.021 | -10.082 | 22,008.84 | 16.67 / 102 |
| V2 PPO without LSTM | 65.418 | 2.755 | -10.845 | 19,144.65 | Not applicable |
| V3 PPO without LSTM | 62.510 | 2.521 | -12.347 | 11,261.61 | 20.33 / 81 |
| Equal-weight buy-and-hold | 71.654 | 3.054 | -9.627 | 0.00 | Not applicable |
| Monthly equal-weight | 71.637 | 3.071 | -9.504 | 128.75 | Not applicable |

These are descriptive three-seed comparisons, not significance tests. The 2023–2024 period was previously examined during V1/V2 work and is not a pristine independent final test.

## 8. Reproducible V3 inference examples

### Learned HOLD

Using `v3_results`, V3 PPO + LSTM, seed 42, saved historical continuation, as-of `2023-01-02`:

```text
Decision: HOLD
Selected action: Action 4
Current weights: Growth 33.33%, Balanced 33.33%, Income 33.33%
HOLD reference: current weights
Post-preview weights: Growth 33.33%, Balanced 33.33%, Income 33.33%
Estimated rebalance fee: LKR 0.00
Immediate trade required: no
```

This is a genuine frozen V3 checkpoint output. It is not a dashboard hardcode.

### Learned REBALANCE

Using the same V3 PPO + LSTM seed 42 and saved historical continuation, as-of `2023-01-13`:

```text
Decision: REBALANCE
Selected action: Action 3 / Income focus
Current weights: Growth 33.12%, Balanced 33.40%, Income 33.48%
Target weights: Growth 10.00%, Balanced 10.00%, Income 80.00%
Post-shift preview: Growth 18.21%, Balanced 18.31%, Income 63.48%
Executed turnover: 30.00 percentage points
Estimated fee: LKR 226.88
```

The preview is zero-market-movement inference output; subsequent realized weights can drift with NAV movements.

## 9. Dashboard changes

The existing seven workspaces remain available. The AI Portfolio Optimizer now has an explicit model-family selector:

- **V2 four-action baseline:** existing trusted `my_results/` and `outputs/` inference path;
- **V3 learned HOLD / REBALANCE:** trusted `v3_results/` five-action inference path.

V3 dashboard output shows:

- system-generated HOLD or REBALANCE status;
- selected action and all five policy probabilities;
- current weights;
- target weights or HOLD reference weights;
- post-shift preview weights;
- fund-level percentage-point changes and monetary amounts;
- estimated fees and value before/after fee;
- causal crossing evidence and LSTM forecast rows where applicable;
- checkpoint provenance and downloadable V3 CSV/JSON results.

The dashboard supports the existing new equal-weight portfolio and saved historical continuation modes. It does not accept arbitrary custom weights because the complete 24-value portfolio state cannot be safely fabricated from three user percentages.

## 10. Validation results

### V3 focused tests

```text
fundopt_v3.test_v3:       4 passed
fundopt_v3.test_inference: 3 passed
streamlit_app.test_v3_ui: 1 AppTest passed
V3 total:                 8 passed
```

The focused tests cover five-action actor output, feature parity, HOLD no-fee natural drift, REBALANCE shift/fee semantics, all six checkpoint contracts, genuine HOLD inference, genuine REBALANCE inference, and the V3 dashboard path.

### V2 regression and parity

The established V2 suite remains passing:

```text
test_v2.py:                         4 passed
streamlit_app/test_dashboard.py:   8 passed
streamlit_app/test_inference.py:    7 passed
streamlit_app/test_ui.py:           1 AppTest passed
V2 total:                          20/20 passed
```

The existing V2 parity evidence remains unchanged: 2,064 feature rows per variant, 549/549 saved decisions matched, zero action mismatches, and future-only perturbation did not change earlier inference.

Compilation of `fundopt_v3` and `streamlit_app` passed, and `git diff --check` passed.

## 11. V3 artifact inventory

All V3 artifacts are in `v3_results/`; the directory is separate from V2. SHA-256 hashes below were measured after the completed full run.

| Relative path or group | Role | SHA-256 |
| --- | --- | --- |
| `v3_results/v3_run_config.json` | Version, action semantics, config, seeds, source and complete output manifest | `410fc1b0048791f79e2b8a25f60e54f6bb27b3e818f18f10515f17efb03abd39` |
| `v3_results/v3_validation_runs.csv` | Fold/config/seed validation metrics | `b5ebecd79f6cae2e816eacb63dc81843f33d03debf80c70b4df70de280a9404e` |
| `v3_results/v3_test_metrics.csv` | V3 seed-level test metrics and HOLD/trade diagnostics | `9a665f496992800631cd7bda2a082130a19d073e993c454915782653cb67d5e8` |
| `v3_results/v3_baseline_comparison.csv` | V2/V3/benchmark comparison | `f3a531055cbb4e99f1aa45bac4f30460773c3f537f66cc761c008edbc5f2732b` |
| `v3_results/v3_fee_sensitivity.csv` | Frozen-policy fee sensitivity | `e4d06d2c155220887c6b7a40fce14f621e758d81cd473b35e8abffe88d1fd4cf` |
| `v3_results/v3_seed_summary.csv` | Seed summary | `c29d911f6224219ebbbd024f2fea1d3393c01a1d97c4f6903b85be617fe08e69` |
| `v3_results/v3_test_nav.csv` | Held-out NAV paths | `afa9de5a0aeb83363a9eaccb90db68a74c7c30f2fbb705b1f2e755da32d5934b` |
| `v3_results/v3_training.csv` | Training reward history | `29c9ef3f068589913e6e4b77cf5ab43e533047628bd0e7ad31e756ae05528bbe` |
| `v3_results/forecast_audit.csv` | Reused causal forecast audit | `7d7ea8c4ac4a810305ec84537d612fb7bd496e6bc81e848cf58b719390b00123` |
| `v3_results/lstm_model.pt` | Copied frozen V2 LSTM checkpoint | `e5fabaa482050e88d74e04cdc7afcfa7db5b98cb5ddac04a7eebbca525e2315e` |
| `v3_results/ppo_v3_lstm_42.pt` | V3 PPO + LSTM seed 42 | `d961992f375bf59ad8436c188cb6c2cfc7a31dc0724e56f7b27b475a44d80410` |
| `v3_results/ppo_v3_lstm_73.pt` | V3 PPO + LSTM seed 73 | `b5551bb39d5ea29299799419bf5aa6909f4b34fbe5f60d19cd2f33837b6909bb` |
| `v3_results/ppo_v3_lstm_101.pt` | V3 PPO + LSTM seed 101 | `a466c031b70820c7b1cbe4ac91b116d7ba7ca94227e9aa30f3a17a5556d2cf21` |
| `v3_results/ppo_v3_no_lstm_42.pt` | V3 PPO without LSTM seed 42 | `c37264de6367baddf6dadd04c9f37ebec0ee0bd47963daae088e13b31ca253e4` |
| `v3_results/ppo_v3_no_lstm_73.pt` | V3 PPO without LSTM seed 73 | `9212c5a83162159b1d2376eff7ebf278a2d4736f155f3a7e2fb195fd67e612cd` |
| `v3_results/ppo_v3_no_lstm_101.pt` | V3 PPO without LSTM seed 101 | `1ed0b98e91e0c965b2e8421dc0a6e4b4139721e9409bb2b10524ba209a5f3a1c` |
| `v3_results/actions_v3_<variant>_<seed>.csv` | Six policy decision ledgers, including five probabilities and trade diagnostics | See directory SHA manifest in `v3_run_config.json` and working-tree checksum record |
| `v3_results/allocations_v3_<variant>_<seed>.csv` | Six realized allocation/NAV paths | See directory SHA manifest in `v3_run_config.json` and working-tree checksum record |

The six action and six allocation file hashes were also measured individually during handoff; the files are not interchangeable with V2 action/allocation artifacts because V3 includes Action 4 and additional diagnostics.

## 12. Limitations and next scientific review

- V3 was trained and evaluated on the same historical boundaries as V2; 2023–2024 is not a pristine independent final test.
- HOLD frequency is seed-sensitive, with two LSTM policies selecting no HOLD actions in the test window.
- Three test seeds and two validation seeds do not establish statistical significance, convergence, or generalization.
- The workbook contains formula-driven model-fund NAVs; the experiment is not a live mutual-fund price study.
- Costs remain simplified: no taxes, slippage, liquidity, spreads, order constraints, or live execution.
- The V3 comparison retains V2 target-tracking semantics for REBALANCE actions. A one-time rebalance followed by passive holding would be a separate methodology.
- V3 reuses the frozen V2 LSTM rather than jointly retraining the forecasting model.
- Streamlit Cloud, Python 3.12 clean install, browser visual inspection, and public publication approval remain pending.
- No investment advice or real financial transaction is supported.

## 13. Final status

**Implementation:** complete for the isolated V3 experiment and local dashboard integration.  
**Learned HOLD semantics:** implemented and observed in genuine frozen-checkpoint inference.  
**V2 preservation:** passed; original V2 research artifacts remain intact.  
**Scientific conclusion:** V3 is an experiment, not evidence that learned HOLD improves performance.  
**Commit/push/deployment:** not performed, as requested.
