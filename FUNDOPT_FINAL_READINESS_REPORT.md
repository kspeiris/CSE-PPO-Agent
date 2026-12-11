# FundOpt — Final Scientific Validation and Deployment Readiness Report

Audit date: 2026-12-11  
Repository: `CSE_PPO_Agent_V2`  
Audit scope: source, saved artifacts, local inference, dashboard tests, repository hygiene, and deployment readiness. No model was retrained, no dataset or checkpoint was overwritten, and no commit, push, or deployment was performed.

## 1. Executive summary

Decision: **CONDITIONAL GO for local demonstration; NO-GO for immediate public publication or Streamlit Cloud deployment.**

The completed local implementation is internally coherent enough for a controlled research demonstration:

- The PPO/LSTM checkpoint loader uses the original model architectures and CPU inference.
- Feature construction matches the training implementation exactly across all 2,064 source rows for both variants.
- Deterministic dashboard action selection matches every saved evaluation decision tested across all six variant/seed combinations: 549 decisions, zero mismatches.
- Future-row perturbation did not change earlier inference results.
- All available research, dashboard, inference, and Streamlit AppTest suites pass in the existing project virtual environment.
- The local Streamlit health endpoint returned `200 / ok` when launched with the available environment.

The release gate is not yet clear because:

1. The current `Bugfix` branch is still at commit `6552b53`, the same commit as `main` and `origin/main`; the active dashboard/inference changes are modified or untracked in the working tree. A push now would not publish the complete current application.
2. The bundled `streamlit_app/data/` snapshot contains no workbook or model checkpoints. The AI Portfolio Optimizer requires the root workbook plus an approved `my_results/` or `outputs/` artifact directory. A dashboard-only deployment cannot support the advertised optimizer.
3. A clean Python 3.12 installation and actual Community Cloud build were not independently verified. Local validation used Python 3.9.6, Streamlit 1.42.2, and PyTorch 2.8.0, while the app dependency file requests Streamlit 1.50.0 and PyTorch 2.2–2.x.
4. The 2023–2024 evaluation period was previously examined in V1 and is not a pristine independent final test. The input NAVs are formula-driven model-fund NAVs, not independently sourced live fund prices. Publication claims therefore require an independent unseen period and a data/provenance review.

## 2. Severity summary

| Severity | Finding | Status |
| --- | --- | --- |
| Critical release blocker | The current working tree is not represented by the branch tip; `streamlit_app/inference_service.py` and `streamlit_app/test_inference.py` are untracked, and the app changes are uncommitted. | Confirmed |
| High | The optimizer needs the root workbook and trusted checkpoints. The bundled reference snapshot alone cannot run actual AI inference. | Confirmed |
| High | Python 3.12/Streamlit Community Cloud clean-install and cold-start behavior remain unverified. | Confirmed limitation |
| High | The final test window is reused from earlier V1 work; data generation, survivorship, and stock-selection assumptions are not independently audited here. | Confirmed limitation |
| High | Publication permission for the workbook, historical data, generated checkpoints, and downloadable research artifacts has not been established from repository evidence. | Unresolved |
| Medium | Python and dependency versions are not fully locked by a repository runtime file or lockfile. | Confirmed |
| Medium | Seed control exists, but cross-platform bitwise reproducibility is not guaranteed because deterministic PyTorch algorithms and full environment locking are not configured. | Confirmed limitation |
| Medium | The LSTM checkpoint needs the trusted-artifact `weights_only=False` compatibility fallback under the local PyTorch version because it contains NumPy scalar metadata. | Confirmed behavior; bounded security risk |
| Low | Repositories contain duplicate saved result folders and tracked logs/plots, increasing publication-review surface. | Confirmed |

## 3. Scientific correctness audit

### 3.1 Data and experiment boundaries

The source workbook contains the `Daily NAV & Drawdown` sheet with 2,064 unique observations from 2016-01-04 through 2024-12-31. Growth, Balanced, and Income NAV values are finite and positive. The observed-date series contains non-one-day gaps, including a 94-day gap, so the implementation correctly treats horizons as observed rows rather than assuming every row is a consecutive exchange day.

The V2 code uses:

- 240 initial observations for LSTM warm-up and PPO feature warm-up.
- PPO training history through 2022-09-30.
- Walk-forward validation folds for 2021 and 2022, with configurations A and B and validation seeds 42 and 73.
- Held-out evaluation from 2023-01-02 through 2024-12-31 using seeds 42, 73, and 101.
- Configuration selection by mean validation Sharpe with risk-free rate zero.

The late-2022 source-data gap means the final training cutoff and the end of the second validation period both resolve to the last available 2022 observation, 2022-09-30. This is consistent with the saved `run_config.json`, but should be stated explicitly in any final presentation.

### 3.2 Leakage and causality

Static code inspection and executed checks found no direct future-price use in the current observation construction:

- LSTM input windows use the seven observed return vectors available through the current origin.
- Forecast fitting uses history through the fit cutoff; `forecast_audit.csv` has 1,824 rows and zero records where `fit_end > origin`.
- PPO feature normalization is fit through the PPO training cutoff, not the held-out period.
- The environment uses future realized NAVs only for transition/reward after the decision.
- Forecast-assisted EMA/MACD values are constructed from predicted steps, while observed indicators use observed history.

The causal forecast audit covers origins from 2017-01-02 through 2024-12-31. The audit was also independently compared against the inference feature path.

This is a strong implementation-level leakage result, not proof that the original workbook itself was free of look-ahead or survivorship bias. The workbook is a formula-driven model-fund construction, and its underlying historical stock-selection and data-cleaning process is outside the current source audit.

### 3.3 PPO, LSTM, reward, costs, and constraints

The research code implements the declared paper-inspired adaptation:

- LSTM: 3 input fund-return channels, 32 hidden units, seven observations, direct 3-by-3 future-return output, MSE loss, Adam learning rate 0.001, eight epochs.
- PPO actor/critic: 24-dimensional observation, 100-unit tanh hidden layer, four categorical actions, clipped ratio 0.8–1.2, GAE, entropy regularization, value loss, gradient clipping, and deterministic argmax during evaluation/inference.
- Target allocations: `(80,10,10)`, `(10,80,10)`, `(45,45,10)`, and `(10,10,80)` percent.
- Execution: equal-weight initial state, LKR 300,000 research reset, 30 percentage-point one-way turnover/shift cap, and 0.125% fee applied to total buy-plus-sell turnover.
- Reward: net daily log-return sum minus the configured penalty on negative daily log returns.
- Benchmarks: individual funds, equal-weight buy-and-hold, and monthly equal-weight with the same fee assumption.

The fee calculation is applied once in the simulation and the inference preview uses the same total-turnover formula. Initial funding and terminal liquidation costs remain excluded, and the model has no taxes, slippage, liquidity, shorting, leverage, or tradability model. These are methodological limitations, not deployment defects.

### 3.4 Saved research results

The saved `my_results` metrics reproduce the documented summary:

- PPO + LSTM mean return: 74.1806%; mean final NAV: approximately LKR 522,541.69; mean Sharpe: 2.9613.
- PPO + LSTM mean maximum drawdown: approximately -9.60%.
- PPO without LSTM mean return: approximately 65.42%, with materially larger seed dispersion.
- Equal-weight buy-and-hold return: 71.6536%; Sharpe: 3.0535.
- LSTM forecast MAE is lower than persistence for all three fund series in the saved evaluation period.

These are arithmetic summaries of three seed runs, not statistical evidence of generalization. The saved research output does not establish significance, convergence, or future performance.

## 4. Model inference validation

### 4.1 Checkpoint and architecture checks

Both `my_results/` and `outputs/` contain six PPO checkpoints: three seeds for PPO + LSTM and three for PPO without LSTM. Each checkpoint reports input dimension 24 and actor/critic shapes consistent with the training `AC` class. Each LSTM variant shares a 23.4 KB `lstm_model.pt` artifact whose state dictionary matches the 3-channel, 32-unit, 9-output `Forecast` architecture.

The inference service validates:

- Repository-owned artifact locations only; no user-uploaded checkpoints.
- Variant and seed metadata.
- PPO state dictionary and 24-value input dimension.
- 19-feature PPO normalization with positive scales.
- LSTM 3-channel normalization, fit index, and state dictionary.
- Positive, finite, unique NAV history.
- Held-out as-of dates only.

The LSTM file contains NumPy scalar metadata that is rejected by PyTorch’s default `weights_only=True` loader in the current local version. The service retries with `weights_only=False` only after restricting the path to the repository’s own artifact folders. This passed validation, but future artifact handling should prefer a tensor/JSON-only checkpoint format to eliminate the compatibility fallback.

### 4.2 Numerical parity

The following audit was executed against `my_results`:

- Feature parity: both variants matched the training feature implementation across all 2,064 rows with maximum absolute normalized-feature difference `0.0`.
- Saved decision parity: all six variant/seed combinations matched their saved action trajectories: 306 PPO + LSTM decisions plus 243 PPO-without-LSTM decisions, 549 total, with zero mismatches.
- Causal perturbation: multiplying all NAV observations strictly after 2024-06-28 by 1,000 changed neither the observation nor selected action at 2024-06-28 for either variant using seed 42.
- Determinism: inference uses evaluation mode, CPU tensors, no sampling, and actor-probability argmax.

The saved historical continuation mode is correctly distinct from a fresh portfolio reset: it reads the saved allocation/NAV state at the selected historical date, while the new-portfolio mode initializes equal weights and user-supplied capital. The displayed target allocation is distinct from the gradual post-shift execution preview.

Local measured timings in the existing environment were approximately 0.003 seconds for no-LSTM inference and 0.23–0.26 seconds for LSTM inference after checkpoint loading. Checkpoint loading took approximately 0.2–0.55 seconds per run. These are local observations, not a Cloud capacity guarantee.

### 4.3 Deterministic versus stochastic interpretation

The dashboard’s optimizer is deterministic inference from a frozen checkpoint at a historical held-out date. The original PPO training/evaluation path contains stochastic training action sampling; the dashboard does not replay stochastic training and does not make a future market prediction. The UI labels forecasts as retrospective model outputs and exposes policy probabilities as model outputs, not calibrated success probabilities.

## 5. Dashboard validation

The app exposes seven workspaces:

1. Overview
2. Performance analytics
3. Fund allocations
4. Agent diagnostics
5. Historical replay
6. Research & validation
7. AI Portfolio Optimizer

The data service validates required CSV/JSON columns, finite metrics, unique dates, positive NAVs, allocation sums, action values, saved NAV/allocation consistency, and metric consistency. Historical replay explicitly rescales a saved path and does not train or infer a new policy. The optimizer is limited to the three trained funds, four discrete target actions, trusted repository artifacts, and held-out historical dates.

The AppTest smoke suite navigated all seven workspaces, changed policy/seed selections, and exercised the optimizer without exceptions. Source inspection confirms CSV/JSON downloads, invalid-input handling, responsive Plotly configuration, cached result loading, cached checkpoint resources, mobile-oriented CSS, and historical-data labels.

Not independently proven by this audit: real browser visual inspection at desktop and mobile widths, every download button’s browser payload, and a deployed Cloud runtime. Those remain final acceptance checks.

## 6. Exact validation results

Executed with the existing `.venv` (Python 3.9.6, NumPy 2.0.2, pandas 2.3.3, PyTorch 2.8.0, openpyxl 3.1.5, Streamlit 1.42.2, Plotly 6.9.0):

```text
.venv/bin/python -m unittest -v test_v2.py
4 tests passed

.venv/bin/python -m unittest discover -s streamlit_app -p 'test_dashboard.py' -v
8 tests passed

.venv/bin/python -m unittest discover -s streamlit_app -p 'test_inference.py' -v
7 tests passed

.venv/bin/python -m unittest discover -s streamlit_app -p 'test_ui.py' -v
1 AppTest passed; all seven workspaces exercised

.venv/bin/python -m pip check
No broken requirements found

PYTHONPYCACHEPREFIX=/private/tmp/fundopt-pycache .venv/bin/python -m compileall -q ppo_agent.py ppo_v2.py test_v2.py streamlit_app
Passed

git diff --check
Passed

Local Streamlit health probe
HTTP 200, body: ok; process exited 0
```

The system `python3` outside the project environment is Python 3.9.6 with no NumPy, pandas, PyTorch, openpyxl, Streamlit, or Plotly installed; running the tests through that interpreter fails at import. This is an environment setup failure, not a failure of the tested project environment. The first direct `compileall` attempt also hit a macOS cache-directory permission error; compilation passed when redirected to a writable temporary bytecode cache.

No dedicated repository lint configuration or lint script was found, so a full lint pass is not claimed.

## 7. Git repository inventory and publication readiness

### Current Git state

- Current branch: `Bugfix`.
- `Bugfix`, `main`, and `origin/main` all point to `6552b53` (`data: add reference policy and validation artifacts`).
- Remote `origin` is configured for the GitHub repository.
- The working tree is not clean. Modified files include the README, dashboard app, charts, dashboard documentation/tests, and requirements. Untracked files include `streamlit_app/inference_service.py` and `streamlit_app/test_inference.py`.
- No commit or push was performed during this audit.

The current release candidate therefore exists only in the working tree. Review and commit the intended changes before any GitHub or Cloud operation.

### Tracked artifacts

The current history tracks the source workbook, PPO/LSTM checkpoints, research CSVs, charts, logs, dashboard source, and bundled CSV snapshot. Approximate current sizes:

- Original workbook: 3.1 MB.
- `my_results/`: 1.4 MB.
- `outputs/`: 1.5 MB.
- `smoke_outputs/`: 1.0 MB.
- `streamlit_app/data/`: 784 KB.
- Each PPO checkpoint: approximately 26 KB; LSTM checkpoint: approximately 23 KB.
- Local `.venv/`: approximately 976 MB, ignored by `.gitignore` and not tracked.

No current tracked file is near GitHub’s ordinary large-file threshold, so Git LFS is not technically required for the present artifact sizes. LFS or external artifact storage may still be preferable for future larger checkpoints or raw data.

### Hygiene and security

The `.gitignore` excludes virtual environments, Python caches, notebook checkpoints, bytecode, and `.DS_Store`. No credentials, API keys, private-key markers, or secret-bearing environment configuration were found by the source scan. Paths are resolved relative to `__file__`; no hard-coded `/Users/...` or `/home/...` application path was found.

The publication review is not complete, however. The workbook and generated model/results files may have licensing, privacy, or institutional distribution constraints that cannot be inferred from the repository. CSV download controls intentionally expose selected saved research artifacts to app viewers, so publication permission must be confirmed before making the app public.

## 8. Streamlit Cloud readiness

### What is ready

- Entrypoint: `streamlit_app/app.py`.
- App-level dependency file: `streamlit_app/requirements.txt`.
- Theme: `streamlit_app/.streamlit/config.toml`.
- Relative path resolution: implemented through `Path(__file__).resolve()`.
- Read-only saved-data loading and Streamlit resource/data caching: present.
- CPU-compatible inference path: present and locally validated.

### Confirmed deployment blockers or risks

1. **Artifact topology:** `streamlit_app/data/` deliberately omits the workbook and all `.pt` files. Deploying only `streamlit_app/` gives a working six-workspace saved-data dashboard but the AI Portfolio Optimizer reports that no trusted checkpoints are available. To deploy the complete seven-workspace application, the full repository layout and approved workbook/checkpoint folders must be available at runtime.
2. **Runtime pinning:** documentation requests Python 3.12, but there is no `runtime.txt`, `.python-version`, lockfile, or equivalent repository-enforced runtime pin. Cloud’s configured interpreter and package resolution must be tested explicitly.
3. **Dependency drift:** local tests used Streamlit 1.42.2 and PyTorch 2.8.0, not the declared Streamlit 1.50.0 target. `pip check` is clean locally, but it is not a Python 3.12 clean-install test.
4. **Cold start and memory:** the local latency check is acceptable for one request, but Cloud cold-start duration, PyTorch memory use, concurrency, and resource limits were not measured.
5. **External service verification:** no public URL or Cloud deployment was created, so public application verification remains pending.

### Required approved artifact structure for the full app

```text
CSE_PPO_Agent_V2/
├── CSE_Daily_Formula_Fund_Builder_15_Stocks.xlsx
├── my_results/
│   ├── run_config.json
│   ├── forecast_audit.csv
│   ├── allocations_<variant>_<seed>.csv
│   ├── actions_<variant>_<seed>.csv
│   ├── ppo_lstm_<seed>.pt
│   ├── ppo_no_lstm_<seed>.pt
│   └── lstm_model.pt
└── streamlit_app/
    ├── app.py
    ├── inference_service.py
    ├── requirements.txt
    ├── .streamlit/config.toml
    └── data/
```

The source’s accepted artifact names and metadata must remain aligned with this structure. Do not upload arbitrary user checkpoints or add a live data/API dependency without a separate research review.

## 9. Reproducibility assessment

### Reproducible now with the repository plus approved artifacts

- Dashboard execution over the bundled saved reference experiment.
- Dashboard execution over `my_results/` or `outputs/` when the full repository layout is present.
- Checkpoint-backed historical inference for all six saved PPO variant/seed combinations.
- Saved research evaluation inspection and historical replay.

### Reproduction gaps

- Original workbook construction is not reproduced by the repository; only the workbook and downstream V2 scripts are present.
- There is no full lockfile or enforced Python runtime file.
- Cross-platform bitwise training reproducibility is not demonstrated.
- The reported results depend on generated artifacts and a historical period already examined in V1.
- The bundled dashboard snapshot is intentionally insufficient for optimizer inference.

## 10. Recommended Git commit structure

Do not create these commits automatically as part of this audit. After publication permission and the artifact topology are approved, use logical reviewed commits rather than one indiscriminate `git add .`:

1. `docs: finalize FundOpt methodology and deployment readiness notes`
2. `feat: add trusted checkpoint-backed inference service`
3. `test: add inference parity and dashboard acceptance coverage`
4. `chore: finalize Streamlit dependency and runtime configuration`
5. `data: publish approved model and research artifacts` — only after permission review.

Before each commit, inspect the exact staged file list, exclude `.venv`, caches, temporary outputs, secrets, and unapproved data, then run the complete test commands above.

## 11. Recommended deployment procedure

1. Obtain written approval for the workbook, historical data, checkpoints, research CSVs, and public download behavior.
2. Decide between a full-repository deployment and a dashboard-only deployment. Use the full repository if the AI Portfolio Optimizer must remain functional.
3. Review the working-tree diff and commit the source-only release candidate to the intended branch. Push only after the commit is verified.
4. In a clean Python 3.12 environment, install `streamlit_app/requirements.txt` and run all four test commands.
5. Start `streamlit run streamlit_app/app.py` from the repository root. Verify all seven workspaces, each source selector, all six checkpoint combinations, held-out date validation, downloads, error states, and desktop/mobile browser rendering.
6. Configure Streamlit Community Cloud with the repository/branch, `streamlit_app/app.py`, Python 3.12, and the approved artifact layout. Do not use a dashboard-only copy if optimizer inference is required.
7. After Cloud build, verify the public health/app page, load the optimizer with at least one LSTM and one no-LSTM seed, and confirm the same first-date action and 24-value observation contract.
8. Record the final URL, deployed commit SHA, dependency/runtime versions, and artifact checksum manifest for the examiner or supervisor.

## 12. Final assessment

**Local research dashboard:** GO for controlled local demonstration in the validated project environment.  
**Scientific publication claim:** CONDITIONAL GO only after independent unseen-data validation and data/provenance review.  
**GitHub publication:** CONDITIONAL GO after reviewing and committing the current working-tree changes and confirming artifact permissions.  
**Seven-workspace Streamlit Cloud deployment:** NO-GO until the full artifact topology, Python 3.12 clean install, Cloud build, cold start, and public browser acceptance are verified.  
**Live trading or investment use:** NO-GO; this remains a historical research prototype with simplified costs and no live market feed or order execution.

The audit stops at the requested source-validation boundary. No source implementation, research result, checkpoint, dataset, Git history, remote repository, Kubernetes resource, or deployment was changed.
