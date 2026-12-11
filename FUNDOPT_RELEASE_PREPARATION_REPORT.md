# FundOpt — Final Release Preparation and Clean Python 3.12 Validation Report

Validation date: 2026-12-11  
Repository: `CSE_PPO_Agent_V2`  
Branch: `Bugfix`  
Scope: source-only release preparation, isolated local validation, artifact inventory, and deployment-gate review

## 1. Release decision

**Decision: CONDITIONAL GO for a controlled local demonstration; NO-GO for a clean Python 3.12 release, public publication, or Streamlit Community Cloud deployment at this time.**

The current application candidate is internally coherent in the existing project environment and passes the complete available local test suite. The release gate remains blocked by external or unverified conditions:

1. Python 3.12 is not installed on this machine, so a clean Python 3.12 installation and dependency resolution could not be executed.
2. Publication approval is not evidenced for the workbook, historical/model-fund data, generated NAVs, checkpoints, research CSV/JSON files, or public download behavior. Approval status is therefore **0/6 confirmed**.
3. The release candidate is still in the working tree. `Bugfix`, `main`, and `origin/main` remain at `6552b53`; no commit, push, or deployment was performed.
4. The bundled `streamlit_app/data/` snapshot supports the saved-data dashboard but intentionally contains no workbook or checkpoints. The seven-workspace optimizer requires the root workbook and an approved `my_results/` or `outputs/` artifact directory.
5. Streamlit Cloud, browser visual acceptance, and public cold-start behavior remain unverified.

No training, retraining, dataset replacement, checkpoint replacement, source redesign, commit, push, publication, or deployment was performed.

## 2. Baseline and preservation audit

### Repository baseline

```text
cwd: /Users/kavindup/Projects/CSE_PPO_Agent_V2
branch: Bugfix
HEAD: 6552b53
main: 6552b53
origin/main: 6552b53
remote: https://github.com/kspeiris/CSE-PPO-Agent.git
```

The working tree before this report was created contained these changes:

```text
 M README.md
 M streamlit_app/CODING_AGENT_PROMPT.md
 M streamlit_app/README.md
 M streamlit_app/TEST_RESULTS.txt
 M streamlit_app/app.py
 M streamlit_app/charts.py
 M streamlit_app/requirements.txt
 M streamlit_app/test_ui.py
?? FUNDOPT_FINAL_READINESS_REPORT.md
?? streamlit_app/inference_service.py
?? streamlit_app/test_inference.py
```

The new report is also intentionally untracked. No existing change was reset, stashed, discarded, overwritten, or staged.

### File classification

| Classification | Files | Release role | Current status |
| --- | --- | --- | --- |
| Release source | `streamlit_app/app.py`, `streamlit_app/charts.py`, `streamlit_app/inference_service.py` | Seven-workspace dashboard and trusted CPU inference | Modified/untracked; requires review and commit |
| Release tests | `test_v2.py`, `streamlit_app/test_dashboard.py`, `streamlit_app/test_inference.py`, `streamlit_app/test_ui.py` | Research, data, inference, and UI acceptance | Existing tests plus untracked inference coverage |
| Runtime configuration | `streamlit_app/requirements.txt`, `streamlit_app/.streamlit/config.toml` | Dashboard dependency and theme configuration | Requirements modified; theme unchanged |
| Documentation | `README.md`, `streamlit_app/README.md`, `streamlit_app/CODING_AGENT_PROMPT.md`, `streamlit_app/TEST_RESULTS.txt`, `FUNDOPT_FINAL_READINESS_REPORT.md`, this report | Usage, validation, and release evidence | Modified/untracked; requires publication review |
| Research/runtime artifacts | Root workbook, `my_results/`, `outputs/`, `streamlit_app/data/` | Source NAVs, checkpoints, saved evaluations, and dashboard snapshot | Existing tracked artifacts; approval unresolved |
| Local-only/generated | `.venv/`, Python caches, Matplotlib caches, temporary release copy | Validation environment only | Excluded from release |

The candidate was copied to the isolated temporary directory:

```text
/private/tmp/fundopt-release-candidate.H9E94O
```

The copy contained the current dashboard, untracked inference files, root workbook, `my_results/`, `ppo_agent.py`, `ppo_v2.py`, and the test files. It was not a Git repository and was not published.

## 3. Python and dependency validation

### Python 3.12 result

`python3.12` and `python3.11` were not found on `PATH`. The existing project environment is:

```text
Python       3.9.6
NumPy        2.0.2
pandas       2.3.3
PyTorch      2.8.0
openpyxl     3.1.5
Streamlit    1.42.2
Plotly       6.9.0
```

The app dependency file currently requests Streamlit `1.50.0`, pandas `>=2.0,<3`, NumPy `>=1.24,<3`, Plotly `>=5.20,<7`, openpyxl `>=3.1,<4`, and PyTorch `>=2.2,<3`. No dependency or runtime configuration change was made during this validation.

`pip check` in the existing environment passed with no broken requirements. This is not a substitute for a Python 3.12 clean install.

### Safe Python 3.12 procedure for the next release review

Do not modify `.venv`. After Python 3.12 is installed by the owner or system administrator, use a separate ignored environment:

```bash
python3.12 -m venv .venv-dashboard-312
. .venv-dashboard-312/bin/activate
python -m pip install --upgrade pip
python -m pip install -r streamlit_app/requirements.txt
python -m pip check
python -m unittest -v test_v2.py
python -m unittest discover -s streamlit_app -p 'test_dashboard.py' -v
python -m unittest discover -s streamlit_app -p 'test_inference.py' -v
python -m unittest discover -s streamlit_app -p 'test_ui.py' -v
```

The environment must be removed from the release candidate or ignored by Git after validation. No installation was attempted because the interpreter was unavailable and system package installation was outside this source-only task.

## 4. Validation results

All commands below were run against the isolated release copy using the existing project `.venv` interpreter where Python 3.12 was unavailable.

| Check | Result |
| --- | --- |
| `test_v2.py` | 4 tests passed |
| `streamlit_app/test_dashboard.py` | 8 tests passed |
| `streamlit_app/test_inference.py` | 7 tests passed |
| `streamlit_app/test_ui.py` | 1 AppTest passed; all seven workspaces exercised |
| Total test count | **20/20 passed** |
| `compileall` for research, dashboard, and tests | Passed, exit 0 |
| Root `git diff --check` | Passed, exit 0 |
| Existing-environment `pip check` | Passed; no broken requirements |

The AppTest covered Overview, Performance analytics, Fund allocations, Agent diagnostics, Historical replay, Research & validation, and AI Portfolio Optimizer, plus source/variant/seed changes and an optimizer action. It is not a substitute for desktop/mobile browser inspection.

### Numerical parity and causality

The isolated candidate repeated the following checks:

| Check | Result |
| --- | --- |
| Feature parity, PPO + LSTM | 2,064 rows, maximum absolute difference `0.0` |
| Feature parity, PPO without LSTM | 2,064 rows, maximum absolute difference `0.0` |
| Saved decisions, six variant/seed combinations | 549/549 decisions matched; 0 mismatches |
| PPO + LSTM combinations | Seeds 42, 73, 101; 102 decisions each; 0 mismatches each |
| PPO without LSTM combinations | Seeds 42, 73, 101; 81 decisions each; 0 mismatches each |
| Future-only perturbation after 2024-06-28 | Earlier 24-value observation unchanged; selected action unchanged |
| Observation contract | 24 finite values for all six combinations |

The known release example also matched the expected result:

```text
source: my_results
variant: PPO + LSTM
seed: 42
as-of: 2023-01-02
capital: LKR 300,000
mode: Saved historical continuation
selected action: Action 3 / Income focus
target allocation: Growth 10%, Balanced 10%, Income 80%
estimated fee: LKR 225.00
```

### Checkpoint loading and security boundary

The inference service validates the repository-owned artifact folder, variant/seed metadata, PPO input dimension, 19-feature normalization, LSTM normalization, model state dictionaries, positive NAV history, held-out date range, finite action probabilities, and the 24-value observation shape. It does not accept user-uploaded checkpoints.

The current PyTorch version rejects the LSTM artifact under the default `weights_only=True` loader because the artifact contains NumPy scalar metadata. The service uses a `weights_only=False` compatibility fallback only after restricting the file path to the repository's approved `my_results/` or `outputs/` folders. This is bounded for the current trusted-artifact workflow but is not a cryptographic integrity check. The SHA-256 inventory below must therefore be reviewed and approved before publication; a future hardened release should prefer tensor/JSON-only metadata or an enforced checksum manifest.

## 5. Local Streamlit runtime validation

The isolated candidate was started from the repository root with the current environment:

```text
health endpoint: HTTP 200
body: ok
server cold-start to health: 0.548 seconds
Streamlit process peak RSS during health probe: approximately 68.8 MB
exit code after controlled shutdown: 0
```

The six trusted checkpoint combinations were loaded and exercised in both new-portfolio and saved-historical modes:

```text
maximum checkpoint load time: 0.4682 seconds
maximum LSTM inference time: 0.2760 seconds
maximum no-LSTM inference time: 0.0074 seconds
all six runs: observation dimension 24
Python process peak RSS during six-combination benchmark: approximately 233.2 MB on this macOS environment
```

The UI test exercised all seven workspaces. Dashboard tests cover saved-data loading, validation, exports, and invalid-input behavior. The following remain open acceptance checks: real browser download payloads, desktop/mobile visual rendering, concurrent requests, Streamlit Cloud build, and public URL verification.

## 6. Artifact inventory and SHA-256 manifest

The hashes below were measured from the current working tree on 2026-12-11. `Tracked` means present in the current Git index/history, not that it is approved for public release. `Publication approval` is intentionally marked **Not confirmed** for all research/data artifacts.

### Publication approval register

| Approval item | Status |
| --- | --- |
| 1. Original workbook and source fund data | Not confirmed |
| 2. Historical/model-fund NAV and underlying source data | Not confirmed |
| 3. Generated NAVs and saved research outputs | Not confirmed |
| 4. PPO and LSTM checkpoints | Not confirmed |
| 5. Research CSV/JSON files and downloadable artifacts | Not confirmed |
| 6. Public dashboard and download behavior | Not confirmed |

**Confirmed approvals: 0/6.** This is a repository-evidence result, not a legal or institutional determination.

### Full optimizer source and `my_results/` release inventory

| Relative path | Bytes | SHA-256 | Purpose | AI required | Tracked | Publication approval |
| --- | ---: | --- | --- | --- | --- | --- |
| `CSE_Daily_Formula_Fund_Builder_15_Stocks.xlsx` | 3107814 | `3f547e96baa0226142b26061dbe92f5ff5c18c30c49df30e884a11e0a3bcc250` | Original three-fund NAV workbook | Yes | Yes | Not confirmed |
| `my_results/run_config.json` | 338 | `493bd32c0659d35640443a840be9c9ea361e98cd002589610b2aaa0588f778d3` | Training/test provenance and configuration | Yes | Yes | Not confirmed |
| `my_results/forecast_audit.csv` | 408997 | `7d7ea8c4ac4a810305ec84537d612fb7bd496e6bc81e848cf58b719390b00123` | Causal saved LSTM forecast path | Yes for LSTM | Yes | Not confirmed |
| `my_results/lstm_model.pt` | 23417 | `e5fabaa482050e88d74e04cdc7afcfa7db5b98cb5ddac04a7eebbca525e2315e` | Shared 3-channel LSTM checkpoint | Yes for LSTM | Yes | Not confirmed |
| `my_results/ppo_lstm_101.pt` | 26259 | `5280f3f909d32a36351f8b72b28fed77302a3ad7687ce7bec7a4994a3b24ee95` | PPO + LSTM seed 101 policy | Yes for combo | Yes | Not confirmed |
| `my_results/ppo_lstm_42.pt` | 26245 | `ccbadcff131b5c0549db3544bc1d5a898b6410985690d9d2cfce56872348ab4f` | PPO + LSTM seed 42 policy | Yes for combo | Yes | Not confirmed |
| `my_results/ppo_lstm_73.pt` | 26245 | `f35dda93b55489d765716acdc9d7ff3de86b32f4aadc1d5286f573718acbf675` | PPO + LSTM seed 73 policy | Yes for combo | Yes | Not confirmed |
| `my_results/ppo_no_lstm_101.pt` | 26301 | `05be8d91d99d75cffeb404956efe751d8b581f5d315780f3083a390fc0cd2aef` | PPO without LSTM seed 101 policy | Yes for combo | Yes | Not confirmed |
| `my_results/ppo_no_lstm_42.pt` | 26287 | `6c2d7feb55f0c9baf6363936bbba3d725b89ed42bfd755c2ed50a0dcf0231cb2` | PPO without LSTM seed 42 policy | Yes for combo | Yes | Not confirmed |
| `my_results/ppo_no_lstm_73.pt` | 26287 | `f826e115c91fdaf61d6d48f09f7af2c0aa77b51ab54a6d79e0a3f9a7dcb06e33` | PPO without LSTM seed 73 policy | Yes for combo | Yes | Not confirmed |
| `my_results/allocations_lstm_101.csv` | 32766 | `d604bff649740851efc81cc5a01d99f3e0f5754c22fe26a2e2e2d141b64ab459` | Saved LSTM seed 101 allocations/NAV | Yes for saved continuation | Yes | Not confirmed |
| `my_results/allocations_lstm_42.csv` | 31615 | `3eda5c22115b5758a7c9474cde9117d1d16bb13dc6345a16e0b020fc793b5184` | Saved LSTM seed 42 allocations/NAV | Yes for saved continuation | Yes | Not confirmed |
| `my_results/allocations_lstm_73.csv` | 32718 | `87ea09548773dc62e8c7da55769778985bea05a0a0b134cc178cf29c73a99d89` | Saved LSTM seed 73 allocations/NAV | Yes for saved continuation | Yes | Not confirmed |
| `my_results/allocations_no_lstm_101.csv` | 32324 | `5995c8230a5c7a08df169ff1a0fe3dd779d672677342f3c15f63b6b64eac69ed` | Saved no-LSTM seed 101 allocations/NAV | Yes for saved continuation | Yes | Not confirmed |
| `my_results/allocations_no_lstm_42.csv` | 31629 | `973076683a86b70f9fc83994ae2ffb381eef165864f835651935c0e1147acadc` | Saved no-LSTM seed 42 allocations/NAV | Yes for saved continuation | Yes | Not confirmed |
| `my_results/allocations_no_lstm_73.csv` | 32426 | `4f67527b7102f2ac88baa35249e6f2319ff71f884f0bd080dcddb270ae0ed57b` | Saved no-LSTM seed 73 allocations/NAV | Yes for saved continuation | Yes | Not confirmed |
| `my_results/actions_lstm_101.csv` | 8225 | `d5e9cec110c0d66a31b507fd243d97d5e20cffa1b83cbb518613f8771eae42bc` | Saved LSTM seed 101 actions | No; parity audit | Yes | Not confirmed |
| `my_results/actions_lstm_42.csv` | 8220 | `41add41a4f194007195e2a777a7c78ddd1ea2358827b0e44328a1d2f8aea68b0` | Saved LSTM seed 42 actions | No; parity audit | Yes | Not confirmed |
| `my_results/actions_lstm_73.csv` | 8236 | `9882f8484874f2408ed9f259349bc97acc9e30dfec0680c30a1b245a74e038e2` | Saved LSTM seed 73 actions | No; parity audit | Yes | Not confirmed |
| `my_results/actions_no_lstm_101.csv` | 6545 | `399061ce1329f1208347a061a35830b053596d3a36a7dba6790ed1330b139944` | Saved no-LSTM seed 101 actions | No; parity audit | Yes | Not confirmed |
| `my_results/actions_no_lstm_42.csv` | 6553 | `a66e270dbd369cb03ce27dfb3ad942346371e5a19e3b9f91143ebad510bebb6f` | Saved no-LSTM seed 42 actions | No; parity audit | Yes | Not confirmed |
| `my_results/actions_no_lstm_73.csv` | 6551 | `1072bd8fb32007c34ab08fef972f9e6514bb0b1ae75c8e5dafb0119a636dd9e0` | Saved no-LSTM seed 73 actions | No; parity audit | Yes | Not confirmed |
| `my_results/test_metrics.csv` | 1412 | `478d50df53918fc4b945e58abdf4544bdb7b26cbd77cf7255a20fee60608ab78` | Saved evaluation metrics | Dashboard/research | Yes | Not confirmed |
| `my_results/test_nav.csv` | 102682 | `8f1fa724d3ae56901789772d101dbf86b7ff7c7c7d388b53645f75d46b26659b` | Saved evaluation NAV paths | Dashboard/research | Yes | Not confirmed |
| `my_results/validation_runs.csv` | 912 | `0c61a32c11ce6c3a47042278d7d43e6a5086c763d35a09e493cb9cd3ee94ef79` | Validation fold summary | Dashboard/research | Yes | Not confirmed |
| `my_results/forecast_metrics.csv` | 341 | `80a2a20eb36a0b6ddc4ad205d7ce94268fac865a2078f6e9d842a7524128fbd0` | Forecast error metrics | Dashboard/research | Yes | Not confirmed |
| `my_results/fee_sensitivity.csv` | 2362 | `e61400350e5e84464cc554542761302921b3cd83d60114620602e4fb975ac476` | Fee sensitivity results | Dashboard/research | Yes | Not confirmed |
| `my_results/training.csv` | 4290 | `1795555a08f980ff3879ea667540f73f8698c40c41d05040130156e3223b23c2` | Training history | Dashboard/research | Yes | Not confirmed |
| `my_results/seed_summary.csv` | 455 | `f49229f90a42052cb5632cd679ef962952e79bf758decef615b7c67ae8d22c9f` | Cross-seed summary | Dashboard/research | Yes | Not confirmed |
| `my_results/allocations.png` | 116321 | `d435181782eb6d6f02a1b6556fba4c5187e8bc41ffdf5c8aef0f694ebffc1455` | Research allocation chart | No; presentation | Yes | Not confirmed |
| `my_results/test_nav.png` | 162588 | `3a7e5557f50557ad07e36a4833ac90a3f46b14e2c31ed6bd930f489465777ddd` | Research NAV chart | No; presentation | Yes | Not confirmed |
| `my_results/training.png` | 231321 | `19c5b07c0d1a1b99d74e4c4c8e8a7e8433cd8f4eab7cdfcc9255c243bc843a53` | Research training chart | No; presentation | Yes | Not confirmed |

`outputs/` contains a tracked duplicate/alternative artifact set. It is accepted by the source loader as an explicitly selected source, but the release candidate should choose one approved canonical artifact directory and avoid publishing duplicate results without a separate review. The six-combination parity and known-example checks above were run against `my_results/`.

### Bundled dashboard-only snapshot

These files are tracked and support the saved dashboard. They are not sufficient for AI checkpoint inference because the snapshot contains no workbook or `.pt` files. Their publication status is also **Not confirmed**.

| Relative path | Bytes | SHA-256 | Purpose | AI required | Tracked |
| --- | ---: | --- | --- | --- | --- |
| `streamlit_app/data/run_config.json` | 338 | `493bd32c0659d35640443a840be9c9ea361e98cd002589610b2aaa0588f778d3` | Reference provenance | No | Yes |
| `streamlit_app/data/forecast_audit.csv` | 408926 | `730626d117fe629c4915067ca802e6c6d8b96254d228ce42c4000436cb800a2e` | Reference forecast audit | No | Yes |
| `streamlit_app/data/test_metrics.csv` | 1412 | `478d50df53918fc4b945e58abdf4544bdb7b26cbd77cf7255a20fee60608ab78` | Reference metrics | No | Yes |
| `streamlit_app/data/test_nav.csv` | 102682 | `8f1fa724d3ae56901789772d101dbf86b7ff7c7c7d388b53645f75d46b26659b` | Reference NAV paths | No | Yes |
| `streamlit_app/data/validation_runs.csv` | 912 | `0c61a32c11ce6c3a47042278d7d43e6a5086c763d35a09e493cb9cd3ee94ef79` | Reference validation | No | Yes |
| `streamlit_app/data/forecast_metrics.csv` | 342 | `d6bec48c7ca459738b41ecfd9a2a30cc2b2e1ff129bee584b9204579984926f8` | Reference forecast metrics | No | Yes |
| `streamlit_app/data/fee_sensitivity.csv` | 2362 | `e61400350e5e84464cc554542761302921b3cd83d60114620602e4fb975ac476` | Reference fee sensitivity | No | Yes |
| `streamlit_app/data/training.csv` | 4276 | `9ee983ea0fe434dc1f2b7a6febe2bd2806e132bdb97ba9643a24d70287d7e18f` | Reference training history | No | Yes |
| `streamlit_app/data/actions_lstm_101.csv` | 8228 | `fe3c03dd6707b673b2c9798ec4dcbfaefda64834b21750f045afb81ac609b6fd` | Reference LSTM seed 101 actions | No | Yes |
| `streamlit_app/data/actions_lstm_42.csv` | 8225 | `5f1ec3680c9deff404a911dd41262f82e3285822c99fdc47fc17dd72ac44081a` | Reference LSTM seed 42 actions | No | Yes |
| `streamlit_app/data/actions_lstm_73.csv` | 8239 | `84376332fee900a267a2fc707aa5e74830c69497f9e8ec0e49b53471c22ca808` | Reference LSTM seed 73 actions | No | Yes |
| `streamlit_app/data/actions_no_lstm_101.csv` | 6540 | `b616a1fbff2e60f87242a2066193455a1cc98a2863222cb3f224d2ffb69eba2b` | Reference no-LSTM seed 101 actions | No | Yes |
| `streamlit_app/data/actions_no_lstm_42.csv` | 6553 | `73e8a3e0ded55c3675e17d7e364ed86936a6c840870af4a86822d2fa7114164c` | Reference no-LSTM seed 42 actions | No | Yes |
| `streamlit_app/data/actions_no_lstm_73.csv` | 6553 | `5df6942ae789389753321375553d3a0983e076d43aaa0cc44eb394bc5dbfebfe` | Reference no-LSTM seed 73 actions | No | Yes |
| `streamlit_app/data/allocations_lstm_101.csv` | 32766 | `d604bff649740851efc81cc5a01d99f3e0f5754c22fe26a2e2e2d141b64ab459` | Reference LSTM seed 101 allocations | No | Yes |
| `streamlit_app/data/allocations_lstm_42.csv` | 31615 | `3eda5c22115b5758a7c9474cde9117d1d16bb13dc6345a16e0b020fc793b5184` | Reference LSTM seed 42 allocations | No | Yes |
| `streamlit_app/data/allocations_lstm_73.csv` | 32718 | `87ea09548773dc62e8c7da55769778985bea05a0a0b134cc178cf29c73a99d89` | Reference LSTM seed 73 allocations | No | Yes |
| `streamlit_app/data/allocations_no_lstm_101.csv` | 32324 | `5995c8230a5c7a08df169ff1a0fe3dd779d672677342f3c15f63b6b64eac69ed` | Reference no-LSTM seed 101 allocations | No | Yes |
| `streamlit_app/data/allocations_no_lstm_42.csv` | 31629 | `973076683a86b70f9fc83994ae2ffb381eef165864f835651935c0e1147acadc` | Reference no-LSTM seed 42 allocations | No | Yes |
| `streamlit_app/data/allocations_no_lstm_73.csv` | 32426 | `4f67527b7102f2ac88baa35249e6f2319ff71f884f0bd080dcddb270ae0ed57b` | Reference no-LSTM seed 73 allocations | No | Yes |

## 7. Release topology and remaining blockers

### Required full-application topology

The complete optimizer needs this layout at runtime:

```text
CSE_PPO_Agent_V2/
├── CSE_Daily_Formula_Fund_Builder_15_Stocks.xlsx
├── my_results/                 # or an explicitly selected approved outputs/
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

Deploying only `streamlit_app/` gives the saved dashboard but causes the optimizer to report that no trusted checkpoints are available. This behavior is intentional and is safer than silently substituting a different artifact source.

### Open blockers

- Install and validate a separate Python 3.12 environment.
- Obtain written publication approval for all six approval items.
- Review the complete working-tree diff and exact staged file list.
- Decide whether the public release is a full repository or dashboard-only snapshot. Do not advertise optimizer inference in a dashboard-only copy.
- Decide whether the current repository-owned fallback loader is acceptable or whether a checksum manifest/tensor-only checkpoint format is required before public release.
- Perform real browser desktop/mobile acceptance and verify every download payload.
- Perform a clean Streamlit Cloud build, cold-start test, memory/concurrency check, and public URL check.
- Commit the reviewed candidate and push only after the preceding approvals and checks are complete.

## 8. Final handoff checklist

| Gate | Status |
| --- | --- |
| Working tree preserved | PASS |
| No reset/stash/overwrite/destructive Git operation | PASS |
| Existing `.venv` left unchanged | PASS |
| Isolated release copy created | PASS |
| Local tests | PASS, 20/20 |
| Feature/action/causal parity | PASS |
| Local Streamlit health | PASS, HTTP 200 `/healthz` |
| Six-combination model loading/inference | PASS |
| Python 3.12 clean install | BLOCKED: interpreter unavailable |
| Publication permissions | BLOCKED: 0/6 confirmed |
| Git commit and push | NOT PERFORMED |
| Streamlit Cloud deployment | NOT PERFORMED |
| Browser visual/download acceptance | PENDING |

The candidate is ready for human review and approval, not for automatic publication. The next safe action is to install or provide Python 3.12, obtain the six publication approvals, review the exact diff/staging plan, and then repeat the validation commands in the separate Python 3.12 environment before committing.
