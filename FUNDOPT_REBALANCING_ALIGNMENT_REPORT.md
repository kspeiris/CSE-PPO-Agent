# FundOpt — Rebalancing Objective Alignment Report

Audit date: 2026-12-11  
Repository: `CSE_PPO_Agent_V2`  
Branch: `Bugfix`  
Scope: original PPO/LSTM decision semantics, HOLD/REBALANCE support, current-state support, and dashboard alignment boundary

## 1. Decision

**The current trained PPO/LSTM checkpoints do not contain a learned HOLD-versus-REBALANCE decision.** They contain a four-class target-allocation policy. I did not add a fifth action, invent a HOLD result, alter the reward/action space, retrain, or change any checkpoint.

The requested HOLD behavior cannot be implemented as a genuine learned model output without a scientific methodology change. The correct next step is to approve one of the explicit designs in Section 7 before changing the dashboard or research code.

## 2. Exact original decision mechanism

### PPO decision timing

In `ppo_v2.py`, the environment starts each transition at the current observation index and the policy selects one of four allocation actions. The transition ends at the first of:

1. the next MACD event crossing within the next ten observed rows; or
2. ten observed rows if no crossing occurs.

The relevant implementation is:

```python
end = min(t + 10, self.end)
hits = np.flatnonzero(self.cross[t + 1:end + 1])
end = t + 1 + int(hits[0]) if len(hits) else end
...
delta = TARGETS[a] - self.w
new = self.w + delta * min(1., SHIFT / max(np.abs(delta).sum() / 2, 1e-12))
cost = self.v * self.fee * np.abs(new - self.w).sum()
```

Therefore:

- the crossing is a feature/timing condition, not a HOLD gate;
- decisions occur after a prior transition ends, including when no crossing occurred;
- a crossing can shorten the next transition, but it does not cause the policy to abstain;
- the policy always chooses one of the four target portfolios.

The same four-target, always-action structure is present in the older `ppo_agent.py` environment.

### Four trained actions

| Action | Target allocation |
| ---: | --- |
| 0 | Growth 80%, Balanced 10%, Income 10% |
| 1 | Growth 10%, Balanced 80%, Income 10% |
| 2 | Growth 45%, Balanced 45%, Income 10% |
| 3 | Growth 10%, Balanced 10%, Income 80% |

There is no action 4, no `HOLD` label in the checkpoints, and no saved action/trajectory column that represents abstention.

### Execution semantics

When an action is executed, the environment first applies market movement under the current holdings, then moves toward the selected target subject to the 30 percentage-point one-way shift cap. It charges the 0.125% fee on the total executed buy-plus-sell weight change. This can happen on each observed row in the transition, even when the selected target remains the same, because market movement changes the current weights.

This is a gradual target-tracking simulation, not an explicit “rebalance once or do nothing” classifier.

## 3. Current implementation versus requested objective

| Requirement | Finding |
| --- | --- |
| Historical NAV and market-feature analysis | Implemented |
| Causal LSTM forecasts | Implemented for PPO + LSTM |
| PPO target allocation | Implemented |
| Gradual shift constraint and fees | Implemented |
| Explicit learned HOLD/REBALANCE output | **Not implemented and not present in checkpoints** |
| Existing rule-based HOLD gate | **Not present** |
| User-defined current weights | **Not supported as a complete valid 24-value state** |
| Live market data | Not implemented |

The current dashboard’s “selected action” is a policy target, not a claim that the model learned whether trading should occur. Its existing execution preview correctly shows current weights, target weights, post-shift weights, weight changes, and estimated fees, but it should not be relabeled as a learned HOLD/REBALANCE decision without an approved gate.

## 4. Saved-trajectory evidence

The saved trajectories were compared with the causal MACD crossing series and the current allocation at each action start.

| Variant / seed | Decisions | Starts on crossing | Starts without crossing | Target already equal at start | Observed rows per transition |
| --- | ---: | ---: | ---: | ---: | --- |
| PPO + LSTM / 42 | 102 | 78 | 24 | 69 | 1–10 |
| PPO + LSTM / 73 | 102 | 78 | 24 | 53 | 1–10 |
| PPO + LSTM / 101 | 102 | 78 | 24 | 51 | 1–10 |
| PPO without LSTM / 42 | 81 | 49 | 32 | 39 | 1–10 |
| PPO without LSTM / 73 | 81 | 49 | 32 | 32 | 1–10 |
| PPO without LSTM / 101 | 81 | 49 | 32 | 33 | 1–10 |

The “target already equal” rows are not valid learned HOLD examples. In the original environment, later market drift still causes target-tracking execution and fees. They only show that a selected target can happen to equal the current allocation at an action start.

## 5. Reproducible model-backed REBALANCE example

Using `my_results`, PPO + LSTM, seed 42, saved historical continuation, as-of `2023-01-02`, and the existing LKR 300,000 state:

```text
PPO output: Action 3 / Income focus
Current: Growth 33.33%, Balanced 33.33%, Income 33.33%
Target:  Growth 10.00%, Balanced 10.00%, Income 80.00%
Post-shift preview: Growth 18.33%, Balanced 18.33%, Income 63.33%
Estimated fee: LKR 225.00
```

The preview applies the existing 30 percentage-point shift cap with zero market movement during the preview. It is a genuine model-backed target-allocation result and can be displayed as **REBALANCE** only if that label is explicitly defined as a rule-based interpretation such as “the selected target differs from current weights.” It is not a fifth model action.

## 6. HOLD result and current-portfolio limitations

### Genuine HOLD example

No genuine HOLD example exists in the current trained model or original environment. A saved row whose current weights equal the selected target is not a HOLD action because the environment still performs target tracking after market movement.

### User-defined allocations

The dashboard currently supports:

- a new portfolio with equal weights and supplied capital; or
- a saved historical continuation with current weights, NAV, and high-water mark reconstructed from the saved allocation trajectory.

It does not safely accept arbitrary user weights. A valid custom state also needs a positive portfolio value, high-water mark/drawdown state, the model’s causal signal state, and a reproducible portfolio-history convention. Supplying only three weights would fabricate part of the 24-value PPO observation. No custom-weight input was added.

## 7. Design options requiring approval

### Option A — Separate rule-based execution gate

Keep the existing four-action PPO checkpoint unchanged. Run the policy to obtain a target, then apply a separately documented deterministic gate, for example:

```text
if the approved causal rebalance condition is false:
    HOLD — preserve current holdings and charge no rebalance fee
else:
    REBALANCE — apply the PPO target, shift cap, and fee preview
```

The gate’s condition must be specified and evaluated as a new experimental methodology. Possible inputs include a MACD crossing, target/current weight distance, or another approved causal threshold, but none is currently defined as the research gate. The dashboard must label this as **rule-based HOLD/REBALANCE around a PPO target**, not learned PPO intelligence. It would need new tests and a separate evaluation report.

### Option B — Retrained learned HOLD action

Add a fifth action representing HOLD, revise the environment transition and reward semantics, retrain all required seeds, regenerate artifacts, and repeat scientific validation. This is a new model, not a dashboard-only change, and is outside the current request boundary.

### Recommended boundary

For the current thesis evidence, preserve the validated four-action research result and obtain approval for Option A only if an explicit HOLD/REBALANCE presentation is mandatory. If the research claim requires the decision itself to be learned, use Option B and report the model as a new experiment.

## 8. Validation performed

The existing source and dashboard suite was repeated without changing the implementation:

```text
test_v2.py:                         4 passed
streamlit_app/test_dashboard.py:   8 passed
streamlit_app/test_inference.py:    7 passed
streamlit_app/test_ui.py:           1 AppTest passed
Total:                              20/20 passed
```

Previously established release checks also remain valid:

- feature parity: 2,064 rows per variant, maximum absolute difference `0.0`;
- saved action parity: 549/549 decisions, zero mismatches;
- future-only perturbation: earlier observation and selected action unchanged;
- all six checkpoint combinations: valid 24-value observations;
- known example: Action 3, 10/10/80 target, LKR 225 fee;
- all seven dashboard workspaces: AppTest passed.

## 9. Final status

- **Changes made:** no source, model, dataset, result, or checkpoint changes. This report is the only new deliverable for this alignment audit.
- **Current model satisfies allocation objective:** yes, for selecting among four target portfolios and applying the original simulated constraints.
- **Current model satisfies explicit HOLD/REBALANCE objective:** no; not without an approved rule-based gate or retrained five-action model.
- **Retraining necessary:** yes for a genuinely learned HOLD action; no for preserving the current four-action PPO research model.
- **Real trading:** not supported.
- **Commit, push, deployment:** not performed.

The implementation should stop at this boundary until the researcher approves Option A or Option B and defines the corresponding scientific evaluation protocol.
