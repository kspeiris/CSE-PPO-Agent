"""Frozen checkpoint inference for FundOpt V3's five-action policy."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import pickle

import numpy as np
import pandas as pd
import torch
from torch import nn

from .core import (
    ACTION_NAMES,
    FEE,
    FUNDS,
    HOLD,
    ROOT,
    SHIFT,
    START,
    TARGETS,
    V3_RESULTS,
    ActorCritic,
    FEATURE_NAMES,
    load_forecast_audit,
    load_nav,
    raw_features,
)


class InferenceError(ValueError):
    """Raised when a V3 artifact cannot support valid inference."""


class Forecast(nn.Module):
    """The frozen V2 LSTM architecture reused by V3."""

    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(3, 32, batch_first=True)
        self.out = nn.Linear(32, 9)

    def forward(self, x):
        return self.out(self.lstm(x)[0][:, -1]).reshape(-1, 3, 3)


@dataclass(frozen=True)
class Runtime:
    source: str
    folder: Path
    variant: str
    seed: str
    ppo_path: Path
    lstm_path: Path | None
    allocations_path: Path
    audit_path: Path
    config: dict
    nav: pd.DataFrame
    predictions: np.ndarray
    actor_critic: ActorCritic
    ppo_mean: np.ndarray
    ppo_std: np.ndarray
    forecast: Forecast | None
    forecast_mean: np.ndarray | None
    forecast_std: np.ndarray | None
    forecast_fit_end: int | None


def _tag(variant: str) -> str:
    if variant == "V3 PPO + LSTM":
        return "lstm"
    if variant == "V3 PPO without LSTM":
        return "no_lstm"
    raise InferenceError(f"Unsupported V3 variant: {variant}")


def available_model_sources():
    if (V3_RESULTS / "v3_run_config.json").is_file():
        return {"V3 local results": V3_RESULTS}
    return {}


def available_seeds(source: str, variant: str):
    if source not in available_model_sources():
        return []
    tag = _tag(variant)
    return sorted(
        {
            path.stem.rsplit("_", 1)[-1]
            for path in V3_RESULTS.glob(f"ppo_v3_{tag}_*.pt")
            if path.stem.rsplit("_", 1)[-1].isdigit()
        },
        key=int,
    )


def _trusted(path: Path) -> Path:
    path = Path(path).resolve()
    if path.parent != V3_RESULTS.resolve():
        raise InferenceError("V3 inference accepts only the repository-owned v3_results directory")
    return path


def _load_checkpoint(path: Path):
    path = _trusted(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except (TypeError, pickle.UnpicklingError):
        # The LSTM compatibility fallback is limited to repository-owned files.
        return torch.load(path, map_location="cpu", weights_only=False)


def _finite(values, label):
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise InferenceError(f"{label} contains non-finite values")
    return values


def load_runtime(source: str, variant: str, seed: str) -> Runtime:
    if source not in available_model_sources():
        raise InferenceError("V3 model artifacts are not available")
    seed = str(seed)
    tag = _tag(variant)
    folder = V3_RESULTS
    ppo_path = folder / f"ppo_v3_{tag}_{seed}.pt"
    lstm_path = folder / "lstm_model.pt" if variant == "V3 PPO + LSTM" else None
    allocations_path = folder / f"allocations_v3_{tag}_{seed}.csv"
    audit_path = folder / "forecast_audit.csv"
    for path in [ppo_path, allocations_path, audit_path] + ([] if lstm_path is None else [lstm_path]):
        if not path.is_file():
            raise InferenceError(f"Required V3 artifact is missing: {path.name}")
    config = json.loads((folder / "v3_run_config.json").read_text())
    blob = _load_checkpoint(ppo_path)
    if blob.get("version") != "3.0.0" or int(blob.get("action_count", -1)) != 5:
        raise InferenceError("Checkpoint is not a V3 five-action artifact")
    if blob.get("variant") != variant or str(blob.get("seed")) != seed:
        raise InferenceError("Checkpoint metadata does not match selected V3 variant and seed")
    if int(blob.get("input_dim", -1)) != 24:
        raise InferenceError("V3 checkpoint does not have the 24-value observation contract")
    mean = _finite(blob.get("mean"), "V3 PPO feature mean")
    std = _finite(blob.get("std"), "V3 PPO feature standard deviation")
    if len(mean) != 19 or len(std) != 19 or (std <= 0).any():
        raise InferenceError("V3 PPO normalization must contain 19 positive feature scales")
    model = ActorCritic()
    try:
        model.load_state_dict(blob["model_state"], strict=True)
    except (KeyError, RuntimeError) as exc:
        raise InferenceError("V3 checkpoint is incompatible with the five-action actor-critic") from exc
    model.eval()
    nav = load_nav()
    predictions = load_forecast_audit(audit_path, nav)
    forecast = None
    forecast_mean = forecast_std = None
    forecast_fit_end = None
    if lstm_path is not None:
        lstm_blob = _load_checkpoint(lstm_path)
        forecast_mean = _finite(lstm_blob.get("mean"), "LSTM return mean")
        forecast_std = _finite(lstm_blob.get("std"), "LSTM return standard deviation")
        forecast_fit_end = int(lstm_blob.get("fit_end", -1))
        if len(forecast_mean) != 3 or len(forecast_std) != 3 or (forecast_std <= 0).any():
            raise InferenceError("LSTM checkpoint normalization is invalid")
        if not 0 <= forecast_fit_end < len(nav):
            raise InferenceError("LSTM fit_end is outside the original NAV history")
        forecast = Forecast()
        try:
            forecast.load_state_dict(lstm_blob["model_state"], strict=True)
        except (KeyError, RuntimeError) as exc:
            raise InferenceError("Reused LSTM checkpoint is incompatible with its architecture") from exc
        forecast.eval()
    return Runtime(
        source=source,
        folder=folder,
        variant=variant,
        seed=seed,
        ppo_path=ppo_path,
        lstm_path=lstm_path,
        allocations_path=allocations_path,
        audit_path=audit_path,
        config=config,
        nav=nav,
        predictions=predictions,
        actor_critic=model,
        ppo_mean=mean,
        ppo_std=std,
        forecast=forecast,
        forecast_mean=forecast_mean,
        forecast_std=forecast_std,
        forecast_fit_end=forecast_fit_end,
    )


def inference_window(runtime: Runtime):
    start = pd.Timestamp(runtime.config["test_start"])
    end = pd.Timestamp(runtime.config["test_end"])
    valid = runtime.nav.index[(runtime.nav.index >= start) & (runtime.nav.index <= end)]
    if len(valid) == 0:
        raise InferenceError("No held-out inference dates are available")
    return valid[0], valid[-1]


def _current_forecast(runtime: Runtime, prefix: pd.DataFrame):
    if runtime.forecast is None:
        return None
    if len(prefix) < 7:
        raise InferenceError("At least seven observations are required for LSTM inference")
    returns = np.vstack([np.zeros(3), np.diff(np.log(prefix[["Growth NAV", "Balanced NAV", "Income NAV"]].to_numpy()), axis=0)])
    z = (returns - runtime.forecast_mean) / runtime.forecast_std
    inputs = torch.tensor(z[-7:], dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        forecast = runtime.forecast(inputs).cpu().numpy()[0]
    return _finite(forecast * runtime.forecast_std + runtime.forecast_mean, "LSTM forecast")


def _state(runtime: Runtime, as_of, mode: str, capital: float):
    if mode == "New portfolio (equal-weight reset)":
        if not np.isfinite(capital) or capital <= 0:
            raise InferenceError("Initial capital must be positive and finite")
        weights = np.ones(3) / 3
        value = float(capital)
        peak = value
        provenance = "V3 reset semantics: equal weights, supplied capital, zero initial drawdown."
    elif mode == "Saved historical continuation":
        allocation = pd.read_csv(runtime.allocations_path, parse_dates=["Date"])
        row = allocation[allocation.Date == as_of]
        if row.empty:
            raise InferenceError("Selected date is not present in the V3 saved allocation trajectory")
        row = row.iloc[0]
        weights = _finite(row[FUNDS].to_numpy(float), "Saved current weights")
        value = float(row["NAV"])
        peak = float(allocation[allocation.Date <= as_of]["NAV"].cummax().iloc[-1])
        provenance = "Reconstructed from the saved V3 allocation trajectory through the selected date."
    else:
        raise InferenceError(f"Unsupported portfolio initialization mode: {mode}")
    if not np.isclose(weights.sum(), 1) or (weights < -1e-8).any() or not np.isfinite(peak) or peak <= 0:
        raise InferenceError("Portfolio state is not a valid fully invested state")
    return weights, value, peak, provenance


def _weights(weights, value):
    return {fund: {"weight": float(weight), "amount_lkr": float(value * weight)} for fund, weight in zip(FUNDS, weights)}


def _execution_preview(weights, value, action):
    if action == HOLD:
        return weights.copy(), 0.0, value, 0.0, 0.0, False
    target = TARGETS[action]
    turnover = float(np.abs(target - weights).sum() / 2)
    factor = min(1.0, SHIFT / max(turnover, 1e-12))
    realized = weights + (target - weights) * factor
    executed_turnover = float(np.abs(realized - weights).sum() / 2)
    fee = float(value * FEE * np.abs(realized - weights).sum())
    return realized, fee, float(value - fee), turnover, executed_turnover, executed_turnover > 1e-12


def _forecast_rows(forecast):
    if forecast is None:
        return []
    rows = []
    for step in range(3):
        for fund_index, fund in enumerate(FUNDS):
            log_return = float(forecast[step, fund_index])
            rows.append(
                {
                    "step_ahead": step + 1,
                    "fund": fund,
                    "predicted_log_return": log_return,
                    "predicted_simple_return_%": float(np.expm1(log_return) * 100),
                }
            )
    return rows


def run_inference(runtime: Runtime, as_of, capital=START, mode="New portfolio (equal-weight reset)"):
    as_of = pd.Timestamp(as_of)
    low, high = inference_window(runtime)
    if as_of < low or as_of > high or as_of not in runtime.nav.index:
        raise InferenceError(f"As-of date must be an observed held-out date from {low.date()} to {high.date()}")
    prefix = runtime.nav.loc[:as_of].copy()
    forecast = _current_forecast(runtime, prefix)
    pred = None
    if runtime.forecast is not None:
        pred = runtime.predictions[: len(prefix)].copy()
        pred[-1] = forecast
    raw, cross = raw_features(prefix, pred)
    normalized = np.clip((raw[-1] - runtime.ppo_mean) / runtime.ppo_std, -8, 8)
    weights, value, peak, provenance = _state(runtime, as_of, mode, capital)
    observation = np.r_[normalized, weights, np.log(value / START), value / peak - 1].astype(np.float32)
    if observation.shape != (24,) or not np.isfinite(observation).all():
        raise InferenceError("V3 inference observation is not a finite 24-value vector")
    with torch.no_grad():
        distribution, critic = runtime.actor_critic(torch.tensor(observation))
        probabilities = distribution.probs.cpu().numpy()
    probabilities = _finite(probabilities, "V3 policy probabilities")
    action = int(probabilities.argmax())
    realized, fee, after_fee, turnover, executed_turnover, traded = _execution_preview(weights, value, action)
    cross_positions = np.flatnonzero(cross)
    since_cross = int(len(prefix) - 1 - cross_positions[-1]) if len(cross_positions) else int(len(prefix) - 1)
    decision = "HOLD" if action == HOLD else "REBALANCE"
    return {
        "version": "V3",
        "source": runtime.source,
        "variant": runtime.variant,
        "seed": runtime.seed,
        "as_of": as_of.strftime("%Y-%m-%d"),
        "mode": mode,
        "state_provenance": provenance,
        "decision": decision,
        "selected_action": action,
        "action_name": ACTION_NAMES[action],
        "trade_required": bool(traded),
        "trade_status": "No simulated rebalance trades" if action == HOLD else ("Executed shift preview" if traded else "Target already matches current weights"),
        "portfolio_peak_lkr": float(peak),
        "ppo_checkpoint": str(runtime.ppo_path.relative_to(ROOT)),
        "lstm_checkpoint": None if runtime.lstm_path is None else str(runtime.lstm_path.relative_to(ROOT)),
        "configuration": runtime.config["config"],
        "observation_dim": 24,
        "feature_names": list(FEATURE_NAMES),
        "observation": observation.astype(float).tolist(),
        "critic_value": float(critic.item()),
        "policy_probabilities": [
            {"action": index, "name": ACTION_NAMES[index], "probability": float(probabilities[index])}
            for index in range(5)
        ],
        "decision_evidence": {
            "macd_cross_at_as_of": bool(cross[-1]),
            "observations_since_last_causal_cross": since_cross,
            "source_note": "These are observed causal features and policy outputs, not a natural-language causal explanation of the policy.",
        },
        "forecast_rows": _forecast_rows(forecast),
        "current_weights": _weights(weights, value),
        "target_weights": _weights(weights if action == HOLD else TARGETS[action], value),
        "preview_weights": _weights(realized, after_fee),
        "execution": {
            "decision": decision,
            "hold": action == HOLD,
            "turnover_before_cap": turnover,
            "executed_turnover": executed_turnover,
            "shift_limit": SHIFT,
            "fee_per_side": FEE,
            "estimated_fee_lkr": fee,
            "value_before_fee_lkr": value,
            "value_after_fee_lkr": after_fee,
        },
    }


def result_csv(result):
    rows = []
    for item in result["policy_probabilities"]:
        rows.append(
            {
                "record_type": "policy_probability",
                "version": "V3",
                "variant": result["variant"],
                "seed": result["seed"],
                "as_of": result["as_of"],
                "action": item["action"],
                "action_name": item["name"],
                "probability": item["probability"],
            }
        )
    for item in result["forecast_rows"]:
        rows.append({"record_type": "lstm_forecast", "version": "V3", "variant": result["variant"], "seed": result["seed"], "as_of": result["as_of"], **item})
    for allocation_type in ["current_weights", "target_weights", "preview_weights"]:
        for fund, item in result[allocation_type].items():
            rows.append({"record_type": allocation_type, "version": "V3", "variant": result["variant"], "seed": result["seed"], "as_of": result["as_of"], "fund": fund, **item})
    rows.append({"record_type": "execution", "version": "V3", "variant": result["variant"], "seed": result["seed"], "as_of": result["as_of"], **result["execution"]})
    return pd.DataFrame(rows)

