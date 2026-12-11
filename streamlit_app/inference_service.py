"""CPU-only, checkpoint-backed inference for the supported three-fund model.

This module deliberately does not import the training entry points.  The small
network definitions below mirror the architectures in ``ppo_v2.py`` so the
saved state dictionaries can be checked and loaded without starting training.
Only repository-owned artifact directories are accepted; users cannot upload
arbitrary checkpoints through the dashboard.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import pickle

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.distributions import Categorical

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORKBOOK = ROOT / "CSE_Daily_Formula_Fund_Builder_15_Stocks.xlsx"

FUND_COLUMNS = ["Growth NAV", "Balanced NAV", "Income NAV"]
FUNDS = ["Growth", "Balanced", "Income"]
TARGETS = {
    0: ("Growth focus", [80, 10, 10]),
    1: ("Balanced focus", [10, 80, 10]),
    2: ("Growth + Balanced", [45, 45, 10]),
    3: ("Income focus", [10, 10, 80]),
}
TARGET_ARRAY = np.asarray([value[1] for value in TARGETS.values()], dtype=np.float64) / 100.0
START = 300_000.0
FEE = 0.00125
SHIFT = 0.30
WARM = 240
OBSERVATION_DIM = 24
FEATURE_DIM = 19

FEATURE_NAMES = (
    [f"Observed EMA(6)/NAV · {fund}" for fund in FUNDS]
    + [f"Observed MACD histogram/NAV · {fund}" for fund in FUNDS]
    + [f"Forecast EMA(6)/NAV · {fund}" for fund in FUNDS]
    + [f"Forecast MACD histogram/NAV · {fund}" for fund in FUNDS]
    + ["Observations since signal crossing"]
    + [f"Five-observation return · {fund}" for fund in FUNDS]
    + [f"Twenty-observation volatility · {fund}" for fund in FUNDS]
)

MODEL_SOURCES = {
    "My local results": ROOT / "my_results",
    "Repository outputs": ROOT / "outputs",
}
INTERNAL_VARIANTS = {"PPO + LSTM": "PPO LSTM", "PPO without LSTM": "PPO no LSTM"}


class Forecast(nn.Module):
    """Architecture matching ``ppo_v2.Forecast`` exactly."""

    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(3, 32, batch_first=True)
        self.out = nn.Linear(32, 9)

    def forward(self, x):
        return self.out(self.lstm(x)[0][:, -1]).reshape(-1, 3, 3)


class AC(nn.Module):
    """Architecture matching ``ppo_v2.AC`` exactly."""

    def __init__(self, n):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(n, 100), nn.Tanh(), nn.Linear(100, 4))
        self.critic = nn.Sequential(nn.Linear(n, 100), nn.Tanh(), nn.Linear(100, 1))

    def forward(self, x):
        return Categorical(logits=self.actor(x)), self.critic(x).squeeze(-1)


@dataclass(frozen=True)
class Runtime:
    source: str
    folder: Path
    variant: str
    seed: str
    ppo_path: Path
    lstm_path: Path | None
    forecast_audit_path: Path
    allocations_path: Path
    config_path: Path
    nav: pd.DataFrame
    config: dict
    ppo: AC
    ppo_mean: np.ndarray
    ppo_std: np.ndarray
    forecast: Forecast | None
    forecast_mean: np.ndarray | None
    forecast_std: np.ndarray | None
    forecast_fit_end: int | None


class InferenceError(ValueError):
    """Raised when trusted artifacts cannot support a valid inference run."""


def _tag(variant):
    if variant == "PPO + LSTM":
        return "lstm"
    if variant == "PPO without LSTM":
        return "no_lstm"
    raise InferenceError(f"Unsupported model variant: {variant}")


def available_model_sources():
    """Return repository-owned folders that contain the required run metadata."""
    return {
        name: folder
        for name, folder in MODEL_SOURCES.items()
        if (folder / "run_config.json").is_file() and (folder / "test_metrics.csv").is_file()
    }


def available_seeds(source, variant):
    folder = available_model_sources().get(source)
    if folder is None:
        return []
    tag = _tag(variant)
    seeds = []
    for path in sorted(folder.glob(f"ppo_{tag}_*.pt")):
        seed = path.stem.rsplit("_", 1)[-1]
        if seed.isdigit():
            seeds.append(seed)
    return sorted(set(seeds), key=int)


def _trusted(path):
    path = Path(path).resolve()
    allowed = {folder.resolve() for folder in MODEL_SOURCES.values()}
    if path.parent not in allowed:
        raise InferenceError("Only repository-owned model artifact folders are supported")
    return path


def _load_checkpoint(path):
    path = _trusted(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except (TypeError, pickle.UnpicklingError):  # Trusted repository artifact compatibility.
        # These checkpoints contain small NumPy scalar metadata in addition to
        # tensors.  The path has already been restricted to repository-owned
        # artifacts, so the compatibility fallback is not exposed to uploads.
        try:
            return torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:  # Compatibility with older supported PyTorch releases.
            return torch.load(path, map_location="cpu")


def _finite(values, label):
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise InferenceError(f"{label} contains non-finite values")
    return values


def load_market_history():
    """Load the original three-fund NAV history used by the research code."""
    if not WORKBOOK.is_file():
        raise FileNotFoundError(f"Required original workbook is missing: {WORKBOOK}")
    nav = pd.read_excel(WORKBOOK, sheet_name="Daily NAV & Drawdown", usecols=["Date"] + FUND_COLUMNS)
    nav["Date"] = pd.to_datetime(nav["Date"], errors="raise")
    nav = nav.set_index("Date").sort_index().astype(float)
    if nav.index.has_duplicates or not np.isfinite(nav.to_numpy()).all() or (nav <= 0).any().any():
        raise InferenceError("Original NAV history is not unique, finite and positive")
    return nav


def _read_config(folder):
    config_path = folder / "run_config.json"
    try:
        config = json.loads(config_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise InferenceError(f"Cannot read run configuration: {config_path}") from exc
    required = {"config", "train_end", "test_start", "test_end"}
    if not required.issubset(config):
        raise InferenceError("run_config.json does not contain the required provenance fields")
    return config


def load_runtime(source, variant, seed):
    """Load and validate one trusted PPO/LSTM checkpoint pair on CPU."""
    folder = available_model_sources().get(source)
    if folder is None:
        raise InferenceError(f"No verified model artifacts are available for {source}")
    seed = str(seed)
    tag = _tag(variant)
    ppo_path = folder / f"ppo_{tag}_{seed}.pt"
    lstm_path = folder / "lstm_model.pt" if variant == "PPO + LSTM" else None
    audit_path = folder / "forecast_audit.csv"
    allocations_path = folder / f"allocations_{tag}_{seed}.csv"
    for path in [ppo_path, audit_path, allocations_path] + ([] if lstm_path is None else [lstm_path]):
        if not path.is_file():
            raise InferenceError(f"Required inference artifact is missing: {path.name}")

    nav = load_market_history()
    config = _read_config(folder)
    ppo_blob = _load_checkpoint(ppo_path)
    if ppo_blob.get("variant") != INTERNAL_VARIANTS[variant] or str(ppo_blob.get("seed")) != seed:
        raise InferenceError(f"Checkpoint metadata does not match {variant}, seed {seed}")
    if int(ppo_blob.get("input_dim", -1)) != OBSERVATION_DIM:
        raise InferenceError("PPO checkpoint does not have the expected 24-value observation input")
    ppo_mean = _finite(ppo_blob.get("mean"), "PPO feature mean")
    ppo_std = _finite(ppo_blob.get("std"), "PPO feature standard deviation")
    if len(ppo_mean) != FEATURE_DIM or len(ppo_std) != FEATURE_DIM or (ppo_std <= 0).any():
        raise InferenceError("PPO checkpoint normalization must contain 19 positive feature scales")
    ppo = AC(OBSERVATION_DIM)
    try:
        ppo.load_state_dict(ppo_blob["model_state"], strict=True)
    except (KeyError, RuntimeError) as exc:
        raise InferenceError("PPO checkpoint is incompatible with the original actor-critic architecture") from exc
    ppo.eval()

    forecast = None
    forecast_mean = forecast_std = None
    forecast_fit_end = None
    if lstm_path is not None:
        lstm_blob = _load_checkpoint(lstm_path)
        forecast_mean = _finite(lstm_blob.get("mean"), "LSTM return mean")
        forecast_std = _finite(lstm_blob.get("std"), "LSTM return standard deviation")
        forecast_fit_end = int(lstm_blob.get("fit_end", -1))
        if len(forecast_mean) != 3 or len(forecast_std) != 3 or (forecast_std <= 0).any():
            raise InferenceError("LSTM checkpoint normalization must contain three positive return scales")
        if not 0 <= forecast_fit_end < len(nav):
            raise InferenceError("LSTM checkpoint fit_end is outside the original NAV history")
        forecast = Forecast()
        try:
            forecast.load_state_dict(lstm_blob["model_state"], strict=True)
        except (KeyError, RuntimeError) as exc:
            raise InferenceError("LSTM checkpoint is incompatible with the original forecast architecture") from exc
        forecast.eval()

    return Runtime(
        source=source,
        folder=folder,
        variant=variant,
        seed=seed,
        ppo_path=ppo_path,
        lstm_path=lstm_path,
        forecast_audit_path=audit_path,
        allocations_path=allocations_path,
        config_path=folder / "run_config.json",
        nav=nav,
        config=config,
        ppo=ppo,
        ppo_mean=ppo_mean,
        ppo_std=ppo_std,
        forecast=forecast,
        forecast_mean=forecast_mean,
        forecast_std=forecast_std,
        forecast_fit_end=forecast_fit_end,
    )


def inference_window(runtime):
    """Return the held-out window where checkpoint use is not training leakage."""
    start = pd.Timestamp(runtime.config["test_start"])
    end = pd.Timestamp(runtime.config["test_end"])
    valid = runtime.nav.index[(runtime.nav.index >= start) & (runtime.nav.index <= end)]
    if len(valid) == 0:
        raise InferenceError("The original NAV history has no valid held-out inference dates")
    return valid[0], valid[-1]


def _audit_predictions(runtime, prefix):
    """Load causal historical forecasts and leave the current row for the model."""
    if runtime.forecast is None:
        return None
    audit = pd.read_csv(runtime.forecast_audit_path, parse_dates=["origin", "fit_end"])
    columns = [f"{i}_{j}" for i in range(3) for j in range(3)]
    if not set(["origin", "fit_end"] + columns).issubset(audit.columns):
        raise InferenceError("Forecast audit is missing the nine saved forecast values")
    pred = np.zeros((len(prefix), 3, 3), dtype=np.float64)
    positions = {date: i for i, date in enumerate(prefix.index)}
    for _, row in audit.iterrows():
        origin = pd.Timestamp(row["origin"])
        if origin in positions:
            # The training export names columns as fund_step, while the model
            # output is indexed as step, fund.
            pred[positions[origin]] = _finite(row[columns].to_numpy(float), "Saved forecast audit").reshape(3, 3).T
    return pred


def _current_forecast(runtime, prefix):
    if runtime.forecast is None:
        return None
    if len(prefix) < 7:
        raise InferenceError("At least seven historical return observations are required for LSTM inference")
    returns = np.vstack([np.zeros(3), np.diff(np.log(prefix[FUND_COLUMNS].to_numpy()), axis=0)])
    z = (returns - runtime.forecast_mean) / runtime.forecast_std
    x = torch.tensor(z[-7:], dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        forecast = runtime.forecast(x).cpu().numpy()[0]
    forecast = forecast * runtime.forecast_std + runtime.forecast_mean
    return _finite(forecast, "LSTM forecast").reshape(3, 3)


def _raw_features(nav, pred=None):
    """Behavior-preserving copy of ppo_v2.features before normalization."""
    p = nav[FUND_COLUMNS].to_numpy(dtype=float)
    a, b, c = [nav[FUND_COLUMNS].ewm(span=k, adjust=False).mean().to_numpy() for k in [6, 12, 26]]
    sig = pd.DataFrame(b - c, index=nav.index).ewm(span=9, adjust=False).mean().to_numpy()
    h = (b - c - sig) / p
    observed = np.column_stack([a / p - 1, h])
    extra = np.zeros_like(observed)
    if pred is not None:
        a, b, c, sig, p = [x.copy() for x in [a, b, c, sig, p]]
        for k in range(3):
            p *= np.exp(pred[:, k])
            a += (p - a) * 2 / 7
            b += (p - b) * 2 / 13
            c += (p - c) * 2 / 27
            sig += (b - c - sig) * 2 / 10
        event = (b - c - sig) / p
        extra = np.column_stack([a / p - 1, event])
    else:
        event = h
    cross = np.r_[False, np.any(np.sign(event[1:]) != np.sign(event[:-1]), axis=1)]
    since = np.zeros(len(nav))
    last = 0
    for i in range(len(nav)):
        if cross[i]:
            last = i
        since[i] = i - last
    features = np.column_stack([
        observed,
        extra,
        since,
        nav[FUND_COLUMNS].pct_change(5).fillna(0).to_numpy(),
        nav[FUND_COLUMNS].pct_change().rolling(20).std().fillna(0).to_numpy(),
    ])
    if features.shape[1] != FEATURE_DIM:
        raise InferenceError(f"Feature construction produced {features.shape[1]} values, expected {FEATURE_DIM}")
    return _finite(features, "Raw PPO features"), cross


def _state_from_mode(runtime, as_of, mode, capital):
    if mode == "New portfolio (equal-weight reset)":
        if not np.isfinite(capital) or capital <= 0:
            raise InferenceError("Initial capital must be positive and finite")
        weights = np.ones(3, dtype=np.float64) / 3
        value = float(capital)
        peak = value
        provenance = "Original environment reset semantics: equal weights, supplied capital, zero drawdown."
    elif mode == "Saved historical continuation":
        alloc = pd.read_csv(runtime.allocations_path, parse_dates=["Date"])
        row = alloc[alloc.Date == as_of]
        if row.empty:
            raise InferenceError("Selected date is not available in the saved allocation trajectory")
        row = row.iloc[0]
        weights = _finite(row[FUNDS].to_numpy(float), "Saved current weights")
        value = float(row["NAV"])
        prior = alloc[alloc.Date <= as_of]
        peak = float(prior["NAV"].cummax().iloc[-1])
        provenance = "Reconstructed from the saved allocation trajectory through the selected held-out date."
    else:
        raise InferenceError(f"Unsupported portfolio initialization mode: {mode}")
    if not np.isclose(weights.sum(), 1) or (weights < -1e-8).any() or not np.isfinite(peak) or peak <= 0:
        raise InferenceError("Portfolio state is not a valid finite fully invested state")
    return weights, value, peak, provenance


def _execution_preview(weights, value, target):
    turnover = np.abs(target - weights).sum() / 2
    factor = min(1.0, SHIFT / max(turnover, 1e-12))
    realized = weights + (target - weights) * factor
    fee = value * FEE * np.abs(realized - weights).sum()
    return realized, float(fee), float(value - fee), float(turnover)


def _forecast_rows(forecast):
    if forecast is None:
        return []
    rows = []
    for step in range(3):
        for fund_index, fund in enumerate(FUNDS):
            log_return = float(forecast[step, fund_index])
            rows.append({
                "step_ahead": step + 1,
                "fund": fund,
                "predicted_log_return": log_return,
                "predicted_simple_return_%": float(np.expm1(log_return) * 100),
            })
    return rows


def _serial_weights(weights, value):
    return {fund: {"weight": float(weight), "amount_lkr": float(value * weight)} for fund, weight in zip(FUNDS, weights)}


def run_inference(runtime, as_of, capital=START, mode="New portfolio (equal-weight reset)", state_override=None):
    """Run one deterministic, CPU-only policy inference at a valid held-out date."""
    as_of = pd.Timestamp(as_of)
    window_start, window_end = inference_window(runtime)
    if as_of < window_start or as_of > window_end or as_of not in runtime.nav.index:
        raise InferenceError(f"As-of date must be an observed held-out date from {window_start.date()} to {window_end.date()}")
    if as_of not in runtime.nav.index:
        raise InferenceError("As-of date is not an observed NAV date")
    prefix = runtime.nav.loc[:as_of].copy()
    if len(prefix) < WARM + 1:
        raise InferenceError("Insufficient causal history for the PPO feature warm-up window")

    forecast = _current_forecast(runtime, prefix)
    saved_predictions = _audit_predictions(runtime, prefix)
    if saved_predictions is not None:
        saved_predictions[-1] = forecast
    raw, _ = _raw_features(prefix, saved_predictions)
    normalized_features = np.clip((raw[-1] - runtime.ppo_mean) / runtime.ppo_std, -8, 8)
    if state_override is None:
        weights, value, peak, state_provenance = _state_from_mode(runtime, as_of, mode, capital)
    else:
        weights, value, peak, state_provenance = state_override
    observation = np.r_[normalized_features, weights, np.log(value / START), value / peak - 1].astype(np.float32)
    if observation.shape != (OBSERVATION_DIM,) or not np.isfinite(observation).all():
        raise InferenceError("Constructed PPO observation is not a finite 24-value vector")

    with torch.no_grad():
        distribution, critic_value = runtime.ppo(torch.tensor(observation).unsqueeze(0))
        probabilities = distribution.probs[0].cpu().numpy()
        selected_action = int(probabilities.argmax())
        critic_value = float(critic_value.item())
    probabilities = _finite(probabilities, "PPO action probabilities")
    if not np.isclose(probabilities.sum(), 1) or (probabilities < -1e-7).any():
        raise InferenceError("PPO action probabilities are invalid")
    target = TARGET_ARRAY[selected_action]
    realized, fee, post_fee_value, turnover = _execution_preview(weights, value, target)
    date_str = as_of.strftime("%Y-%m-%d")
    result = {
        "source": runtime.source,
        "variant": runtime.variant,
        "seed": runtime.seed,
        "as_of": date_str,
        "mode": mode,
        "state_provenance": state_provenance,
        "portfolio_peak_lkr": float(peak),
        "ppo_checkpoint": str(runtime.ppo_path.relative_to(ROOT)),
        "lstm_checkpoint": None if runtime.lstm_path is None else str(runtime.lstm_path.relative_to(ROOT)),
        "configuration": runtime.config["config"],
        "lstm_fit_end": None if runtime.forecast_fit_end is None else runtime.nav.index[runtime.forecast_fit_end].strftime("%Y-%m-%d"),
        "observation_dim": int(observation.size),
        "feature_names": list(FEATURE_NAMES),
        "observation": observation.astype(float).tolist(),
        "critic_value": critic_value,
        "selected_action": selected_action,
        "action_name": TARGETS[selected_action][0],
        "policy_probabilities": [
            {"action": action, "name": TARGETS[action][0], "probability": float(probabilities[action])}
            for action in TARGETS
        ],
        "forecast_rows": _forecast_rows(forecast),
        "current_weights": _serial_weights(weights, value),
        "target_weights": _serial_weights(target, value),
        "preview_weights": _serial_weights(realized, post_fee_value),
        "execution": {
            "turnover_before_cap": float(turnover),
            "shift_limit": SHIFT,
            "fee_per_side": FEE,
            "estimated_fee_lkr": fee,
            "value_before_fee_lkr": value,
            "value_after_fee_lkr": post_fee_value,
        },
    }
    return result


def comparison(runtime_a, runtime_b, as_of, capital=START, mode="New portfolio (equal-weight reset)"):
    """Run two variants against the same date and portfolio initialization."""
    first = run_inference(runtime_a, as_of, capital, mode)
    shared_weights = np.asarray([first["current_weights"][fund]["weight"] for fund in FUNDS], dtype=np.float64)
    shared_state = (
        shared_weights,
        float(first["execution"]["value_before_fee_lkr"]),
        float(first["portfolio_peak_lkr"]),
        "Shared portfolio state from the primary model at the selected as-of date.",
    )
    second = run_inference(runtime_b, as_of, capital, mode, state_override=shared_state)
    return [first, second]


def result_csv(result):
    rows = []
    for item in result["policy_probabilities"]:
        rows.append({
            "record_type": "policy_probability",
            "variant": result["variant"],
            "seed": result["seed"],
            "as_of": result["as_of"],
            "action": item["action"],
            "action_name": item["name"],
            "probability": item["probability"],
        })
    for item in result["forecast_rows"]:
        rows.append({
            "record_type": "lstm_forecast",
            "variant": result["variant"],
            "seed": result["seed"],
            "as_of": result["as_of"],
            "fund": item["fund"],
            "step_ahead": item["step_ahead"],
            "predicted_log_return": item["predicted_log_return"],
            "predicted_simple_return_%": item["predicted_simple_return_%"],
        })
    for allocation_type in ["current_weights", "target_weights", "preview_weights"]:
        for fund, item in result[allocation_type].items():
            rows.append({
                "record_type": allocation_type,
                "variant": result["variant"],
                "seed": result["seed"],
                "as_of": result["as_of"],
                "fund": fund,
                "weight": item["weight"],
                "amount_lkr": item["amount_lkr"],
            })
    rows.append({
        "record_type": "execution",
        "variant": result["variant"],
        "seed": result["seed"],
        "as_of": result["as_of"],
        **result["execution"],
    })
    return pd.DataFrame(rows)
