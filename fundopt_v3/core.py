"""Core V3 five-action PPO experiment.

V3 deliberately lives beside, rather than inside, the validated V2 modules.
The feature construction and transition timing mirror V2. The only primary
policy change is a fifth HOLD action with no rebalancing execution or fee.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.distributions import Categorical

ROOT = Path(__file__).resolve().parents[1]
WORKBOOK = ROOT / "CSE_Daily_Formula_Fund_Builder_15_Stocks.xlsx"
V2_RESULTS = ROOT / "my_results"
V3_RESULTS = ROOT / "v3_results"

FUND_COLUMNS = ["Growth NAV", "Balanced NAV", "Income NAV"]
FUNDS = ["Growth", "Balanced", "Income"]
TARGETS = np.asarray(
    [[0.80, 0.10, 0.10], [0.10, 0.80, 0.10], [0.45, 0.45, 0.10], [0.10, 0.10, 0.80]],
    dtype=np.float64,
)
ACTION_NAMES = ["Growth focus", "Balanced focus", "Growth + Balanced", "Income focus", "HOLD"]
HOLD = 4
START = 300_000.0
FEE = 0.00125
SHIFT = 0.30
HORIZON = 10
WARM = 240
OBSERVATION_DIM = 24
FEATURE_DIM = 19
SEEDS = [42, 73, 101]
VALIDATION_SEEDS = [42, 73]
CONFIGS = [
    {"name": "A", "episodes": 20, "lr": 0.0003, "risk": 0.25},
    {"name": "B", "episodes": 35, "lr": 0.0001, "risk": 0.75},
]
FEATURE_NAMES = (
    [f"Observed EMA(6)/NAV · {fund}" for fund in FUNDS]
    + [f"Observed MACD histogram/NAV · {fund}" for fund in FUNDS]
    + [f"Forecast EMA(6)/NAV · {fund}" for fund in FUNDS]
    + [f"Forecast MACD histogram/NAV · {fund}" for fund in FUNDS]
    + ["Observations since signal crossing"]
    + [f"Five-observation return · {fund}" for fund in FUNDS]
    + [f"Twenty-observation volatility · {fund}" for fund in FUNDS]
)


def load_nav(path: Path = WORKBOOK) -> pd.DataFrame:
    """Load and validate the original three-fund NAV history."""
    nav = pd.read_excel(path, sheet_name="Daily NAV & Drawdown", usecols=["Date"] + FUND_COLUMNS)
    nav["Date"] = pd.to_datetime(nav["Date"], errors="raise")
    nav = nav.set_index("Date").sort_index().astype(float)
    if nav.index.has_duplicates or not np.isfinite(nav.to_numpy()).all() or (nav <= 0).any().any():
        raise ValueError("NAV history must be unique, finite and positive")
    return nav


def load_forecast_audit(path: Path, nav: pd.DataFrame) -> np.ndarray:
    """Load saved causal forecast values into step-by-fund order."""
    pred = np.zeros((len(nav), 3, 3), dtype=np.float64)
    audit = pd.read_csv(path, parse_dates=["origin", "fit_end"])
    columns = [f"{i}_{j}" for i in range(3) for j in range(3)]
    required = {"origin", "fit_end", *columns}
    if not required.issubset(audit.columns):
        raise ValueError("forecast_audit.csv is missing required causal forecast columns")
    positions = {date: i for i, date in enumerate(nav.index)}
    for _, row in audit.iterrows():
        origin = pd.Timestamp(row["origin"])
        if origin in positions:
            pred[positions[origin]] = np.asarray(row[columns], dtype=float).reshape(3, 3).T
    if not np.isfinite(pred).all():
        raise ValueError("Forecast audit contains non-finite values")
    return pred


def raw_features(nav: pd.DataFrame, pred: np.ndarray | None = None):
    """Return the V2-compatible causal raw features and crossing flags."""
    if pred is not None and pred.shape != (len(nav), 3, 3):
        raise ValueError("Forecast array must have shape (rows, 3, 3)")
    p = nav[FUND_COLUMNS].to_numpy(dtype=float)
    a, b, c = [nav[FUND_COLUMNS].ewm(span=k, adjust=False).mean().to_numpy() for k in [6, 12, 26]]
    sig = pd.DataFrame(b - c, index=nav.index).ewm(span=9, adjust=False).mean().to_numpy()
    h = (b - c - sig) / p
    observed = np.column_stack([a / p - 1, h])
    extra = np.zeros_like(observed)
    event = h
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
    cross = np.r_[False, np.any(np.sign(event[1:]) != np.sign(event[:-1]), axis=1)]
    since = np.zeros(len(nav))
    last = 0
    for i in range(len(nav)):
        if cross[i]:
            last = i
        since[i] = i - last
    raw = np.column_stack(
        [
            observed,
            extra,
            since,
            nav[FUND_COLUMNS].pct_change(5).fillna(0).to_numpy(),
            nav[FUND_COLUMNS].pct_change().rolling(20).std().fillna(0).to_numpy(),
        ]
    )
    if raw.shape[1] != FEATURE_DIM:
        raise ValueError(f"Expected {FEATURE_DIM} features, got {raw.shape[1]}")
    if not np.isfinite(raw).all():
        raise ValueError("Raw features contain non-finite values")
    return raw, cross


def features(nav: pd.DataFrame, cut: int, pred: np.ndarray | None = None):
    """V2-compatible causal 19-feature construction and normalization."""
    raw, cross = raw_features(nav, pred)
    mu = raw[WARM : cut + 1].mean(0)
    sd = raw[WARM : cut + 1].std(0).clip(1e-8)
    normalized = np.clip((raw - mu) / sd, -8, 8).astype(np.float32)
    if not np.isfinite(normalized).all():
        raise ValueError("Normalized features contain non-finite values")
    return normalized, cross, mu, sd


class ActorCritic(nn.Module):
    """V3 actor-critic with a five-action categorical actor."""

    def __init__(self, observation_dim: int = OBSERVATION_DIM, action_count: int = 5):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(observation_dim, 100), nn.Tanh(), nn.Linear(100, action_count))
        self.critic = nn.Sequential(nn.Linear(observation_dim, 100), nn.Tanh(), nn.Linear(100, 1))

    def forward(self, x):
        return Categorical(logits=self.actor(x)), self.critic(x).squeeze(-1)


@dataclass
class V3Environment:
    nav: pd.DataFrame
    feature_values: np.ndarray
    cross: np.ndarray
    start: int
    end: int
    risk: float = 0.25
    fee: float = FEE
    gradual: bool = True

    def __post_init__(self):
        if self.feature_values.shape[0] != len(self.nav):
            raise ValueError("Feature and NAV row counts must match")
        self.prices = self.nav[FUND_COLUMNS].to_numpy(dtype=float)
        self.returns = self.prices[1:] / self.prices[:-1] - 1
        self.reset()

    def reset(self):
        self.t = self.start
        self.value = START
        self.weights = np.ones(3, dtype=np.float64) / 3
        self.peak = START
        self.rows = []
        self.actions = []
        self._append_row(0.0, HOLD, False)
        return self.obs()

    def obs(self):
        observation = np.r_[
            self.feature_values[self.t],
            self.weights,
            np.log(self.value / START),
            self.value / self.peak - 1,
        ].astype(np.float32)
        if observation.shape != (OBSERVATION_DIM,) or not np.isfinite(observation).all():
            raise ValueError("V3 observation must be a finite 24-value vector")
        return observation

    def _append_row(self, cost: float, action: int, traded: bool):
        self.rows.append(
            {
                "Date": self.nav.index[self.t],
                "NAV": float(self.value),
                "Growth": float(self.weights[0]),
                "Balanced": float(self.weights[1]),
                "Income": float(self.weights[2]),
                "Cost": float(cost),
                "decision_action": int(action),
                "traded": bool(traded),
                "drawdown": float(self.value / self.peak - 1),
            }
        )

    def _transition_end(self):
        end = min(self.t + HORIZON, self.end)
        hits = np.flatnonzero(self.cross[self.t + 1 : end + 1])
        return self.t + 1 + int(hits[0]) if len(hits) else end

    def step(self, action: int, policy_probabilities=None, critic_value=None):
        action = int(action)
        if action < 0 or action > HOLD:
            raise ValueError(f"Invalid V3 action: {action}")
        t = self.t
        end = self._transition_end()
        original_nav = self.value * np.dot(self.weights, self.prices[end] / self.prices[t])
        daily_log_returns = []
        total_cost = 0.0
        total_turnover = 0.0
        nonzero_trade_events = 0
        for d in range(t, end):
            previous = self.value
            gross = self.weights * (1 + self.returns[d])
            factor = gross.sum()
            self.value *= factor
            self.weights = gross / factor
            cost = 0.0
            traded = False
            executed_turnover = 0.0
            if action != HOLD:
                target = TARGETS[action]
                delta = target - self.weights
                turnover = np.abs(delta).sum() / 2
                shift_factor = min(1.0, SHIFT / max(turnover, 1e-12)) if self.gradual else 1.0
                new_weights = self.weights + delta * shift_factor
                executed_turnover = float(np.abs(new_weights - self.weights).sum() / 2)
                cost = float(self.value * self.fee * np.abs(new_weights - self.weights).sum())
                self.value -= cost
                self.weights = new_weights
                traded = executed_turnover > 1e-12
            total_cost += cost
            total_turnover += executed_turnover
            nonzero_trade_events += int(traded)
            self.peak = max(self.peak, self.value)
            daily_log_returns.append(float(np.log(self.value / previous)))
            self.t = d + 1
            self._append_row(cost, action, traded)
        daily = np.asarray(daily_log_returns, dtype=float)
        reward = 100 * (daily.sum() - self.risk * np.maximum(-daily, 0).sum())
        self.actions.append(
            {
                "start_index": int(t),
                "end_index": int(end),
                "start_date": self.nav.index[t],
                "end_date": self.nav.index[end],
                "action": action,
                "decision": "HOLD" if action == HOLD else "REBALANCE",
                "reward": float(reward),
                "original_NAV": float(original_nav),
                "changed_NAV": float(self.value),
                "cost": float(total_cost),
                "turnover": float(total_turnover),
                "nonzero_trade_events": int(nonzero_trade_events),
                "decision_interval_rows": int(end - t),
                "hold": bool(action == HOLD),
                "cross_at_start": bool(self.cross[t]),
                "policy_probabilities": None
                if policy_probabilities is None
                else [float(x) for x in policy_probabilities],
                "critic_value": None if critic_value is None else float(critic_value),
            }
        )
        done = end == self.end
        return self.obs(), float(reward), done

    def frame(self) -> pd.DataFrame:
        frame = pd.DataFrame(self.rows)
        if not frame.empty:
            frame["Date"] = pd.to_datetime(frame["Date"])
        if not np.allclose(frame[["Growth", "Balanced", "Income"]].sum(axis=1), 1):
            raise ValueError("V3 realized weights must sum to one")
        return frame


def train(env: V3Environment, config: dict, seed: int):
    """Train a V3 five-action PPO policy using V2 optimizer semantics."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = ActorCritic()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    history = []
    for _ in range(int(config["episodes"])):
        state = env.reset()
        done = False
        states, actions, old_log_probs, values, rewards, lengths = [], [], [], [], [], []
        while not done:
            with torch.no_grad():
                distribution, value = model(torch.tensor(state))
                action = distribution.sample()
                log_probability = distribution.log_prob(action)
            states.append(state)
            actions.append(int(action.item()))
            old_log_probs.append(float(log_probability.item()))
            values.append(float(value.item()))
            previous_t = env.t
            state, reward, done = env.step(int(action.item()))
            rewards.append(reward)
            lengths.append(env.t - previous_t)
        advantages = np.zeros(len(rewards), dtype=np.float32)
        gae = 0.0
        next_value = 0.0
        for i in reversed(range(len(rewards))):
            discount = 0.99**lengths[i]
            gae = rewards[i] + discount * next_value - values[i] + discount * (0.95**lengths[i]) * gae
            advantages[i] = gae
            next_value = values[i]
        returns = torch.tensor(advantages + np.asarray(values), dtype=torch.float32)
        normalized_advantages = torch.tensor(
            (advantages - advantages.mean()) / (advantages.std() + 1e-8), dtype=torch.float32
        )
        states_tensor = torch.tensor(np.stack(states), dtype=torch.float32)
        actions_tensor = torch.tensor(actions)
        old_tensor = torch.tensor(old_log_probs)
        for _ in range(4):
            for batch in torch.randperm(len(rewards)).split(64):
                distribution, value = model(states_tensor[batch])
                ratio = (distribution.log_prob(actions_tensor[batch]) - old_tensor[batch]).exp()
                policy_loss = -torch.minimum(
                    ratio * normalized_advantages[batch],
                    ratio.clamp(0.8, 1.2) * normalized_advantages[batch],
                ).mean()
                loss = (
                    policy_loss
                    + 0.5 * (value - returns[batch]).square().mean()
                    - 0.01 * distribution.entropy().mean()
                )
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()
        history.append(float(sum(rewards)))
    return model.eval(), history


def evaluate(model: ActorCritic, env: V3Environment):
    """Evaluate deterministically and persist policy/action diagnostics."""
    state = env.reset()
    done = False
    while not done:
        with torch.no_grad():
            distribution, critic = model(torch.tensor(state))
            probabilities = distribution.probs.cpu().numpy()
            action = int(probabilities.argmax())
        state, _, done = env.step(action, probabilities, float(critic.item()))
    actions = pd.DataFrame(env.actions)
    if not actions.empty:
        for i in range(5):
            actions[f"policy_probability_{i}"] = actions["policy_probabilities"].map(
                lambda values, index=i: np.nan if values is None else values[index]
            )
        actions = actions.drop(columns=["policy_probabilities"])
    return env.frame(), actions


def metrics(series: pd.Series) -> dict:
    returns = series.pct_change().dropna()
    volatility = returns.std()
    return {
        "Final NAV (LKR)": float(series.iloc[-1]),
        "Return %": float(100 * (series.iloc[-1] / series.iloc[0] - 1)),
        "Volatility %": float(100 * volatility * np.sqrt(252)),
        "Max drawdown %": float(100 * (series / series.cummax() - 1).min()),
        "Sharpe rf=0": float(returns.mean() / volatility * np.sqrt(252)) if volatility > 0 else np.nan,
    }


def event_summary(frame: pd.DataFrame, actions: pd.DataFrame) -> dict:
    """Return explicit HOLD/rebalance/trading diagnostics for one evaluation."""
    if actions.empty:
        return {
            "decision_count": 0,
            "hold_count": 0,
            "target_action_count": 0,
            "nonzero_trade_events": 0,
            "hold_duration_rows": 0,
            "total_turnover": 0.0,
            "total_cost": 0.0,
        }
    holds = actions["action"] == HOLD
    return {
        "decision_count": int(len(actions)),
        "hold_count": int(holds.sum()),
        "target_action_count": int((~holds).sum()),
        "nonzero_trade_events": int(actions["nonzero_trade_events"].sum()),
        "hold_duration_rows": int(actions.loc[holds, "decision_interval_rows"].sum()),
        "total_turnover": float(actions["turnover"].sum()),
        "total_cost": float(frame["Cost"].sum()),
    }


def monthly_equal(nav: pd.DataFrame):
    """V2-compatible monthly equal-weight benchmark."""
    weights = np.ones(3, dtype=float) / 3
    value = START
    values = [value]
    costs = 0.0
    for i in range(1, len(nav)):
        gross = weights * nav[FUND_COLUMNS].iloc[i].to_numpy() / nav[FUND_COLUMNS].iloc[i - 1].to_numpy()
        value *= gross.sum()
        weights = gross / gross.sum()
        if nav.index[i].month != nav.index[i - 1].month:
            cost = value * FEE * np.abs(weights - np.ones(3) / 3).sum()
            costs += cost
            value -= cost
            weights = np.ones(3) / 3
        values.append(value)
    return pd.Series(values, index=nav.index), costs


def source_manifest(paths):
    import hashlib

    manifest = {}
    for path in paths:
        path = Path(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest[str(path.relative_to(ROOT))] = {"bytes": path.stat().st_size, "sha256": digest}
    return manifest

