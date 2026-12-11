"""Train and evaluate the isolated FundOpt V3 five-action experiment."""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import shutil
import time

import numpy as np
import pandas as pd
import torch

from . import V3_VERSION
from .core import (
    CONFIGS,
    FEE,
    FUND_COLUMNS,
    FUNDS,
    HOLD,
    ROOT,
    SEEDS,
    START,
    VALIDATION_SEEDS,
    V2_RESULTS,
    V3_RESULTS,
    WORKBOOK,
    WARM,
    V3Environment,
    evaluate,
    event_summary,
    features,
    load_forecast_audit,
    load_nav,
    metrics,
    monthly_equal,
    source_manifest,
    train,
)


def cut_at(nav: pd.DataFrame, year: int) -> int:
    return int(nav.index.searchsorted(f"{year}-12-31", side="right") - 1)


def ensure_output(path: Path):
    path = path.resolve()
    forbidden = {V2_RESULTS.resolve(), (ROOT / "outputs").resolve(), (ROOT / "my_results").resolve()}
    if path in forbidden:
        raise ValueError(f"Refusing to write V3 artifacts into protected V2 directory: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_checkpoint(path: Path, model, mean, std, config, variant, seed):
    torch.save(
        {
            "model_state": model.state_dict(),
            "input_dim": 24,
            "action_count": 5,
            "mean": mean.tolist(),
            "std": std.tolist(),
            "config": config,
            "seed": int(seed),
            "variant": variant,
            "version": V3_VERSION,
            "action_names": ["Growth focus", "Balanced focus", "Growth + Balanced", "Income focus", "HOLD"],
        },
        path,
    )


def validation_experiment(nav, predictions, configs, validation_seeds, smoke=False):
    rows = []
    for year in [2020, 2021]:
        cut = cut_at(nav, year)
        end = cut_at(nav, year + 1)
        part = nav.iloc[: end + 1]
        pred_part = None if predictions is None else predictions[: end + 1]
        for variant, use_lstm in [("V3 PPO + LSTM", True), ("V3 PPO without LSTM", False)]:
            feature_values, cross, _, _ = features(part, cut, pred_part if use_lstm else None)
            for config in configs:
                for seed in validation_seeds:
                    started = time.perf_counter()
                    model, history = train(
                        V3Environment(part, feature_values, cross, 240, cut, config["risk"]), config, seed
                    )
                    validation_frame, validation_actions = evaluate(
                        model,
                        V3Environment(part, feature_values, cross, cut + 1, end, config["risk"]),
                    )
                    result = metrics(validation_frame["NAV"])
                    result.update(event_summary(validation_frame, validation_actions))
                    result.update(
                        {
                            "fold": year + 1,
                            "config": config["name"],
                            "variant": variant,
                            "seed": int(seed),
                            "episodes": int(config["episodes"]),
                            "training_seconds": time.perf_counter() - started,
                            "training_final_reward": float(history[-1]),
                        }
                    )
                    rows.append(result)
                    print(
                        "V3 VAL",
                        variant,
                        year + 1,
                        config["name"],
                        seed,
                        f"Sharpe={result['Sharpe rf=0']:.4f}",
                        f"HOLD={result['hold_count']}",
                        flush=True,
                    )
    return pd.DataFrame(rows)


def benchmark_curves(nav, start):
    raw = nav.iloc[start:]
    curves = raw / raw.iloc[0] * START
    curves["Equal-weight buy & hold"] = curves.mean(axis=1)
    curves["Monthly equal-weight"], monthly_cost = monthly_equal(raw)
    return curves, monthly_cost


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train isolated FundOpt V3 learned-HOLD PPO models")
    parser.add_argument("--out", type=Path, default=V3_RESULTS)
    parser.add_argument("--smoke", action="store_true", help="Run a small one-seed/two-episode experiment")
    parser.add_argument("--episodes", type=int, help="Override training episodes for all configurations")
    args = parser.parse_args(argv)
    if args.episodes is not None and args.episodes < 1:
        parser.error("--episodes must be positive")
    torch.set_num_threads(1)
    out = ensure_output(args.out)
    nav = load_nav()
    audit_path = V2_RESULTS / "forecast_audit.csv"
    predictions = load_forecast_audit(audit_path, nav)
    configs = [dict(CONFIGS[0], episodes=2)] if args.smoke else [dict(x) for x in CONFIGS]
    if args.episodes is not None:
        configs = [dict(x, episodes=args.episodes) for x in configs]
    validation_seeds = [42] if args.smoke else VALIDATION_SEEDS
    test_seeds = [42] if args.smoke else SEEDS
    variants = [("V3 PPO + LSTM", "lstm", True), ("V3 PPO without LSTM", "no_lstm", False)]

    print(f"V3 source rows={len(nav)} output={out}", flush=True)
    validation = validation_experiment(nav, predictions, configs, validation_seeds, args.smoke)
    validation.to_csv(out / "v3_validation_runs.csv", index=False)
    selected_name = validation.groupby(["variant", "config"])["Sharpe rf=0"].mean().groupby(level=1).mean().idxmax()
    selected_config = next(config for config in configs if config["name"] == selected_name)
    # The primary comparison uses one configuration for both variants, just as V2.
    print(f"V3 SELECTED config={selected_config}", flush=True)

    cut = cut_at(nav, 2022)
    test_start = cut + 1
    test_end = len(nav) - 1
    all_curves, monthly_cost = benchmark_curves(nav, test_start)
    metric_rows = []
    for column in [*FUND_COLUMNS, "Equal-weight buy & hold", "Monthly equal-weight"]:
        row = metrics(all_curves[column])
        row.update(
            {
                "method": column,
                "model_version": "benchmark",
                "seed": "-",
                "cost": monthly_cost if column == "Monthly equal-weight" else 0.0,
                "decision_count": 0,
                "hold_count": 0,
                "target_action_count": 0,
                "nonzero_trade_events": 0,
                "hold_duration_rows": 0,
                "total_turnover": 0.0,
            }
        )
        metric_rows.append(row)
    history_rows = []
    fee_rows = []
    inference_manifest = []
    for variant, tag, use_lstm in variants:
        feature_values, cross, mean, std = features(nav, cut, predictions if use_lstm else None)
        for seed in test_seeds:
            started = time.perf_counter()
            model, history = train(
                V3Environment(nav, feature_values, cross, 240, cut, selected_config["risk"]),
                selected_config,
                seed,
            )
            test_frame, actions = evaluate(
                model,
                V3Environment(nav, feature_values, cross, test_start, test_end, selected_config["risk"]),
            )
            model_tag = f"v3_{tag}_{seed}"
            checkpoint = out / f"ppo_{model_tag}.pt"
            save_checkpoint(checkpoint, model, mean, std, selected_config, variant, seed)
            test_frame.to_csv(out / f"allocations_{model_tag}.csv", index=False)
            actions.to_csv(out / f"actions_{model_tag}.csv", index=False)
            metric = metrics(test_frame["NAV"])
            summary = event_summary(test_frame, actions)
            metric.update(summary)
            metric.update(
                {
                    "method": variant,
                    "model_version": "V3",
                    "seed": int(seed),
                    "cost": summary["total_cost"],
                    "training_seconds": time.perf_counter() - started,
                    "episodes": int(selected_config["episodes"]),
                }
            )
            metric_rows.append(metric)
            all_curves[f"{variant} {seed}"] = test_frame.set_index("Date")["NAV"]
            history_rows.extend(
                {
                    "method": variant,
                    "seed": int(seed),
                    "episode": i + 1,
                    "reward": float(reward),
                }
                for i, reward in enumerate(history)
            )
            for fee in [0.0, FEE, 0.0025]:
                fee_frame, fee_actions = evaluate(
                    model,
                    V3Environment(nav, feature_values, cross, test_start, test_end, selected_config["risk"], fee=fee),
                )
                fee_metric = metrics(fee_frame["NAV"])
                fee_summary = event_summary(fee_frame, fee_actions)
                fee_rows.append(
                    {
                        "method": variant,
                        "seed": int(seed),
                        "fee_per_side": fee,
                        **fee_metric,
                        **fee_summary,
                    }
                )
            inference_manifest.append(
                {
                    "variant": variant,
                    "seed": int(seed),
                    "checkpoint": checkpoint.name,
                    "actions": f"actions_{model_tag}.csv",
                    "allocations": f"allocations_{model_tag}.csv",
                }
            )
            print(
                "V3 TEST",
                variant,
                seed,
                f"return={metric['Return %']:.3f}%",
                f"sharpe={metric['Sharpe rf=0']:.3f}",
                f"HOLD={metric['hold_count']}",
                f"trades={metric['nonzero_trade_events']}",
                flush=True,
            )

    metrics_frame = pd.DataFrame(metric_rows)
    metrics_frame.to_csv(out / "v3_test_metrics.csv", index=False)
    pd.DataFrame(history_rows).to_csv(out / "v3_training.csv", index=False)
    pd.DataFrame(fee_rows).to_csv(out / "v3_fee_sensitivity.csv", index=False)
    all_curves.to_csv(out / "v3_test_nav.csv")
    seeded = metrics_frame[metrics_frame["model_version"] == "V3"]
    seeded.groupby("method")[
        ["Return %", "Final NAV (LKR)", "Volatility %", "Max drawdown %", "Sharpe rf=0", "cost", "hold_count", "nonzero_trade_events"]
    ].agg(["mean", "std"]).to_csv(out / "v3_seed_summary.csv")

    v2_metrics = pd.read_csv(V2_RESULTS / "test_metrics.csv")
    v2_metrics["model_version"] = "V2"
    v2_metrics["variant"] = v2_metrics["method"]
    comparison = pd.concat(
        [
            v2_metrics[["model_version", "variant", "method", "seed", "Final NAV (LKR)", "Return %", "Volatility %", "Max drawdown %", "Sharpe rf=0", "cost"]],
            metrics_frame.assign(variant=metrics_frame["method"])[
                ["model_version", "variant", "method", "seed", "Final NAV (LKR)", "Return %", "Volatility %", "Max drawdown %", "Sharpe rf=0", "cost"]
            ],
        ],
        ignore_index=True,
    )
    comparison.to_csv(out / "v3_baseline_comparison.csv", index=False)

    shutil.copy2(audit_path, out / "forecast_audit.csv")
    lstm_path = V2_RESULTS / "lstm_model.pt"
    shutil.copy2(lstm_path, out / "lstm_model.pt")
    source_paths = [WORKBOOK, ROOT / "ppo_v2.py", ROOT / "ppo_agent.py", audit_path, lstm_path]
    run_config = {
        "version": V3_VERSION,
        "model_family": "five-action PPO with learned HOLD",
        "config": selected_config,
        "validation_configs": configs,
        "validation_seeds": validation_seeds,
        "test_seeds": test_seeds,
        "train_start": str(nav.index[WARM]),
        "train_end": str(nav.index[cut]),
        "test_start": str(nav.index[test_start]),
        "test_end": str(nav.index[test_end]),
        "observation_dim": 24,
        "action_count": 5,
        "action_names": ["Growth focus", "Balanced focus", "Growth + Balanced", "Income focus", "HOLD"],
        "hold_semantics": "No simulated rebalance trades, no rebalance fees, natural NAV-driven weight drift.",
        "rebalance_semantics": "V2 target tracking, 30 percentage-point shift cap, 0.125% fee on executed buy-plus-sell turnover.",
        "lstm_source": "V2 my_results/lstm_model.pt; reused frozen, not retrained",
        "source_manifest": source_manifest(source_paths),
        "model_manifest": inference_manifest,
        "smoke": bool(args.smoke),
    }
    # Keep chart generation separate from model logic; these are descriptive artifacts.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for data, title, name in [
        (all_curves, "V3 held-out NAV and baselines", "v3_test_nav"),
        (pd.read_csv(out / "allocations_v3_lstm_42.csv").set_index("Date")[["Growth", "Balanced", "Income"]], "V3 PPO + LSTM seed 42 weights", "v3_allocations"),
        (pd.DataFrame(history_rows).pivot(index="episode", columns=["method", "seed"], values="reward"), "V3 training reward", "v3_training"),
    ]:
        ax = data.plot(figsize=(11, 5), title=title)
        ax.grid(alpha=0.2)
        plt.tight_layout()
        plt.savefig(out / f"{name}.png", dpi=140)
        plt.close()
    run_config["artifact_manifest"] = source_manifest(
        [path for path in out.iterdir() if path.is_file() and path.name != "v3_run_config.json"]
    )
    (out / "v3_run_config.json").write_text(json.dumps(run_config, indent=2, default=str))
    print(metrics_frame.round(3).to_string(index=False), flush=True)
    print(f"V3 completed: {out}", flush=True)


if __name__ == "__main__":
    main()

