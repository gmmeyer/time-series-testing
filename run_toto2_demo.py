import argparse
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))
os.environ.setdefault("HF_HOME", str(ROOT / ".hf-cache"))
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from toto2 import Toto2Model


DATA_URL = (
    "https://raw.githubusercontent.com/jbrownlee/Datasets/master/"
    "daily-min-temperatures.csv"
)
QUANTILE_LEVELS = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])


def load_temperature_series(cache_path: Path) -> pd.DataFrame:
    if cache_path.exists():
        return pd.read_csv(cache_path, parse_dates=["Date"])

    df = pd.read_csv(DATA_URL, parse_dates=["Date"])
    df.to_csv(cache_path, index=False)
    return df


def mase(actual: np.ndarray, predicted: np.ndarray, history: np.ndarray) -> float:
    naive_scale = np.mean(np.abs(np.diff(history)))
    if naive_scale == 0:
        return float("nan")
    return float(np.mean(np.abs(actual - predicted)) / naive_scale)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a Datadog Toto 2.0 zero-shot forecast on public time-series data."
    )
    parser.add_argument(
        "--model",
        default="Datadog/Toto-2.0-4m",
        help="Hugging Face checkpoint. Try Datadog/Toto-2.0-22m if your machine has room.",
    )
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--horizon", type=int, default=96)
    parser.add_argument("--data-cache", default="daily-min-temperatures.csv")
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    output_dir = ROOT / args.output_dir
    output_dir.mkdir(exist_ok=True)

    df = load_temperature_series(ROOT / args.data_cache)
    values = df["Temp"].astype("float32").to_numpy()
    dates = df["Date"].to_numpy()

    needed = args.context + args.horizon
    if len(values) < needed:
        raise ValueError(f"Need at least {needed} observations, found {len(values)}")

    history = values[-needed : -args.horizon]
    actual = values[-args.horizon :]
    actual_dates = dates[-args.horizon :]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {args.model} on {device}...")
    model = Toto2Model.from_pretrained(args.model).to(device).eval()

    target = torch.tensor(history, device=device).reshape(1, 1, -1)
    target_mask = torch.ones_like(target, dtype=torch.bool)
    series_ids = torch.zeros(1, 1, dtype=torch.long, device=device)

    start = time.perf_counter()
    with torch.inference_mode():
        quantiles = model.forecast(
            {
                "target": target,
                "target_mask": target_mask,
                "series_ids": series_ids,
            },
            horizon=args.horizon,
            decode_block_size=None,
            has_missing_values=False,
    )
    elapsed = time.perf_counter() - start

    model_slug = args.model.replace("/", "_").replace("-", "_").lower()
    q = quantiles.detach().cpu().numpy()[:, 0, 0, :]
    median_idx = int(np.where(QUANTILE_LEVELS == 0.5)[0][0])
    forecast = q[median_idx]

    results = pd.DataFrame(
        {
            "date": actual_dates,
            "actual": actual,
            "p10": q[0],
            "p50": forecast,
            "p90": q[-1],
        }
    )
    results_path = output_dir / f"{model_slug}_temperature_forecast.csv"
    plot_path = output_dir / f"{model_slug}_temperature_forecast.png"
    results.to_csv(results_path, index=False)

    plt.figure(figsize=(11, 6))
    plt.plot(dates[-needed : -args.horizon], history, label="context", color="#52616b")
    plt.plot(actual_dates, actual, label="actual", color="#0f7b6c")
    plt.plot(actual_dates, forecast, label="Toto 2.0 median", color="#c2410c")
    plt.fill_between(actual_dates, q[0], q[-1], color="#f97316", alpha=0.2, label="p10-p90")
    plt.title(f"{args.model} forecast on daily minimum temperatures")
    plt.xlabel("date")
    plt.ylabel("temperature")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_path, dpi=160)

    mae = float(np.mean(np.abs(actual - forecast)))
    rmse = float(np.sqrt(np.mean((actual - forecast) ** 2)))
    print(f"Pulled data from: {DATA_URL}")
    print(f"Rows: {len(df):,}; context: {args.context}; horizon: {args.horizon}")
    print(f"Inference seconds: {elapsed:.2f}")
    print(f"MAE: {mae:.3f}")
    print(f"RMSE: {rmse:.3f}")
    print(f"MASE: {mase(actual, forecast, history):.3f}")
    print(f"Wrote: {results_path}")
    print(f"Wrote: {plot_path}")


if __name__ == "__main__":
    main()
