"""Plot CSV output from sc_experiment.runner."""
import argparse
import csv
from pathlib import Path
import matplotlib.pyplot as plt

MODE_CMAPS = {"fp32": "Blues", "fp64": "Oranges", "fp64m": "Greens"}

def seed_color(mode, seed_index, n_seeds):
    shade = 0.75 if n_seeds == 1 else 0.45 + 0.5 * seed_index / (n_seeds - 1)
    return plt.get_cmap(MODE_CMAPS[mode])(shade)


def load_rows(results_dir):
    rows = []
    paths = sorted(Path(results_dir).glob("seed_*_results.csv"))
    if not paths:
        raise FileNotFoundError(f"No seed_*_results.csv files in {results_dir}")
    for path in paths:
        with path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                row["update"] = int(row["update"])
                row["seed"] = int(row["seed"])
                for key in row.keys() - {"mode", "seed", "update"}:
                    row[key] = float(row[key]) if row[key] not in ("", None) else None
                rows.append(row)
    return rows


def plot_metric(rows, metric, output_dir, ylabel, percent=False):
    if not any(row.get(metric) is not None for row in rows):
        print(f"Skipping {metric}: no values in CSV yet")
        return

    fig, ax = plt.subplots(figsize=(9, 5))
    seeds = sorted({r["seed"] for r in rows})
    modes = [m for m in ("fp32", "fp64", "fp64m") if any(r["mode"] == m for r in rows)]
    # Plot each seed individually; no averaging hides seed-dependent grokking.
    for mode in modes:
        for i, seed in enumerate(seeds):
            series = sorted((r for r in rows if r["mode"] == mode and r["seed"] == seed and r.get(metric) is not None), key=lambda r: r["update"])
            if series:
                ax.plot([r["update"] for r in series],
                        [r[metric] * (100 if percent else 1) for r in series],
                        color=seed_color(mode, i, len(seeds)), linewidth=1.2,
                        label=f"{mode}, seed {seed}")
    ax.set_xlabel("Training updates")
    ax.set_ylabel(ylabel)
    ax.set_title(metric.replace("_", " ").title())
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = Path(output_dir) / f"{metric}.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(f"Saved {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", default="sc_experiment/results")
    p.add_argument("--output-dir", default="sc_experiment/results/plots")
    args = p.parse_args()
    rows = load_rows(args.results_dir)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    metrics = [
        ("train_accuracy", "Training accuracy (%)", True),
        ("test_accuracy", "Test accuracy (%)", True),
        ("mask_rate", "FP32-zero mask rate (%)", True),
        ("effective_mask_rate", "Removed nonzero FP64 gradient rate (%)", True),
        ("sc32_rate", "SC fraction at FP32 (%)", True),
        ("sc64_rate", "SC fraction at FP64 (%)", True),
        ("d32", "Gradient RMS distance", False),
        ("dm", "Gradient RMS distance", False),
        ("d_remaining", "Gradient RMS distance", False),
    ]
    for metric, label, percent in metrics:
        plot_metric(rows, metric, args.output_dir, label, percent)


if __name__ == "__main__":
    main()