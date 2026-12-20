"""Render the paired 500-step validation map from the compact score table."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "configs/forced-generalisation.json"
SCORES = ROOT / "docs/results/forced-generalisation/scores.csv"
METHODS = {
    "no_closure": ("Bare", "#536577"),
    "dynamic": ("Dyn.", "#9C4B00"),
    "cnn": ("CNN", "#6D54A4"),
    "cno": ("CNO", "#006B73"),
}
COLUMNS = (
    ("mse_30", "Vorticity MSE", "Steps 1–30"),
    ("prefix_total_nmse", "Whole-field NMSE", "Steps 1–500"),
    ("final_large_nmse", "Large-scale NMSE", "Shells 0–12"),
    ("high_shell_nmse", "Small-scale NMSE", "Shells 22–32"),
    ("late_enstrophy_log_distance", "Spectrum distance", "Shells 1–32"),
)
INK = "#132E45"
MUTED = "#4E6173"


def read_scores(path):
    plan = json.loads(PLAN.read_text())
    cases = {k: v for k, v in plan["cases"].items() if v.get("steps", 500) == 500}
    scores = {}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            if row["case"] == "long" or row["method"] == "dns256":
                continue
            key = (row["case"], row["method"], int(row["seed"]))
            if key in scores:
                raise ValueError(f"duplicate score for {key}")
            scores[key] = row
    expected = {(case, m, s) for case in cases for m in METHODS for s in plan["seeds"]}
    if scores.keys() != expected:
        raise ValueError("incomplete or unexpected validation scores")
    return cases, plan["seeds"], scores


def row_labels(cases):
    yield "nominal", "Training flow", "Base"
    for field, title in (
        ("amplitude", "Forcing"),
        ("diffusivity", "Viscosity"),
        ("mode", "Mode"),
    ):
        settings = sorted((c[field], k) for k, c in cases.items() if field in c)
        for i, (value, key) in enumerate(settings):
            label = f"{value / 0.001:g}×" if field == "diffusivity" else f"{value:g}"
            yield key, title if i == 0 else "", label


def render(path):
    cases, seeds, scores = read_scores(path)
    fig, ax = plt.subplots(figsize=(18, 8.6))
    fig.subplots_adjust(left=0.018, right=0.982, top=0.98, bottom=0.025)
    width = 4.24
    ax.set(xlim=(-3.1, width * len(COLUMNS) - 0.21), ylim=(15.45, -4.3))
    ax.axis("off")

    def label(x, y, text, *, size=10, bold=False, colour=INK, align="center"):
        ax.text(
            x,
            y,
            text,
            ha=align,
            va="center",
            color=colour,
            fontsize=size,
            weight="bold" if bold else "normal",
        )

    label(
        -3.05,
        -3.77,
        "Frozen closures in forced turbulence",
        size=21,
        bold=True,
        align="left",
    )
    label(
        -3.05,
        -2.92,
        "Medians over eight paired validation seeds. Colour marks the lowest error in each comparison before rounding.",
        size=12,
        align="left",
        colour=MUTED,
    )
    label(-3.05, -0.31, "Condition", size=10, bold=True, align="left")
    for i, (_, title, window) in enumerate(COLUMNS):
        x = i * width
        label(x + 2, -1.78, title, size=12, bold=True)
        label(x + 2, -1.11, window, size=10, colour=MUTED)
        for j, (text, colour) in enumerate(METHODS.values()):
            label(x + 0.5 + j, -0.31, text, colour=colour, bold=True)
    y = 0
    for case, title, value in row_labels(cases):
        if title:
            y += 0.22
            ax.axhline(y - 0.06, color="#BDCAD5", lw=0.8)
            label(-3.05, y + 0.49, title, align="left", bold=True)
        label(-0.26, y + 0.49, value, align="right")
        for i, (metric, _, _) in enumerate(COLUMNS):
            values = []
            for method in METHODS:
                rows = [scores[case, method, s] for s in seeds]
                values.append(
                    median(float(r[metric]) for r in rows)
                    if all(r["finite"] == "True" for r in rows)
                    else None
                )
            best = min((v for v in values if v is not None), default=None)
            for j, v in enumerate(values):
                x = i * width + j
                winner = v is not None and v == best
                fill = list(METHODS.values())[j][1] if winner else "#F1F5F8"
                ax.add_patch(Rectangle((x, y + 0.025), 0.983, 0.95, facecolor=fill))
                label(
                    x + 0.49,
                    y + 0.49,
                    f"{v:.3g}" if v is not None else "n/a",
                    size=9.7,
                    bold=winner,
                    colour="white" if winner else INK,
                )
        y += 1
    label(
        -3.05,
        14.47,
        "Base uses amplitude 1, viscosity 0.001 and mode 4. Each row varies one factor. Shell errors and spectrum distance cover steps 251–500.",
        align="left",
        colour=MUTED,
        size=10.5,
    )
    label(
        -3.05,
        15.08,
        "Bare is the solver alone. Dyn. is dynamic Smagorinsky. Spectrum distance is the mean absolute log ratio of time-averaged enstrophy.",
        align="left",
        colour=MUTED,
        size=10.5,
    )
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=SCORES)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    figure = render(args.scores)
    with args.output.open("xb") as file:
        figure.savefig(file, format="png", dpi=150)
