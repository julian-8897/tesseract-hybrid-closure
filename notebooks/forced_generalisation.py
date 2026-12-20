"""Explore the paired validation trajectories without loading a checkpoint."""

import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium", app_title="Frozen closures in forced turbulence")


@app.cell(hide_code=True)
def _():
    import csv
    import json
    import math
    from pathlib import Path
    from statistics import median

    import marimo as mo
    import matplotlib.pyplot as plt

    _root = Path(__file__).resolve().parents[1]
    plan = json.loads((_root / "configs/forced-generalisation.json").read_text())
    with (_root / "docs/results/forced-generalisation/scores.csv").open() as _stream:
        rows = {
            (_r["case"], int(_r["seed"]), _r["method"]): _r
            for _r in csv.DictReader(_stream)
            if _r["method"] != "dns256"
        }
    return math, median, mo, plan, plt, rows


@app.cell(hide_code=True)
def _(mo, plan):
    _cases = {"Training flow · 500 steps": "nominal"}
    for _name, _case in plan["cases"].items():
        if "amplitude" in _case:
            _cases[f"Forcing amplitude {_case['amplitude']:g}"] = _name
        if "diffusivity" in _case:
            _cases[f"Viscosity {_case['diffusivity'] / 0.001:g}×"] = _name
        if "mode" in _case:
            _cases[f"Forcing mode {_case['mode']}"] = _name
    _cases["Training flow · 5,000 steps"] = "long"
    condition = mo.ui.dropdown(_cases, value=next(iter(_cases)), label="Flow")
    mo.vstack(
        [
            mo.md("""
        # Frozen closures in forced turbulence

        Each row pairs the same starting field across four simulations.
        The training flow uses forcing amplitude 1, viscosity 0.001 and mode 4.
        Each change affects one parameter at a time.
        """),
            condition,
        ]
    )
    return (condition,)


@app.cell(hide_code=True)
def _(condition, mo):
    _window = "4501–5000" if condition.value == "long" else "251–500"
    _choices = {
        "Whole-field NMSE · 1–500": "prefix_total_nmse",
        "Vorticity MSE · 1–30": "mse_30",
        "Large-scale NMSE · 1–500": "prefix_large_nmse",
        "Small-scale NMSE · 251–500": "high_shell_nmse",
        "Enstrophy spectrum distance · 251–500": "late_enstrophy_log_distance",
        f"Whole-field NMSE · {_window}": "final_total_nmse",
        f"Large-scale NMSE · {_window}": "final_large_nmse",
    }
    if condition.value == "long":
        _choices.update(
            {
                "Small-scale NMSE · 4501–5000": "final_high_nmse",
                "Enstrophy spectrum distance · 4501–5000": "final_enstrophy_log_distance",
                "Forced-shell log error · 4501–5000": "final_forced_shell_log_error",
            }
        )
    metric = mo.ui.dropdown(
        _choices, value=next(iter(_choices)), label="Error and steps"
    )
    mo.vstack([metric])
    return (metric,)


@app.cell(hide_code=True)
def _(condition, math, median, metric, mo, plan, plt, rows):
    _fig, _ax = plt.subplots(figsize=(9.3, 4.9), layout="constrained")
    _methods = [
        ("no_closure", "Bare solver", "#536577", "o"),
        ("dynamic", "Dynamic Smagorinsky", "#9C4B00", "s"),
        ("cnn", "CNN", "#6D54A4", "^"),
        ("cno", "CNO", "#006B73", "D"),
    ]
    _seeds = plan["seeds"]
    _scores = {}
    for _i, (_method, _name, _colour, _shape) in enumerate(_methods):
        _values = [rows[condition.value, _s, _method] for _s in _seeds]
        _x = [
            float(_r[metric.value]) if _r["finite"] == "True" else float("nan")
            for _r in _values
        ]
        _scores[_method] = _x
        _mid = (
            f"{median(_x):.4g}"
            if all(_r["finite"] == "True" for _r in _values)
            else "incomplete"
        )
        _ax.scatter(
            _x,
            [_j + (_i - 1.5) * 0.14 for _j in range(len(_x))],
            s=46,
            color=_colour,
            marker=_shape,
            label=f"{_name}   {_mid}",
        )
    _ax.set_yticks(range(len(_seeds)), labels=_seeds)
    _ax.invert_yaxis()
    _ax.set_xlabel("Error   ·   lower is better")
    _ax.set_ylabel("Validation seed")
    _ax.grid(axis="x", color="#dfe6ed")
    _ax.set_axisbelow(True)
    _ax.spines[["top", "right", "left"]].set_visible(False)
    _ax.legend(
        title="Method and median",
        ncols=2,
        loc="lower left",
        bbox_to_anchor=(0, 1),
        frameon=False,
    )
    _summary = []
    for _method, _label, _, _ in _methods[:-1]:
        _pairs = list(zip(_scores["cno"], _scores[_method], strict=True))
        if all(math.isfinite(a) and math.isfinite(b) for a, b in _pairs):
            _wins = sum(a < b for a, b in _pairs)
            _ties = sum(a == b for a, b in _pairs)
            _summary.append(f"{_label} **{_wins}/{len(_pairs)}** ({_ties} ties)")
    mo.vstack(
        [
            _fig,
            mo.md("CNO paired wins against each baseline  \n" + " · ".join(_summary)),
            mo.md(
                "Large scales cover shells 0–12 and small scales cover shells 22–32. Spectral distance compares enstrophy in shells 1–32. These eight validation trajectories recur across settings. Each network has one training initialisation."
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
