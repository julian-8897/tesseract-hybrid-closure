"""Render diagnostic figures for the forced-flow large-scale ablation and long-horizon audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK = "#132E45"
MUTED = "#4E6173"
GRID = "#DFE6ED"
COLOURS = {
    "dns": "#111111",
    "no_closure": "#536577",
    "dynamic": "#9C4B00",
    "cnn": "#6D54A4",
    "cnn_hp12": "#9E87D4",
    "cno": "#006B73",
    "cno_hp12": "#00A39A",
}
CASE_STYLES = {
    "nominal": ("Training flow (k=4, A=1)", "#006B73", "o", "-"),
    "a050": ("Half forcing (k=4, A=0.5)", "#B85C00", "s", "--"),
    "k8": ("Mode 8 forcing (k=8, A=1)", "#6D54A4", "^", "-."),
}


def _style_axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#8FA1B3")
    ax.tick_params(colors=INK, labelsize=9.5)
    ax.grid(color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)


def render_highpass_ablation(run_dir: Path, output: Path) -> None:
    """Three-panel figure: cutoff curves for large-scale NMSE, spectrum distance, and tendency spectra."""
    cases = {
        name: json.loads((run_dir / name / "diagnostics.json").read_text())
        for name in ("nominal", "a050", "k8")
    }
    cutoffs = ["cno", "cno_hp0", "cno_hp4", "cno_hp8", "cno_hp12", "cno_hp16"]
    x_labels = ["Raw", "k>0", "k>4", "k>8", "k>12", "k>16"]
    xs = np.arange(len(cutoffs))

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.1), layout="constrained")

    # Panel A: Large-scale NMSE vs cutoff
    ax = axes[0]
    _style_axis(ax)
    for name, (label, colour, marker, ls) in CASE_STYLES.items():
        m = cases[name]["metrics"]
        ys = [m[f"{arm}_median_final_large_nmse"] for arm in cutoffs]
        ax.plot(xs, ys, color=colour, marker=marker, ls=ls, lw=2.1, ms=6.5, label=label)
        # Mark bare solver baseline at the right edge for each case.
        bare = m["no_closure_median_final_large_nmse"]
        ax.axhline(bare, color=colour, ls=":", lw=1.0, alpha=0.55)
    ax.set_xticks(xs, x_labels)
    ax.set_yscale("log")
    ax.set_ylabel(
        "Large-scale NMSE (shells 0–12, steps 251–500)", color=INK, fontsize=10
    )
    ax.set_xlabel("Frozen CNO tendency filter", color=INK, fontsize=10)
    ax.set_title(
        "A. Large-scale error vs high-pass cutoff",
        color=INK,
        fontsize=11.5,
        weight="bold",
        loc="left",
    )
    ax.text(
        0.02,
        0.05,
        "Dotted lines: bare solver baseline per case",
        transform=ax.transAxes,
        color=MUTED,
        fontsize=8.5,
    )
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")

    # Panel B: Enstrophy spectrum distance vs cutoff
    ax = axes[1]
    _style_axis(ax)
    for name, (label, colour, marker, ls) in CASE_STYLES.items():
        m = cases[name]["metrics"]
        ys = [m[f"{arm}_median_late_enstrophy_log_distance"] for arm in cutoffs]
        ax.plot(xs, ys, color=colour, marker=marker, ls=ls, lw=2.1, ms=6.5, label=label)
        dyn = m["dynamic_median_late_enstrophy_log_distance"]
        ax.axhline(dyn, color=colour, ls=":", lw=1.0, alpha=0.55)
    ax.set_xticks(xs, x_labels)
    ax.set_ylim(0.08, 0.58)
    ax.set_ylabel("Enstrophy spectrum distance (shells 1–32)", color=INK, fontsize=10)
    ax.set_xlabel("Frozen CNO tendency filter", color=INK, fontsize=10)
    ax.set_title(
        "B. Spectral distance vs high-pass cutoff",
        color=INK,
        fontsize=11.5,
        weight="bold",
        loc="left",
    )
    ax.text(
        0.02,
        0.05,
        "Dotted lines: dynamic Smagorinsky baseline per case",
        transform=ax.transAxes,
        color=MUTED,
        fontsize=8.5,
    )

    # Panel C: Shared-state one-step tendency power spectrum on nominal & k8
    ax = axes[2]
    _style_axis(ax)
    ks = np.arange(33)
    for case_name, ls, alpha in (("nominal", "-", 0.95), ("k8", "--", 0.72)):
        rows = cases[case_name]["per_seed"]
        dns_p = [
            median(
                r["tendency_audit"]["early_251_491"]["methods"]["cno"][
                    "dns_power_by_shell"
                ][k]
                for r in rows
            )
            for k in ks
        ]
        cno_p = [
            median(
                r["tendency_audit"]["early_251_491"]["methods"]["cno"][
                    "model_power_by_shell"
                ][k]
                for r in rows
            )
            for k in ks
        ]
        cnn_p = [
            median(
                r["tendency_audit"]["early_251_491"]["methods"]["cnn"][
                    "model_power_by_shell"
                ][k]
                for r in rows
            )
            for k in ks
        ]
        suffix = " (k=4)" if case_name == "nominal" else " (k=8)"
        ax.plot(
            ks,
            dns_p,
            color=COLOURS["dns"],
            ls=ls,
            lw=1.9,
            alpha=alpha,
            label=f"Exact DNS subgrid{suffix}",
        )
        ax.plot(
            ks,
            cno_p,
            color=COLOURS["cno"],
            ls=ls,
            lw=2.0,
            alpha=alpha,
            label=f"CNO tendency{suffix}",
        )
        ax.plot(
            ks,
            cnn_p,
            color=COLOURS["cnn"],
            ls=ls,
            lw=1.6,
            alpha=alpha,
            label=f"CNN tendency{suffix}",
        )
    ax.axvspan(0, 12, color="#E9F0F5", alpha=0.6, zorder=0)
    ax.axvline(12, color="#7A8E9E", ls=":", lw=1.1)
    ax.set_yscale("log")
    ax.set_ylim(1e-8, 3e1)
    ax.set_xlim(0, 32)
    ax.set_xlabel("Wavenumber shell k", color=INK, fontsize=10)
    ax.set_ylabel("One-step tendency power  0.5 |q̂(k)|²", color=INK, fontsize=10)
    ax.set_title(
        "C. Shared-state tendency power (steps 251–491)",
        color=INK,
        fontsize=11.5,
        weight="bold",
        loc="left",
    )
    ax.text(
        0.7,
        4.5,
        "Zeroed by hp12 (k ≤ 12)",
        color=MUTED,
        fontsize=8.5,
    )
    ax.legend(frameon=False, fontsize=7.6, loc="lower right", ncol=1)

    fig.suptitle(
        "Direct low-wavenumber tendency errors explain why the frozen CNO degrades large scales",
        color=INK,
        fontsize=13.5,
        weight="bold",
        x=0.01,
        ha="left",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def render_long_fidelity(run_dir: Path, output: Path) -> None:
    """Three-panel 5,000-step physical fidelity audit: enstrophy budget, final spectrum, mean vorticity."""
    data = json.loads((run_dir / "long" / "diagnostics.json").read_text())
    rows = data["per_seed"]
    steps = np.asarray(rows[0]["dns_timeseries"]["steps"])

    arm_meta = [
        ("no_closure", "Bare solver", COLOURS["no_closure"], "--", 1.5),
        ("dynamic", "Dynamic Smagorinsky", COLOURS["dynamic"], "-.", 1.6),
        ("cnn", "CNN", COLOURS["cnn"], ":", 1.8),
        ("cnn_hp12", "CNN hp12", COLOURS["cnn_hp12"], "--", 1.5),
        ("cno", "CNO (unfiltered)", COLOURS["cno"], "-", 2.1),
        ("cno_hp12", "CNO hp12 (k > 12)", COLOURS["cno_hp12"], "-", 2.3),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.1), layout="constrained")

    # Panel A: Total enstrophy ratio Z(t) / Z_DNS(t)
    ax = axes[0]
    _style_axis(ax)
    dns_z = np.asarray([r["dns_timeseries"]["enstrophy"] for r in rows])
    ax.axhline(1.0, color=COLOURS["dns"], lw=1.4, ls="-", label="Filtered DNS (= 1)")
    for arm, label, colour, ls, lw in arm_meta:
        z = np.asarray([r["fidelity"][arm]["timeseries"]["enstrophy"] for r in rows])
        ratio = z / dns_z
        med = np.median(ratio, axis=0)
        q25, q75 = np.percentile(ratio, [25, 75], axis=0)
        ax.plot(steps, med, color=colour, ls=ls, lw=lw, label=label)
        if arm in ("cno", "cno_hp12"):
            ax.fill_between(steps, q25, q75, color=colour, alpha=0.14)
    ax.set_xlim(steps[0], steps[-1])
    ax.set_ylim(0.55, 2.35)
    ax.set_xlabel("Coarse step (Δt = 0.002)", color=INK, fontsize=10)
    ax.set_ylabel("Total enstrophy ratio  Z(t) / Z_DNS(t)", color=INK, fontsize=10)
    ax.set_title(
        "A. Global enstrophy drift over 5,000 steps",
        color=INK,
        fontsize=11.5,
        weight="bold",
        loc="left",
    )
    ax.legend(frameon=False, fontsize=8.0, loc="upper left", ncol=2)

    # Panel B: Final-window enstrophy spectrum (steps 4501-5000)
    ax = axes[1]
    _style_axis(ax)
    ks = np.arange(1, 33)
    dns_spec = np.median(
        np.asarray([r["dns_final"]["enstrophy_spectrum"][1:33] for r in rows]), axis=0
    )
    ax.plot(ks, dns_spec, color=COLOURS["dns"], lw=2.2, label="Filtered DNS")
    for arm, label, colour, ls, lw in arm_meta:
        sp = np.median(
            np.asarray(
                [r["fidelity"][arm]["final_enstrophy_spectrum"][1:33] for r in rows]
            ),
            axis=0,
        )
        ax.plot(ks, sp, color=colour, ls=ls, lw=lw, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1, 32)
    ax.set_ylim(1e-3, 6.0)
    ax.axvline(21.3, color="#7A8E9E", ls=":", lw=1.0)
    ax.text(
        1.15,
        1.6e-3,
        "Bare & Dyn. drop to 10⁻¹⁰–10⁻¹²\nfor k ≥ 30 (outside 2/3 dealiasing box)",
        color=MUTED,
        fontsize=8.0,
    )
    ax.set_xlabel("Wavenumber shell k", color=INK, fontsize=10)
    ax.set_ylabel("Time-averaged enstrophy  Z(k)", color=INK, fontsize=10)
    ax.set_title(
        "B. Final-window enstrophy spectrum (4501–5000)",
        color=INK,
        fontsize=11.5,
        weight="bold",
        loc="left",
    )

    # Panel C: Mean vorticity conservation |mean(omega(t))|
    ax = axes[2]
    _style_axis(ax)
    for arm, label, colour, ls, lw in arm_meta:
        mv = np.abs(
            np.asarray(
                [r["fidelity"][arm]["timeseries"]["mean_vorticity"] for r in rows]
            )
        )
        med = np.maximum(np.median(mv, axis=0), 1e-8)
        ax.plot(steps, med, color=colour, ls=ls, lw=lw, label=label)
    ax.set_yscale("log")
    ax.set_ylim(5e-8, 1e1)
    ax.set_xlim(steps[0], steps[-1])
    ax.set_xlabel("Coarse step (Δt = 0.002)", color=INK, fontsize=10)
    ax.set_ylabel("|mean(ω(t))|   (exact invariant = 0)", color=INK, fontsize=10)
    ax.set_title(
        "C. Mean-vorticity conservation over 5,000 steps",
        color=INK,
        fontsize=11.5,
        weight="bold",
        loc="left",
    )
    ax.text(
        0.04,
        0.26,
        "Bare, Dynamic and hp12 stay near\nfloat32 roundoff (~10⁻⁷)",
        transform=ax.transAxes,
        color=MUTED,
        fontsize=8.4,
    )

    fig.suptitle(
        "High-pass filtering removes CNO mean-vorticity drift and enstrophy runaway over 5,000 steps",
        color=INK,
        fontsize=13.5,
        weight="bold",
        x=0.01,
        ha="left",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run500", type=Path, default=None)
    parser.add_argument("--runlong", type=Path, default=None)
    parser.add_argument(
        "--out500",
        type=Path,
        default=Path("docs/figures/forced-highpass-ablation.png"),
    )
    parser.add_argument(
        "--outlong",
        type=Path,
        default=Path("docs/figures/forced-long-fidelity.png"),
    )
    args = parser.parse_args()
    if args.run500 is not None:
        render_highpass_ablation(args.run500, args.out500)
    if args.runlong is not None:
        render_long_fidelity(args.runlong, args.outlong)


if __name__ == "__main__":
    main()
