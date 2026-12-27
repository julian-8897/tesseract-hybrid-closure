"""Diagnose large-scale errors and long-horizon failure modes of frozen closures."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from .baselines import dynamic_smagorinsky_tendency, smagorinsky_rollout
from .checkpointing import validate_sha256_digest
from .constants import COARSE_NUM_POINTS, DOMAIN_EXTENT, VALIDATION_SEED_RANGE
from .forced_adapters import ADAPTERS, load_adapters
from .forced_cache import cached_references
from .forced_flow import ForcedVorticityStepper, KolmogorovForcing
from .forced_metrics import score, summarise
from .forced_operator_test import DNS_CONFIG, SOLVER_CONFIG
from .forced_pilot import PILOT_STEPS, PILOT_WINDOW_START
from .forced_training import write_json
from .generalisation import load_models
from .losses import closure_rollout, no_closure_rollout
from .spectra import (
    coarse_grid_max_wavenumber,
    error_decomposition,
    radial_spectra,
)

SHELL_BANDS: dict[str, slice] = {
    "mean": slice(0, 1),
    "large": slice(1, 13),
    "large_incl_mean": slice(0, 13),
    "mid": slice(13, 22),
    "high": slice(22, 33),
    "all": slice(0, 46),
}
MAX_SHELL = coarse_grid_max_wavenumber(COARSE_NUM_POINTS)  # 32


@dataclass(frozen=True)
class DiagnosticCase:
    amplitude: float = 1.0
    mode: int = 4
    diffusivity: float = SOLVER_CONFIG.diffusivity
    steps: int = PILOT_STEPS
    dns_substeps: int = 1
    sample_stride: int = 25

    def __post_init__(self) -> None:
        if type(self.steps) is not int or self.steps < PILOT_STEPS:
            raise ValueError("each case needs at least 500 steps")
        if type(self.dns_substeps) is not int or self.dns_substeps < 1:
            raise ValueError("dns_substeps must be a positive integer")
        if type(self.sample_stride) is not int or self.sample_stride < 1:
            raise ValueError("sample_stride must be a positive integer")
        if self.steps % self.sample_stride != 0:
            raise ValueError("steps must be divisible by sample_stride")
        KolmogorovForcing(amplitude=self.amplitude, mode=self.mode)
        replace(
            DNS_CONFIG,
            diffusivity=self.diffusivity,
            dt=DNS_CONFIG.dt / self.dns_substeps,
        )


@dataclass(frozen=True)
class Arm:
    base: str
    high_pass: int | None = None
    notch56: bool = False

    def __post_init__(self) -> None:
        if self.base not in {
            "no_closure",
            "dynamic",
            "cnn",
            "cno",
            "phase12",
            *ADAPTERS,
        }:
            raise ValueError(f"unsupported base arm: {self.base!r}")
        if type(self.notch56) is not bool or (
            self.notch56 and (self.base != "cno" or self.high_pass != 0)
        ):
            raise ValueError("notch56 requires a mean-conserving CNO")
        if self.high_pass is not None:
            if self.base not in {"cnn", "cno"}:
                raise ValueError("high_pass is only valid for learned closures")
            if type(self.high_pass) is not int or not 0 <= self.high_pass < MAX_SHELL:
                raise ValueError("high_pass must be an integer in [0, 31]")


def read_diagnostic_plan(
    path: Path,
) -> tuple[dict, dict[str, DiagnosticCase], dict[str, Arm]]:
    plan = json.loads(path.read_text())
    seeds = plan["seeds"]
    if not seeds or any(
        type(s) is not int or s not in VALIDATION_SEED_RANGE for s in seeds
    ):
        raise ValueError("only validation seeds are permitted")
    if len(set(seeds)) != len(seeds):
        raise ValueError("duplicate seed")
    for name in ("cnn", "cno"):
        validate_sha256_digest(plan["checkpoints_sha256"][name])
    cases = {name: DiagnosticCase(**fields) for name, fields in plan["cases"].items()}
    arms = {name: Arm(**fields) for name, fields in plan["arms"].items()}
    if not cases or not arms:
        raise ValueError("plan must define at least one case and one arm")
    return plan, cases, arms


def high_pass_mask(num_points: int, max_zero_shell: int) -> jnp.ndarray:
    """Boolean rfft2 mask that zeros all modes with round(|k|) <= max_zero_shell."""
    if type(max_zero_shell) is not int or max_zero_shell < 0:
        raise ValueError("max_zero_shell must be a non-negative integer")
    kx = np.fft.fftfreq(num_points) * num_points
    ky = np.fft.rfftfreq(num_points) * num_points
    shell = np.rint(np.sqrt(kx[:, None] ** 2 + ky[None, :] ** 2)).astype(np.int64)
    return jnp.asarray(shell > max_zero_shell, dtype=jnp.float32)


def high_pass_tendency(
    tendency: jax.Array, max_zero_shell: int, *, notch56: bool = False
) -> jax.Array:
    """Keep shells above the cutoff, optionally excluding rounded shells 5 and 6."""
    if tendency.ndim != 3 or tendency.shape[1] != tendency.shape[2]:
        raise ValueError(f"expected (1, N, N) tendency, got {tendency.shape}")
    n = tendency.shape[-1]
    mask = high_pass_mask(n, max_zero_shell)
    if notch56:
        # Remove the discarded DC component before the float32 FFT to limit roundoff.
        tendency = tendency - jnp.mean(tendency, axis=(-2, -1), keepdims=True)
        mask = mask * (1 - high_pass_mask(n, 4) + high_pass_mask(n, 6))
    q_hat = jnp.fft.rfft2(tendency, axes=(-2, -1))
    filtered = jnp.fft.irfft2(q_hat * mask, s=(n, n), axes=(-2, -1))
    return filtered.astype(tendency.dtype)


def band_error_decomposition(
    prediction: np.ndarray, target: np.ndarray, *, start_step: int
) -> dict[str, dict[str, float]]:
    """Split window-summed squared Fourier error into amplitude and phase parts.

    Returns exact NMSE contributions per shell band so that
    ``amplitude_nmse + phase_nmse == total_nmse`` for every band with non-zero
    reference power.
    """
    idx = start_step - 1
    pred_win = np.asarray(prediction[idx:], dtype=np.float64)
    targ_win = np.asarray(target[idx:], dtype=np.float64)
    decomp = error_decomposition(pred_win, targ_win)
    amp_shell = decomp.amplitude.sum(axis=(0, 1))
    phase_shell = decomp.phase.sum(axis=(0, 1))
    # Reference power is 2 * enstrophy because enstrophy = 0.5 * |omega_hat|^2.
    ref_power = 2.0 * radial_spectra(targ_win).enstrophy.sum(axis=(0, 1))

    result = {}
    for name, sl in SHELL_BANDS.items():
        amp = float(amp_shell[sl].sum())
        phase = float(phase_shell[sl].sum())
        total = amp + phase
        power = float(ref_power[sl].sum())
        result[name] = {
            "amplitude_power": amp,
            "phase_power": phase,
            "reference_power": power,
            "amplitude_nmse": amp / power if power > 0.0 else None,
            "phase_nmse": phase / power if power > 0.0 else None,
            "total_nmse": total / power if power > 0.0 else None,
            "phase_fraction": phase / total if total > 0.0 else 0.0,
        }
    return result


def _shell_power_and_cross(
    omega_star: np.ndarray, q_model: np.ndarray, q_dns: np.ndarray, dt: float
) -> dict:
    """Shell-resolved one-step tendency spectrum, error and enstrophy budget.

    Uses the exact identity for one step ``omega_next = omega_star + dt * q``:
    ``(Z(omega_next) - Z(omega_star)) / dt = Re(conj(omega_star_hat) * q_hat)
    + 0.5 * dt * |q_hat|^2``.
    """
    n = omega_star.shape[-1]
    scale = 1.0 / (n * n)
    w_hat = np.fft.fft2(omega_star.astype(np.float64), axes=(-2, -1)) * scale
    m_hat = np.fft.fft2(q_model.astype(np.float64), axes=(-2, -1)) * scale
    d_hat = np.fft.fft2(q_dns.astype(np.float64), axes=(-2, -1)) * scale

    modes = np.fft.fftfreq(n) * n
    shell = np.rint(np.sqrt(modes[:, None] ** 2 + modes[None, :] ** 2)).astype(np.int64)
    num_shells = int(shell.max()) + 1
    flat_shell = shell.reshape(-1)

    def bin_mean(density: np.ndarray) -> np.ndarray:
        # Average over sampled steps and channel axis, then sum within each shell.
        mean_map = density.mean(axis=(0, 1)).reshape(-1)
        out = np.zeros(num_shells, dtype=np.float64)
        np.add.at(out, flat_shell, mean_map)
        return out

    model_power = bin_mean(0.5 * np.abs(m_hat) ** 2)
    dns_power = bin_mean(0.5 * np.abs(d_hat) ** 2)
    err_power = bin_mean(0.5 * np.abs(m_hat - d_hat) ** 2)
    cross_md = bin_mean(0.5 * np.real(m_hat * np.conjugate(d_hat)))
    linear_rate = bin_mean(np.real(np.conjugate(w_hat) * m_hat))
    quad_rate = bin_mean(0.5 * dt * np.abs(m_hat) ** 2)
    dns_linear = bin_mean(np.real(np.conjugate(w_hat) * d_hat))
    dns_quad = bin_mean(0.5 * dt * np.abs(d_hat) ** 2)

    bands = {}
    for name, sl in SHELL_BANDS.items():
        mp = float(model_power[sl].sum())
        dp = float(dns_power[sl].sum())
        ep = float(err_power[sl].sum())
        cm = float(cross_md[sl].sum())
        denom = float(np.sqrt(mp * dp))
        bands[name] = {
            "model_power": mp,
            "dns_power": dp,
            "error_power": ep,
            "nmse": ep / dp if dp > 0.0 else None,
            "rms_ratio": float(np.sqrt(mp / dp)) if dp > 0.0 else None,
            "correlation": cm / denom if denom > 0.0 else 0.0,
            "linear_rate": float(linear_rate[sl].sum()),
            "quad_rate": float(quad_rate[sl].sum()),
            "total_rate": float((linear_rate + quad_rate)[sl].sum()),
            "dns_total_rate": float((dns_linear + dns_quad)[sl].sum()),
        }

    k_slice = slice(0, MAX_SHELL + 1)
    return {
        "mean_tendency_bias": float(np.mean(q_model)),
        "mean_tendency_abs_bias": float(
            np.mean(np.abs(np.mean(q_model, axis=(-2, -1))))
        ),
        "dns_mean_tendency_bias": float(np.mean(q_dns)),
        "model_power_by_shell": model_power[k_slice].tolist(),
        "dns_power_by_shell": dns_power[k_slice].tolist(),
        "error_power_by_shell": err_power[k_slice].tolist(),
        "linear_rate_by_shell": linear_rate[k_slice].tolist(),
        "quad_rate_by_shell": quad_rate[k_slice].tolist(),
        "dns_rate_by_shell": (dns_linear + dns_quad)[k_slice].tolist(),
        "bands": bands,
    }


def shared_state_tendency_audit(
    stepper: ForcedVorticityStepper,
    reference,
    params: dict,
    corrections: dict,
    *,
    sample_steps: list[int],
) -> dict:
    """Evaluate one-step closure tendencies against exact filtered DNS tendencies."""
    indices = jnp.asarray([s - 1 for s in sample_steps], dtype=jnp.int32)
    preceding = jnp.concatenate(
        [reference.initial_coarse[None], reference.targets[:-1]], axis=0
    )
    dt = float(stepper.config.dt)
    step_batch = jax.jit(lambda batch: jax.lax.map(stepper, batch))
    omega_star = np.asarray(step_batch(preceding[indices]))
    targets = np.asarray(reference.targets[indices])
    q_dns = (targets.astype(np.float64) - omega_star.astype(np.float64)) / dt

    omega_star_jnp = jnp.asarray(omega_star, dtype=jnp.float32)
    methods = {}
    for name, fn in corrections.items():
        p = params.get(name)
        eval_q = jax.jit(
            lambda batch, _p=p, _fn=fn: jax.lax.map(lambda x: _fn(_p, x), batch)
        )
        q_model = np.asarray(eval_q(omega_star_jnp))
        methods[name] = _shell_power_and_cross(omega_star, q_model, q_dns, dt)
    return {"steps": sample_steps, "methods": methods}


def _vorticity_distribution(
    field: np.ndarray, reference: np.ndarray
) -> dict[str, float]:
    x = np.asarray(field, dtype=np.float64).reshape(-1)
    y = np.asarray(reference, dtype=np.float64).reshape(-1)
    mean = float(np.mean(x))
    centered = x - mean
    var = float(np.mean(centered**2))
    std = float(np.sqrt(var))
    if std > 0.0:
        z = centered / std
        skew = float(np.mean(z**3))
        kurt = float(np.mean(z**4) - 3.0)
    else:
        skew = 0.0
        kurt = 0.0
    # Exact 1D Wasserstein-1 distance between equal-size empirical distributions.
    w1 = float(np.mean(np.abs(np.sort(x) - np.sort(y))))
    return {
        "mean": mean,
        "std": std,
        "skewness": skew,
        "excess_kurtosis": kurt,
        "p99_abs": float(np.quantile(np.abs(x), 0.99)),
        "max_abs": float(np.max(np.abs(x))),
        "wasserstein_1": w1,
    }


def _trajectory_timeseries(
    states: np.ndarray, *, forcing_mode: int, sample_stride: int
) -> dict:
    # Include step 1 (index 0) and every sample_stride step up to N.
    steps = list(range(sample_stride, len(states) + 1, sample_stride))
    indices = [s - 1 for s in steps]
    sampled = np.asarray(states[indices], dtype=np.float64)
    spec = radial_spectra(sampled, domain_extent=DOMAIN_EXTENT)
    ens = spec.enstrophy[:, 0, :]
    eng = spec.energy[:, 0, :]
    return {
        "steps": steps,
        "mean_vorticity": np.mean(sampled, axis=(1, 2, 3)).tolist(),
        "energy": eng.sum(axis=-1).tolist(),
        "enstrophy": ens.sum(axis=-1).tolist(),
        "enstrophy_large": ens[:, 0:13].sum(axis=-1).tolist(),
        "enstrophy_mid": ens[:, 13:22].sum(axis=-1).tolist(),
        "enstrophy_high": ens[:, 22:33].sum(axis=-1).tolist(),
        "enstrophy_forced": ens[:, forcing_mode].tolist(),
    }


def physical_fidelity(
    prediction: np.ndarray,
    target: np.ndarray,
    *,
    forcing_mode: int,
    sample_stride: int,
    final_start: int,
) -> dict:
    """Compute conservation, energy/enstrophy budgets, spectra, PDFs and error splits."""
    bad = np.flatnonzero(~np.isfinite(prediction).all(axis=(1, 2, 3)))
    if bad.size:
        return {"finite": False, "first_nonfinite_step": int(bad[0]) + 1}

    final_idx = final_start - 1
    pred_final = np.asarray(prediction[final_idx:], dtype=np.float64)
    targ_final = np.asarray(target[final_idx:], dtype=np.float64)
    pred_spec = radial_spectra(pred_final, domain_extent=DOMAIN_EXTENT)
    targ_spec = radial_spectra(targ_final, domain_extent=DOMAIN_EXTENT)
    k_slice = slice(0, MAX_SHELL + 1)

    pred_ens = pred_spec.enstrophy[:, 0, k_slice].mean(axis=0)
    targ_ens = targ_spec.enstrophy[:, 0, k_slice].mean(axis=0)
    pred_eng = pred_spec.energy[:, 0, k_slice].mean(axis=0)
    targ_eng = targ_spec.energy[:, 0, k_slice].mean(axis=0)

    ts = _trajectory_timeseries(
        prediction, forcing_mode=forcing_mode, sample_stride=sample_stride
    )
    max_abs_mean = float(
        np.max(np.abs(np.mean(prediction.astype(np.float64), axis=(1, 2, 3))))
    )

    result = {
        "finite": True,
        "max_abs_mean_vorticity": max_abs_mean,
        "final_energy_ratio": float(pred_eng.sum() / targ_eng.sum()),
        "final_enstrophy_ratio": float(pred_ens.sum() / targ_ens.sum()),
        "final_large_enstrophy_ratio": float(
            pred_ens[0:13].sum() / targ_ens[0:13].sum()
        ),
        "final_mid_enstrophy_ratio": float(
            pred_ens[13:22].sum() / targ_ens[13:22].sum()
        ),
        "final_high_enstrophy_ratio": float(
            pred_ens[22:33].sum() / targ_ens[22:33].sum()
        ),
        "final_enstrophy_spectrum": pred_ens.tolist(),
        "final_energy_spectrum": pred_eng.tolist(),
        "final_distribution": _vorticity_distribution(pred_final, targ_final),
        "error_split_251_500": band_error_decomposition(
            prediction[:PILOT_STEPS],
            target[:PILOT_STEPS],
            start_step=PILOT_WINDOW_START,
        ),
        "timeseries": ts,
    }
    if len(target) > PILOT_STEPS:
        result["error_split_final"] = band_error_decomposition(
            prediction, target, start_step=final_start
        )
    return result


def make_arm_rollouts(stepper, closures: dict, arms: dict[str, Arm], steps: int):
    def learned(closure, arm: Arm):
        def fn(p, x):
            def run():
                q = closure(p, x)
                return (
                    q
                    if arm.high_pass is None
                    else high_pass_tendency(q, arm.high_pass, notch56=arm.notch56)
                )

            return jax.lax.cond(jnp.isfinite(x).all(), run, lambda: x)

        return jax.jit(lambda p, x: closure_rollout(stepper, p, x, steps, closure=fn))

    rollouts = {}
    for name, arm in arms.items():
        if arm.base == "no_closure":
            rollouts[name] = jax.jit(lambda _, x: no_closure_rollout(stepper, x, steps))
        elif arm.base == "dynamic":
            rollouts[name] = jax.jit(
                lambda _, x: smagorinsky_rollout(stepper, x, steps, dynamic=True)
            )
        else:
            rollouts[name] = learned(closures[arm.base], arm)
    return rollouts


def evaluate_seeds(
    seeds,
    *,
    case_name: str,
    case: DiagnosticCase,
    arms: dict[str, Arm],
    forcing: KolmogorovForcing,
    solver,
    dns,
    checkpoints,
    adapter_dir: Path | None = None,
    cache_dir: Path,
    progress: Path,
) -> list[dict]:
    params, closures = load_models(*checkpoints)
    phase = any(arm.base == "phase12" for arm in arms.values())
    if phase or any(arm.base in ADAPTERS for arm in arms.values()):
        if adapter_dir is None:
            raise ValueError("Adapter evaluation requires --adapter-dir")
        params, closures = load_adapters(
            adapter_dir,
            params["cno"],
            closures["cno"],
            checkpoints[2],
            phase_dt=solver.dt if phase else None,
        )
    stepper = ForcedVorticityStepper(solver, forcing)
    generate = cached_references(
        cache_dir, dns, forcing, case.steps, substeps=case.dns_substeps
    )
    rollouts = make_arm_rollouts(stepper, closures, arms, case.steps)
    corrections = {
        **closures,
        "dynamic": lambda _, x: dynamic_smagorinsky_tendency(
            x, domain_extent=solver.domain_extent
        ),
    }
    final_start = (
        PILOT_WINDOW_START
        if case.steps == PILOT_STEPS
        else case.steps - PILOT_STEPS + 1
    )
    early_steps = list(range(PILOT_WINDOW_START, PILOT_STEPS + 1, 10))
    late_steps = (
        list(range(final_start, case.steps + 1, 10))
        if case.steps > PILOT_STEPS
        else None
    )

    rows = []
    for seed in seeds:
        started = perf_counter()
        reference, cache = generate(seed)
        target = np.asarray(reference.targets)
        dns_ts = _trajectory_timeseries(
            target, forcing_mode=case.mode, sample_stride=case.sample_stride
        )
        targ_final = np.asarray(target[final_start - 1 :], dtype=np.float64)
        targ_spec = radial_spectra(targ_final, domain_extent=DOMAIN_EXTENT)
        dns_final = {
            "enstrophy_spectrum": targ_spec.enstrophy[:, 0, : MAX_SHELL + 1]
            .mean(axis=0)
            .tolist(),
            "energy_spectrum": targ_spec.energy[:, 0, : MAX_SHELL + 1]
            .mean(axis=0)
            .tolist(),
            "distribution": _vorticity_distribution(targ_final, targ_final),
        }

        methods = {}
        fidelity = {}
        for name, arm in arms.items():
            prediction = np.asarray(
                rollouts[name](params.get(arm.base), reference.initial_coarse)
            )
            methods[name] = score(prediction, target, case.mode)
            fidelity[name] = physical_fidelity(
                prediction,
                target,
                forcing_mode=case.mode,
                sample_stride=case.sample_stride,
                final_start=final_start,
            )

        audit = {
            "early_251_491": shared_state_tendency_audit(
                stepper, reference, params, corrections, sample_steps=early_steps
            )
        }
        if late_steps is not None:
            audit["late_final"] = shared_state_tendency_audit(
                stepper, reference, params, corrections, sample_steps=late_steps
            )

        row = {
            "seed": seed,
            "reference": cache,
            "dns_timeseries": dns_ts,
            "dns_final": dns_final,
            "methods": methods,
            "fidelity": fidelity,
            "tendency_audit": audit,
        }
        write_json(progress / f"{seed}.json", row)
        rows.append(row)
        print(
            f"{case_name} seed {seed} in {perf_counter() - started:.1f}s, cache hit={cache['hit']}",
            flush=True,
        )
    return rows


def summarise_fidelity(rows: list[dict], arms: dict[str, Arm]) -> dict[str, float]:
    """Compact median fidelity metrics for flat exp tracking."""
    summary: dict[str, float] = {}
    scalar_keys = (
        "max_abs_mean_vorticity",
        "final_energy_ratio",
        "final_enstrophy_ratio",
        "final_large_enstrophy_ratio",
        "final_high_enstrophy_ratio",
    )
    for name in arms:
        fids = [row["fidelity"][name] for row in rows]
        if not all(f["finite"] for f in fids):
            continue
        for key in scalar_keys:
            summary[f"{name}_median_{key}"] = median(f[key] for f in fids)
        summary[f"{name}_median_final_wasserstein_1"] = median(
            f["final_distribution"]["wasserstein_1"] for f in fids
        )
        summary[f"{name}_median_large_phase_fraction_251_500"] = median(
            f["error_split_251_500"]["large_incl_mean"]["phase_fraction"] for f in fids
        )
        summary[f"{name}_median_large_amp_nmse_251_500"] = median(
            f["error_split_251_500"]["large_incl_mean"]["amplitude_nmse"] for f in fids
        )
        summary[f"{name}_median_large_phase_nmse_251_500"] = median(
            f["error_split_251_500"]["large_incl_mean"]["phase_nmse"] for f in fids
        )
    return summary


def run_case(
    case_name: str,
    case: DiagnosticCase,
    arms: dict[str, Arm],
    plan: dict,
    args: argparse.Namespace,
    output: Path,
) -> dict:
    seeds = plan["seeds"]
    forcing = KolmogorovForcing(amplitude=case.amplitude, mode=case.mode)
    solver = replace(SOLVER_CONFIG, diffusivity=case.diffusivity)
    dns = replace(
        DNS_CONFIG,
        diffusivity=case.diffusivity,
        dt=DNS_CONFIG.dt / case.dns_substeps,
    )
    progress = output / "seeds"
    progress.mkdir(parents=True)
    evaluate = partial(
        evaluate_seeds,
        case_name=case_name,
        case=case,
        arms=arms,
        forcing=forcing,
        solver=solver,
        dns=dns,
        adapter_dir=getattr(args, "adapter_dir", None),
        checkpoints=(args.cnn, args.cno, plan["checkpoints_sha256"]),
        cache_dir=args.cache,
        progress=progress,
    )
    if args.workers == 1:
        rows = evaluate(seeds)
    else:
        batches = [seeds[i :: args.workers] for i in range(args.workers)]
        with ProcessPoolExecutor(
            max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            rows = [row for group in pool.map(evaluate, batches) for row in group]
        rows.sort(key=lambda row: seeds.index(row["seed"]))

    metrics, pairs = summarise(rows, seeds)
    fidelity_summary = summarise_fidelity(rows, arms)
    all_metrics = {**metrics, **fidelity_summary}
    report = {
        "case": case_name,
        "split": "validation",
        "forcing": asdict(forcing),
        "solver": asdict(solver),
        "dns": asdict(dns),
        "dns_substeps": case.dns_substeps,
        "steps": case.steps,
        "arms": {
            k: (asdict(v) if v.notch56 else dict(base=v.base, high_pass=v.high_pass))
            for k, v in arms.items()
        },
        "checkpoints_sha256": plan["checkpoints_sha256"],
        "per_seed": rows,
        "metrics": metrics,
        "fidelity_metrics": fidelity_summary,
        "paired_errors": pairs,
    }
    write_json(output / "diagnostics.json", report)
    print(json.dumps(all_metrics, indent=2), flush=True)
    return all_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--case", nargs="+", required=True)
    parser.add_argument("--arms", nargs="+", default=None)
    parser.add_argument("--cnn", type=Path, required=True)
    parser.add_argument("--cno", type=Path, required=True)
    parser.add_argument("--adapter-dir", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument(
        "--workers", type=int, default=1, help="independent seed processes per case"
    )
    args = parser.parse_args()
    output = Path(os.environ["EXP_OUT"])
    plan, cases, all_arms = read_diagnostic_plan(args.config)
    if len(set(args.case)) != len(args.case) or set(args.case) - cases.keys():
        parser.error("select distinct cases from the configuration")
    if args.arms is None:
        selected_arms = all_arms
    else:
        if len(set(args.arms)) != len(args.arms) or set(args.arms) - all_arms.keys():
            parser.error("select distinct arms from the configuration")
        selected_arms = {name: all_arms[name] for name in args.arms}
    if not 1 <= args.workers <= len(plan["seeds"]):
        parser.error("workers must be between one and the number of seeds")
    metrics = {}
    for name in args.case:
        result = run_case(name, cases[name], selected_arms, plan, args, output / name)
        metrics.update({f"{name}_{k}": v for k, v in result.items()})
    write_json(output / "metrics.json", metrics)


if __name__ == "__main__":
    main()
