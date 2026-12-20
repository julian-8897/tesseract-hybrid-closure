"""Content-checked, validation-only cache of filtered Kolmogorov trajectories."""

import json
import os
from collections.abc import Callable
from dataclasses import asdict
from functools import cache
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

import jax
import jax.numpy as jnp
import numpy as np

from . import constants, data, forced_flow
from .configs import DNSConfig
from .constants import COARSE_NUM_POINTS, VALIDATION_SEED_RANGE
from .data import ReferenceTrajectory
from .forced_flow import KolmogorovForcing, forced_reference_generator


@cache
def _environment() -> dict:
    return {
        "backend": jax.default_backend(),
        "versions": {name: version(name) for name in ("jax", "jaxlib", "exponax")},
        "source_sha256": {
            module.__name__: sha256(Path(module.__file__).read_bytes()).hexdigest()
            for module in (constants, data, forced_flow)
        },
    }


def _digest(recipe: str, initial: np.ndarray, targets: np.ndarray) -> str:
    digest = sha256(recipe.encode())
    for field in (initial, targets):
        digest.update(np.ascontiguousarray(field))
    return digest.hexdigest()


def _validate(initial: np.ndarray, targets: np.ndarray, steps: int) -> None:
    shape = (1, COARSE_NUM_POINTS, COARSE_NUM_POINTS)
    for field, expected in ((initial, shape), (targets, (steps, *shape))):
        if field.shape != expected or field.dtype != np.float32:
            raise ValueError(f"expected float32 reference of shape {expected}")
        if not np.isfinite(field).all():
            raise FloatingPointError("nonfinite reference trajectory")


def cached_references(
    root: Path,
    dns: DNSConfig,
    forcing: KolmogorovForcing,
    steps: int,
    *,
    read_only: bool = False,
    substeps: int = 1,
) -> Callable[[int], tuple[ReferenceTrajectory, dict]]:
    """Reuse one compiled generator per condition and never replace cache entries."""
    if not read_only:
        root.mkdir(parents=True, exist_ok=True)
    generate = forced_reference_generator(
        dns, forcing, steps, split="validation", substeps=substeps
    )
    common = {
        "schema": 1,
        "split": "validation",
        "dns": asdict(dns),
        "dns_substeps": substeps,
        "forcing": asdict(forcing),
        "steps": steps,
        "coarse_size": COARSE_NUM_POINTS,
        **_environment(),
    }

    def get(seed: int) -> tuple[ReferenceTrajectory, dict]:
        if type(seed) is not int or seed not in VALIDATION_SEED_RANGE:
            raise ValueError(f"expected a validation seed, got {seed!r}")
        recipe = json.dumps(dict(common, seed=seed), sort_keys=True, allow_nan=False)
        key = sha256(recipe.encode()).hexdigest()
        path = root / f"{key}.npz"
        hit = path.exists()
        if read_only and not hit:
            raise FileNotFoundError(f"missing cached reference for seed {seed}: {path}")
        if not hit:
            reference = generate(seed)
            initial = np.asarray(reference.initial_coarse)
            targets = np.asarray(reference.targets)
            _validate(initial, targets, steps)
            digest = _digest(recipe, initial, targets)
            with NamedTemporaryFile(dir=root) as temp:
                np.savez(
                    temp, recipe=recipe, initial=initial, targets=targets, sha256=digest
                )
                temp.flush()
                try:
                    os.link(temp.name, path)
                except FileExistsError:
                    # A concurrent writer published first. Check its result below.
                    hit = True
        if hit:
            with np.load(path, allow_pickle=False) as payload:
                initial, targets = payload["initial"], payload["targets"]
                _validate(initial, targets, steps)
                digest = _digest(recipe, initial, targets)
                if recipe != str(payload["recipe"]) or digest != str(payload["sha256"]):
                    raise ValueError(f"reference cache integrity failure: {path}")
            reference = ReferenceTrajectory(jnp.asarray(initial), jnp.asarray(targets))
        return reference, {"key": key, "sha256": digest, "hit": hit}

    return get
