"""Compare every validation seed with the archived amplitude 1.25 run."""

import argparse
import json
from pathlib import Path

import numpy as np

ARCHIVE = Path("docs/results/forced-closure-cno-evaluation.json")
TRAINING = Path("docs/results/forced-closure-cno-training.json")
METRICS = ("mse_30", "high_shell_nmse", "late_enstrophy_log_distance")


def replay_differences(replay: dict, archive: dict, training: dict) -> dict:
    if (
        replay["split"] != "validation"
        or replay["solver"] != training["solver_config"]
        or replay["dns"] != training["dns_config"]
        or replay["forcing"] != archive["held_out_forcing"]
        or replay["steps"] != archive["num_steps"]
        or replay["final_start"] != archive["late_window_start_step"]
        or replay["checkpoints_sha256"] != archive["checkpoints_sha256"]
    ):
        raise ValueError("the supplied replay does not match the archived protocol")
    pairs = list(zip(replay["per_seed"], archive["per_seed"], strict=True))
    if any(row["seed"] != old["seed"] for row, old in pairs):
        raise ValueError("replay and archive must have the same ordered seeds")

    result = {}
    for name in ("cnn", "cno"):
        deltas = {}
        for row, old in pairs:
            new_score, old_score = row["methods"][name], old["methods"][name]
            if not (new_score["finite"] and old_score["finite"]):
                raise ValueError(f"nonfinite {name} on seed {row['seed']}")
            for key in METRICS:
                diff = abs(new_score[key] - old_score[key])
                deltas[key] = max(deltas.get(key, 0), diff)
            transfer = old_score["shared_state_transfer"]
            if transfer["steps"] != row["transfer"]["steps"]:
                raise ValueError("transfer steps differ")
            for label, key in ((name, "cnn_mean_rate"), ("dns", "reference_mean_rate")):
                diff = np.abs(
                    np.subtract(row["transfer"]["rates"][label], transfer[key])
                )
                metric = "dns_rate" if label == "dns" else "model_rate"
                deltas[metric] = max(deltas.get(metric, 0), float(diff.max()))
        result[name] = deltas
    return {"seed_count": len(pairs), "max_absolute_difference": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path)
    args = parser.parse_args()
    result = replay_differences(
        json.loads(args.evaluation.read_text()),
        json.loads(ARCHIVE.read_text()),
        json.loads(TRAINING.read_text()),
    )
    print(json.dumps(result, indent=2, allow_nan=False))
