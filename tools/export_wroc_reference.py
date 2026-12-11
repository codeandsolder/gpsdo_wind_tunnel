# /// script
# requires-python = ">=3.13"
# dependencies = ["numpy"]
# ///
"""Convert existing matched WROC observation reductions to differential replay.

Run with uv. Does not reconstruct an absolute receiver clock; phase and rate
are model-minus-comparison product errors on matched observations.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

MODES = {
    "broadcast": ("broadcast", "final", "l1_broadcast", "l1_final"),
    "rapid": ("rapid", "final", None, None),
    "rts": ("rts_irtg_rot", "final", None, None),
    "dual_broadcast": ("dual_broadcast", "dual_final", None, None),
    "dual_rts": ("dual_rts", "dual_final", "rts", "final"),
}

def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def calibration_sigma(values, name):
    finite = values[np.isfinite(values)]
    if finite.size < 100:
        raise ValueError(f"insufficient calibration {name} samples")
    return max(float(np.std(finite, ddof=1)), 1e-15)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--calibration-end-s", type=int, default=21600)
    args = parser.parse_args()
    model, reference, rate_model, rate_reference = MODES[args.mode]
    source = args.archive / ("highrate-dual_broadcast.npz" if model.startswith("dual_") else "highrate-broadcast.npz")
    with np.load(source, allow_pickle=False) as data:
        times = data["time"].astype(float)
        phase = (data[model] - data[reference]) * 1e-9
    if len(times) < 2 or not np.all(np.diff(times) == 1) or times[0] != 0 or phase.shape != times.shape:
        raise ValueError("expected exact one-second WROC time grid")
    rate = np.full_like(phase, np.nan)
    provenance = [f"{source.name} sha256={digest(source)}"]
    if rate_model:
        carrier = args.archive / "highrate-carrier-matched.npz"
        with np.load(carrier, allow_pickle=False) as data:
            if not np.array_equal(data["time"], times[1:]):
                raise ValueError("carrier intervals do not align with code epochs")
            rate[1:] = (data[rate_model] - data[rate_reference]) * 1e-9
        provenance.append(f"{carrier.name} sha256={digest(carrier)}")
    cal = times < args.calibration_end_s
    if cal.sum() < 100 or (~cal).sum() < 100:
        raise ValueError("calibration and held-out intervals must be nonempty")
    phase_sigma = calibration_sigma(phase[cal], "phase")
    rate_sigma = calibration_sigma(rate[cal & np.isfinite(phase)], "rate") if rate_model else 0.0
    selected = np.flatnonzero(~cal)
    samples = []
    for i in selected:
        p = phase[i]
        # The first replay sample has no preceding replay interval.
        r = rate[i] if i != selected[0] else np.nan
        if not np.isfinite(p):
            samples.append({"kind": "missing"})
        elif np.isfinite(r):
            samples.append({"kind": "phase_and_rate", "error_s": float(p), "rate_error": float(r)})
        else:
            samples.append({"kind": "phase", "error_s": float(p)})
    trace = {
        "label": f"WROC 2026-332 {model} minus {reference}",
        "reference": f"Matched retrospective {reference} product; not independent UTC truth",
        "epoch_label": f"2026-11-28 GPS +{int(times[selected[0]])} s",
        "provenance": "; ".join(provenance) + f"; covariance calibrated before {args.calibration_end_s} GPS day seconds",
        "period_s": 1.0, "start_s": 0.0, "phase_sigma_s": phase_sigma, "rate_sigma": rate_sigma,
        "samples": samples,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(trace, separators=(",", ":"), allow_nan=False) + "\n")
    print(json.dumps({
        "mode": args.mode, "calibration_seconds": int(cal.sum()), "heldout_seconds": len(samples),
        "phase_sigma_s": phase_sigma, "rate_sigma": rate_sigma,
        "phase_epochs": sum(s["kind"] != "missing" for s in samples),
        "rate_epochs": sum(s["kind"] == "phase_and_rate" for s in samples),
        "heldout_phase_mean_s": float(np.nanmean(phase[~cal])),
        "heldout_phase_rms_s": float(np.sqrt(np.nanmean(phase[~cal] ** 2))),
        "source_digests": provenance,
    }, indent=2, allow_nan=False))

if __name__ == "__main__":
    main()
