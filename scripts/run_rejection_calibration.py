import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from findkin.calibration import (coverage_accuracy_curve, expected_calibration_error,
                                 fit_temperature, temperature_scale)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, help="Fresh directory for the simulated example")
    args = parser.parse_args()
    rng = np.random.default_rng(42)
    scores = rng.beta(5, 2, size=200)
    labels = (rng.random(200) < scores).astype(int)
    fit_scores, test_scores = np.split(scores, 2)
    fit_labels, test_labels = np.split(labels, 2)
    temperature = fit_temperature(fit_scores, fit_labels)
    calibrated = temperature_scale(test_scores, temperature)
    report = {
        "source": "simulated beta scores and Bernoulli labels; no model predictions",
        "temperature": temperature,
        "ece_before": expected_calibration_error(test_scores, test_labels),
        "ece_after": expected_calibration_error(calibrated, test_labels),
        "coverage_accuracy": coverage_accuracy_curve(calibrated, test_labels),
    }
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    path = output / "calibration_rejection.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(path), "report": report}, indent=2))


if __name__ == "__main__":
    main()
