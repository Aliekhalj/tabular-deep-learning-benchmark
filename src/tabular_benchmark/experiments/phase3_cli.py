"""Phase 3 preflight and explicitly requested pilot commands."""
import argparse
import json
from pathlib import Path

from tabular_benchmark.experiments.phase3 import MODELS, enumerate_fits, run_full_experiment, run_pilot, validate_frozen_configurations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("validate", "enumerate", "pilot", "run-full"))
    parser.add_argument("--report", type=Path, default=Path("results/phase3_configuration_validation.json"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--models", nargs="+", choices=MODELS, help="Optional Phase 3 model subset for run-full.")
    args = parser.parse_args()
    if args.command == "validate":
        report = validate_frozen_configurations()
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"status": report["status"], "checked": report["checked"], "unavailable": len(report["unavailable"]), "errors": len(report["errors"]), "report": str(args.report)}))
        if report["status"] != "ok":
            raise SystemExit(1)
    elif args.command == "enumerate":
        fits, unavailable = enumerate_fits()
        combinations = {(fit.dataset, fit.model) for fit in fits}
        print(json.dumps({"eligible_combinations": len(combinations), "unavailable": unavailable, "noise_fits": sum(f.experiment == "noise" for f in fits), "rotation_fits": sum(f.experiment == "rotation" for f in fits), "total_fits": len(fits)}, indent=2))
    elif args.command == "pilot":
        results = run_pilot(requested_device=args.device)
        failures = len([r for r in results if r.get("status") == "failed"])
        print(f"Pilot finished: {len(results)} successful/skipped fits; failures={failures}; output=results/phase3_pilot")
    else:
        run_full_experiment(requested_device=args.device, models=args.models)


if __name__ == "__main__":
    main()
