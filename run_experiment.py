"""Run frozen research scripts from the organized project tree."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent
CLASSICAL = ROOT / "02_classical_models"
NEURAL = ROOT / "03_neural_network"
EVALUATION = ROOT / "04_overall_evaluation"
DATA = ROOT / "data/spy_data.csv"
SCRIPTS = {
    "eda": "01_data_exploration.py",
    "classical": "02_classical_models.py",
    "validation": "03_neural_validation.py",
    "tuning": "03b_hyperparameter_selection.py",
    "design-check": "04b_neural_forecasting.py",
    "formal": "04b_neural_forecasting.py",
    "audit-blocks": "audit_formal.py",
}


def audit_inputs(output):
    archived = NEURAL / "results/formal"
    pilot = ROOT / "docs/audit/reference_pilot"
    if not pilot.is_dir():
        raise FileNotFoundError("Use the full research repository for the archived block audit.")
    shutil.copytree(pilot, output / "reference")
    candidate = output / "candidate"
    blocks = candidate / "blocks"
    blocks.mkdir(parents=True)
    for source in (archived / "blocks").glob("*/*.json"):
        destination = blocks / source.name
        if destination.exists():
            raise ValueError(f"Duplicate block {source.name}")
        shutil.copyfile(source, destination)
    shutil.copyfile(archived / "design.json", candidate / "design.json")
    for name in ("har_dwm_21d_W1000_oos.csv", "combined_forecasts_W1000.csv", "main_table_W1000.csv"):
        shutil.copyfile(EVALUATION / "results/formal" / name, candidate / name)
    return ["--reference", output / "reference", "--candidate", candidate]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=SCRIPTS)
    cli.add_argument("--out", type=Path, help="new output directory for this stage")
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--validation", type=Path, default=NEURAL / "results/validation")
    cli.add_argument("--selection", type=Path, default=NEURAL / "results/tuning/frozen_selection.json")
    cli.add_argument("--classical", type=Path, default=CLASSICAL / "results/W1000/forecasts_W1000.csv")
    args = cli.parse_args()
    if args.workers < 1:
        cli.error("--workers must be positive")
    output = (args.out or Path("runs") / args.stage).resolve()
    stage = args.stage
    frozen = [ROOT / n for n in ("data", "01_data_exploration", "02_classical_models",
                                  "03_neural_network", "04_overall_evaluation", "05_report", "docs")]
    if stage != "design-check" and (output.exists() or any(p == output or p in output.parents for p in frozen)):
        cli.error("choose a new output directory outside the archived stages")
    with TemporaryDirectory(prefix="spy-var-code-") as temporary:
        scripts = Path(temporary)
        for folder in [ROOT / "01_data_exploration/code", CLASSICAL / "code", NEURAL / "code", EVALUATION / "code"]:
            for source in folder.glob("*.py"):
                shutil.copyfile(source, scripts / source.name)
        options = ["--data", DATA]
        if stage == "audit-blocks":
            options.extend(audit_inputs(output))
        else:
            options.extend(["--output" if stage == "classical" else "--out", output])
        if stage in ("classical", "validation", "tuning", "formal", "design-check"):
            options.extend(["--workers", str(args.workers)])
        if stage == "tuning":
            options.extend(["--original", args.validation.resolve()])
        if stage in ("formal", "design-check"):
            options.extend(["--selection", args.selection.resolve(), "--classical", args.classical.resolve()])
        if stage == "design-check":
            options.append("--dry-run")
        env = {**os.environ, "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1",
               "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
        subprocess.run([sys.executable, "-B", scripts / SCRIPTS[stage], *options],
                       cwd=scripts, env=env, check=True)


if __name__ == "__main__":
    main()
