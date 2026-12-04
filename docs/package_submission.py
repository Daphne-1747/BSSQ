"""Build a deterministic coursework ZIP from an explicit list of required inputs."""
import argparse
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED


ROOT = Path(__file__).resolve().parents[1]


def contents():
    yield from ("requirements.txt", "requirements-backtest.txt", "run_experiment.py",
                "data/spy_data.csv", "05_report/SPY_VaR_report.pdf", "05_report/Manuscript.md",
                "01_data_exploration/code/01_data_exploration.py",
                "02_classical_models/code/02_classical_models.py",
                "04_overall_evaluation/code/backtest_saved.py", "04_overall_evaluation/code/evaluation.py",
                "03_neural_network/results/tuning/design.json",
                "03_neural_network/results/tuning/frozen_selection.json")
    for script in ("03_neural_validation", "03b_hyperparameter_selection",
                   "04b_neural_forecasting", "neural_common"):
        yield f"03_neural_network/code/{script}.py"
    for script in ("make_report_figures", "build_report"):
        yield f"05_report/code/{script}.py"
    for number in range(1, 6):
        yield f"05_report/figures/figure-{number}.png"
    for tail in ("01", "05", "10"):
        yield f"02_classical_models/results/figures/var_W1000_{tail}.png"
    for window in (500, 1000, 1500, 2000):
        for prefix in ("forecasts", "backtests", "main_table"):
            yield f"02_classical_models/results/W{window}/{prefix}_W{window}.csv"
    for prefix in ("combined_forecasts", "backtests", "main_table"):
        yield f"04_overall_evaluation/results/formal/{prefix}_W1000.csv"


def packed_file(archive, name, data):
    info = ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0))
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    archive.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=9)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    out = cli.parse_args().out
    with ZipFile(out, "x") as archive:
        readme = (ROOT / "README.md").read_text("utf8")
        label = "[英文报告（PDF）]"
        header = next(line for line in readme.splitlines() if line.startswith(label))
        readme = readme.replace(header, "[英文报告（PDF）](05_report/SPY_VaR_report.pdf) · "
                                "[完整仓库与版本记录](https://github.com/Daphne-1747/BSSQ/tree/submission/academic-v1.2)")
        packed_file(archive, "README.md", readme.encode("utf8"))
        for name in sorted(contents()):
            packed_file(archive, name, (ROOT / name).read_bytes())
    with ZipFile(out) as archive:
        if archive.testzip() is not None:
            raise ValueError("ZIP checksum validation failed")
        print(len(archive.namelist()), "verified files", out.resolve())


if __name__ == "__main__":
    main()
