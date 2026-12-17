"""Audit the submitted tables with the Python standard library."""
import csv
from math import isclose
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def check(rows, expected, pairs):
    keys = {(r["source"], r["target"], r["landmark"]) for r in rows}
    assert len(rows) == 36 and keys == pairs
    assert isclose(median(float(r["error_px"]) for r in rows), float(expected))


def main():
    experiments = read("report/experiments.csv")
    errors = read("report/landmarks.csv")
    timings = read("report/timings.csv")
    pairs = {(r["source"], r["target"], r["landmark"]) for r in errors}
    assert len(experiments) == 9 and len(pairs) == 36
    for row in experiments:
        run = row["run"]
        check([r for r in errors if r["run"] == run], row["px"], pairs)
        times = [float(r["seconds"]) for r in timings if r["run"] == run]
        assert len(times) == 3 and isclose(median(times), float(row["seconds"]))
    icp = read("report/icp.csv")
    assert len(icp) == 4
    for row in icp:
        if row["stage"] == "After":
            check(read(f"report/{row['model'].lower()}_after.csv"), row["median_px"], pairs)
        else:
            exp = next(e for e in experiments if (e["model"], e["res"]) == (row["model"], row["res"]))
            assert isclose(float(exp["px"]), float(row["median_px"]))
    refs = read("reference/summary.csv")
    detail = read("reference/errors.csv")
    assert len(refs) == 21
    for row in refs:
        check([r for r in detail if r["run"] == row["run"]], row["median_px"], pairs)
    print("Verified 9 configurations, 27 timings, 2 ICP comparisons and 21 reference runs.")


if __name__ == "__main__":
    main()
