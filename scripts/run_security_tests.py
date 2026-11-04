#!/usr/bin/env python3
"""Run the adversarial certificate tests and record each required scenario."""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from tests.test_security_complete import SECURITY_CASES


def _pytest_case_results(xml_path: Path) -> dict[str, str]:
    if not xml_path.exists():
        return {}
    root = ET.parse(xml_path).getroot()
    results: dict[str, str] = {}
    for case in root.iter("testcase"):
        outcome = "PASS"
        if case.find("failure") is not None or case.find("error") is not None:
            outcome = "FAIL"
        elif case.find("skipped") is not None:
            outcome = "NOT RUN"
        results[case.get("name", "")] = outcome
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--report",
        type=Path,
        default=PROJECT_ROOT / "research_finalization" / "security_test_results.csv",
        help="New CSV path; existing files are never overwritten.",
    )
    args = parser.parse_args()
    report_path = args.report.resolve()
    if report_path.exists():
        raise FileExistsError(f"Refusing to overwrite security report: {report_path}")

    test_path = PROJECT_ROOT / "tests" / "test_security_complete.py"
    with tempfile.TemporaryDirectory(prefix="unlearning-security-tests-") as temp:
        xml_path = Path(temp) / "pytest.xml"
        command = [
            sys.executable,
            "-m",
            "pytest",
            str(test_path),
            "-q",
            f"--junitxml={xml_path}",
        ]
        completed = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
        actual_results = _pytest_case_results(xml_path)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "test_id",
        "test",
        "expected_result",
        "actual_result",
        "pass_fail",
        "threat_model",
        "explanation",
    ]
    with report_path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for test_name, details in SECURITY_CASES.items():
            test_status = actual_results.get(test_name, "NOT RUN")
            actual = "REJECTED" if test_status == "PASS" else test_status
            writer.writerow(
                {
                    "test_id": test_name[5:7],
                    "test": test_name,
                    "expected_result": details["expected"],
                    "actual_result": actual,
                    "pass_fail": "PASS" if test_status == "PASS" else "FAIL",
                    "threat_model": details["threat_model"],
                    "explanation": details["explanation"],
                }
            )

    passed = sum(
        actual_results.get(test_name) == "PASS" for test_name in SECURITY_CASES
    )
    print(f"Recorded {len(SECURITY_CASES)} required scenarios at {report_path}")
    print(f"Pytest exit code: {completed.returncode}; required scenarios passed: {passed}")
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
