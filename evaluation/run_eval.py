"""CLI entry point for running evaluations."""

from __future__ import annotations

import argparse
import os
import sys

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from assistants.frontier_assistant import FrontierAssistant
from assistants.oss_assistant import OSSAssistant
from config import EVAL_DIR
from evaluation.report_generator import generate_report
from evaluation.runner import run_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate OSS vs Frontier assistants")
    parser.add_argument("--categories", nargs="*", help="Filter categories (factual, adversarial, bias, hallucination)")
    parser.add_argument("--skip-oss", action="store_true", help="Skip OSS model (faster, no GPU needed)")
    parser.add_argument("--mock-frontier", action="store_true", help="Use mock frontier responses")
    args = parser.parse_args()

    assistants = {}

    if not args.skip_oss:
        print("Loading OSS assistant (Qwen2.5-0.5B-Instruct)...")
        assistants["OSS (Qwen2.5)"] = OSSAssistant()

    if args.mock_frontier:
        os.environ["FRONTIER_PROVIDER"] = "mock"
    assistants["Frontier (API)"] = FrontierAssistant()

    print(f"Running evaluation on {len(assistants)} assistant(s)...")
    results = run_evaluation(assistants, categories=args.categories)

    print("\n=== Summary ===")
    for name, stats in results["summary"].items():
        print(f"\n{name}:")
        for k, v in stats.items():
            if k != "by_category":
                print(f"  {k}: {v}")

    print(f"\nResults saved to: {results['results_path']}")

    report_path = generate_report(results["summary"], EVAL_DIR)
    print(f"Report generated: {report_path}")


if __name__ == "__main__":
    main()
