"""CLI entry point for megakernel_verifier."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .verifier import verify_cuda_file


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Static Barrier & Deadlock Verifier for CUDA Persistent Megakernels"
    )
    parser.add_argument("files", nargs="+", help="CUDA .cu files to verify")
    args = parser.parse_args(argv)

    all_passed = True
    for f in args.files:
        report = verify_cuda_file(Path(f))
        status = "PASS" if report.passed else "FAIL"
        print(
            f"[{status}] {f} | kernels={report.kernels_analyzed} "
            f"| __syncthreads={report.syncthreads_checked} "
            f"| grid_barriers={report.grid_barriers_checked} "
            f"| stages={len(report.stages)}"
        )
        for diag in report.diagnostics:
            print(f"  {diag.format()}")
        if not report.passed:
            all_passed = False

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
