"""Tests for the static CUDA barrier & deadlock verifier."""

from pathlib import Path
import pytest

from megakernel_verifier import verify_cuda_file

ROOT = Path(__file__).resolve().parents[1]
CSRC = ROOT / "csrc"
BUGGY = ROOT / "tests" / "buggy_kernels"


def test_real_megakernel_passes_verification():
    report = verify_cuda_file(CSRC / "megakernel.cu")
    assert report.passed, f"Expected megakernel.cu to pass, got: {[d.format() for d in report.errors]}"
    assert "megakernel_decode_kernel" in report.kernels_analyzed
    assert "grid_barrier_sync" in report.device_helpers_analyzed
    assert report.grid_barriers_checked >= 7
    assert len(report.stages) == 7  # 7 stages per transformer layer
    assert report.syncthreads_checked >= 10


def test_baseline_kernels_pass_verification():
    report = verify_cuda_file(CSRC / "baseline_kernels.cu")
    assert report.passed, f"Expected baseline_kernels.cu to pass, got: {[d.format() for d in report.errors]}"
    assert "base_rmsnorm_kernel" in report.kernels_analyzed
    assert "base_attention_kernel" in report.kernels_analyzed


@pytest.mark.parametrize(
    "filename,expected_rule",
    [
        ("01_divergent_syncthreads.cu", "CTA_DIVERGENT_SYNCTHREADS"),
        ("02_barrier_arrival_underflow.cu", "GRID_BARRIER_UNDERFLOW"),
        ("03_barrier_arrival_overflow.cu", "GRID_BARRIER_OVERFLOW"),
        ("04_missing_sense_advance.cu", "GRID_BARRIER_NON_MONOTONIC_TARGET"),
        ("05_loop_divergent_barrier.cu", "CTA_DIVERGENT_LOOP_BARRIER"),
        ("06_missing_mem_fence.cu", "GRID_BARRIER_MISSING_RELEASE_FENCE"),
    ],
)
def test_buggy_kernels_caught(filename: str, expected_rule: str):
    report = verify_cuda_file(BUGGY / filename)
    assert not report.passed, f"Expected {filename} to FAIL verification"
    assert expected_rule in report.rule_ids, (
        f"Expected rule {expected_rule} for {filename}, got {report.rule_ids}"
    )


def test_precision_and_recall_100_percent():
    clean_files = [CSRC / "megakernel.cu", CSRC / "baseline_kernels.cu"]
    buggy_files = sorted(BUGGY.glob("*.cu"))
    assert len(buggy_files) == 6

    tp = fp = tn = fn = 0
    for f in clean_files:
        r = verify_cuda_file(f)
        if r.passed:
            tn += 1
        else:
            fp += 1
    for f in buggy_files:
        r = verify_cuda_file(f)
        if not r.passed:
            tp += 1
        else:
            fn += 1

    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    assert precision == 1.0
    assert recall == 1.0
