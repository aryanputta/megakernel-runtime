"""Static Barrier & Deadlock Verifier for Persistent CUDA Megakernels.

Performs abstract-interpretation and explicit-state verification over real CUDA
C++ (.cu/.cuh) source:
  1. Uniform CTA barrier reachability (no divergent __syncthreads() in thread-varying branches/loops)
  2. Inter-CTA arrival-count balance (exact 1 arrival per CTA, no block-divergent guards, no double arrival)
  3. Monotonic stage-counter progress (no wraparound / stale-target deadlock or premature pass in loops)
  4. Release-acquire memory ordering (__threadfence() before inter-CTA atomic arrival)
  5. Explicit-state task-graph model checking across K symbolic CTAs x L layers
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .cuda_parser import parse_cuda_file
from .ir import (
    AssignStmt,
    AtomicAddStmt,
    BarrierCallStmt,
    BlockStmt,
    ControlJumpStmt,
    Diagnostic,
    FunctionIR,
    IfStmt,
    LoopStmt,
    SpinWaitStmt,
    Stmt,
    SyncThreadsStmt,
    TaskGraphStage,
    ThreadFenceStmt,
    Uniformity,
    VerificationReport,
)


@dataclass
class _DeviceBarrierSummary:
    name: str
    has_syncthreads: bool
    is_grid_barrier: bool
    arrivals_per_cta: int
    has_release_fence: bool
    has_acquire_fence: bool
    advances_stage_target: bool


def _collect_flat_stmts(stmts: list[Stmt]) -> list[Stmt]:
    out: list[Stmt] = []
    for s in stmts:
        out.append(s)
        if isinstance(s, BlockStmt):
            out.extend(_collect_flat_stmts(s.stmts))
        elif isinstance(s, IfStmt):
            out.extend(_collect_flat_stmts(s.then_body))
            out.extend(_collect_flat_stmts(s.else_body))
        elif isinstance(s, LoopStmt):
            out.extend(_collect_flat_stmts(s.body))
    return out


def _is_barrier_counter_name(expr: str) -> bool:
    low = expr.lower()
    return any(k in low for k in ("barrier", "arrive", "sync", "flag", "counter", "done", "sense"))


def _summarize_device_helper(fn: FunctionIR) -> _DeviceBarrierSummary:
    flat = _collect_flat_stmts(fn.body)
    has_sync = any(isinstance(s, SyncThreadsStmt) for s in flat)
    spin_waits = [s for s in flat if isinstance(s, SpinWaitStmt)]
    atomic_arrivals = [
        s for s in flat
        if isinstance(s, AtomicAddStmt)
        and s.delta_expr.strip() != "0"
        and _is_barrier_counter_name(s.target_expr)
    ]
    is_grid = bool(spin_waits and atomic_arrivals)

    has_release = False
    has_acquire = False
    if is_grid:
        first_atomic_line = atomic_arrivals[0].line
        first_spin_line = spin_waits[0].line
        fences = [s for s in flat if isinstance(s, ThreadFenceStmt) and s.kind in ("__threadfence", "__threadfence_system")]
        has_release = any(f.line < first_atomic_line for f in fences)
        has_acquire = any(f.line > first_spin_line for f in fences)

    advances = False
    for s in flat:
        if isinstance(s, AssignStmt):
            if ("target" in s.lhs.lower() or "stage" in s.lhs.lower() or "sense" in s.lhs.lower()) and (
                "+" in s.rhs or "next" in s.rhs.lower() or "^" in s.rhs or "!" in s.rhs
            ):
                advances = True
        if isinstance(s, SpinWaitStmt):
            if "next" in s.target_expr.lower() or "+" in s.target_expr:
                advances = True

    return _DeviceBarrierSummary(
        name=fn.name,
        has_syncthreads=has_sync,
        is_grid_barrier=is_grid,
        arrivals_per_cta=len(atomic_arrivals),
        has_release_fence=has_release,
        has_acquire_fence=has_acquire,
        advances_stage_target=advances,
    )


def verify_cuda_file(path: str | Path) -> VerificationReport:
    """Parse and statically verify a CUDA .cu file and its local headers."""
    file_path = Path(path).resolve()
    functions = parse_cuda_file(file_path, resolve_local_includes=True)

    device_fns = [f for f in functions if f.qualifier == "__device__"]
    global_fns = [f for f in functions if f.qualifier == "__global__"]

    helper_summaries: dict[str, _DeviceBarrierSummary] = {}
    for df in device_fns:
        helper_summaries[df.name] = _summarize_device_helper(df)

    diagnostics: list[Diagnostic] = []
    stages: list[TaskGraphStage] = []
    sync_count = 0
    grid_barrier_count = 0

    for df in device_fns:
        summ = helper_summaries[df.name]
        if summ.has_syncthreads or summ.is_grid_barrier:
            sc, gbc = _verify_function(df, helper_summaries, diagnostics, stages, is_helper=True)
            sync_count += sc
            grid_barrier_count += gbc

    for gf in global_fns:
        sc, gbc = _verify_function(gf, helper_summaries, diagnostics, stages, is_helper=False)
        sync_count += sc
        grid_barrier_count += gbc

    if stages:
        _explicit_state_check_task_graph(stages, diagnostics, str(file_path))

    passed = not any(d.severity == "ERROR" for d in diagnostics)
    return VerificationReport(
        file=str(file_path),
        passed=passed,
        kernels_analyzed=[g.name for g in global_fns],
        device_helpers_analyzed=[d.name for d in device_fns],
        syncthreads_checked=sync_count,
        grid_barriers_checked=grid_barrier_count,
        stages=stages,
        diagnostics=diagnostics,
    )


def _verify_function(
    fn: FunctionIR,
    helpers: dict[str, _DeviceBarrierSummary],
    diagnostics: list[Diagnostic],
    stages: list[TaskGraphStage],
    is_helper: bool,
) -> tuple[int, int]:
    sync_checked = 0
    grid_checked = 0

    def walk(
        stmts: list[Stmt],
        thread_branch_ctx: Optional[IfStmt],
        block_branch_ctx: Optional[IfStmt],
        thread_loop_ctx: Optional[LoopStmt],
        block_loop_ctx: Optional[LoopStmt],
        loop_depth: int,
    ) -> None:
        nonlocal sync_checked, grid_checked

        seen_fence_before_atomic = False
        pending_arrivals: list[AtomicAddStmt] = []
        thread_divergent_exit_line: Optional[int] = None
        block_divergent_exit_line: Optional[int] = None

        for st in stmts:
            if isinstance(st, ControlJumpStmt):
                if st.kind in ("return", "break"):
                    if thread_branch_ctx is not None:
                        thread_divergent_exit_line = st.line
                    elif block_branch_ctx is not None:
                        block_divergent_exit_line = st.line
                continue

            if isinstance(st, ThreadFenceStmt):
                if st.kind in ("__threadfence", "__threadfence_system"):
                    seen_fence_before_atomic = True
                continue

            if isinstance(st, SyncThreadsStmt):
                sync_checked += 1
                if thread_branch_ctx is not None:
                    diagnostics.append(
                        Diagnostic(
                            severity="ERROR",
                            rule_id="CTA_DIVERGENT_SYNCTHREADS",
                            file=fn.file,
                            line=st.line,
                            kernel=fn.name,
                            message="__syncthreads() called inside thread-divergent branch (CTA deadlock)",
                            evidence=f"if ({thread_branch_ctx.cond_expr}) at line {thread_branch_ctx.line}",
                        )
                    )
                if thread_loop_ctx is not None:
                    diagnostics.append(
                        Diagnostic(
                            severity="ERROR",
                            rule_id="CTA_DIVERGENT_LOOP_BARRIER",
                            file=fn.file,
                            line=st.line,
                            kernel=fn.name,
                            message="__syncthreads() inside loop with thread-varying trip count (CTA deadlock)",
                            evidence=f"{thread_loop_ctx.kind} ({thread_loop_ctx.cond_expr}) at line {thread_loop_ctx.line}",
                        )
                    )
                if thread_divergent_exit_line is not None:
                    diagnostics.append(
                        Diagnostic(
                            severity="ERROR",
                            rule_id="CTA_EARLY_EXIT_BEFORE_BARRIER",
                            file=fn.file,
                            line=st.line,
                            kernel=fn.name,
                            message="__syncthreads() reached after thread-divergent early exit",
                            evidence=f"divergent exit at line {thread_divergent_exit_line}",
                        )
                    )
                continue

            if isinstance(st, BarrierCallStmt):
                summ = helpers.get(st.callee)
                if summ is None:
                    continue
                if summ.has_syncthreads:
                    sync_checked += 1
                    if thread_branch_ctx is not None:
                        diagnostics.append(
                            Diagnostic(
                                severity="ERROR",
                                rule_id="CTA_DIVERGENT_SYNCTHREADS",
                                file=fn.file,
                                line=st.line,
                                kernel=fn.name,
                                message=f"Barrier helper '{st.callee}' contains __syncthreads() inside thread-divergent branch",
                                evidence=f"if ({thread_branch_ctx.cond_expr}) at line {thread_branch_ctx.line}",
                            )
                        )
                    if thread_loop_ctx is not None:
                        diagnostics.append(
                            Diagnostic(
                                severity="ERROR",
                                rule_id="CTA_DIVERGENT_LOOP_BARRIER",
                                file=fn.file,
                                line=st.line,
                                kernel=fn.name,
                                message=f"Barrier helper '{st.callee}' called inside thread-varying loop",
                                evidence=f"{thread_loop_ctx.kind} ({thread_loop_ctx.cond_expr}) at line {thread_loop_ctx.line}",
                            )
                        )
                if summ.is_grid_barrier:
                    grid_checked += 1
                    if block_branch_ctx is not None:
                        diagnostics.append(
                            Diagnostic(
                                severity="ERROR",
                                rule_id="GRID_BARRIER_UNDERFLOW",
                                file=fn.file,
                                line=st.line,
                                kernel=fn.name,
                                message=f"Grid barrier '{st.callee}' called inside block-divergent branch (arrival underflow deadlock)",
                                evidence=f"if ({block_branch_ctx.cond_expr}) at line {block_branch_ctx.line}",
                            )
                        )
                    if block_loop_ctx is not None:
                        diagnostics.append(
                            Diagnostic(
                                severity="ERROR",
                                rule_id="GRID_BARRIER_UNDERFLOW",
                                file=fn.file,
                                line=st.line,
                                kernel=fn.name,
                                message=f"Grid barrier '{st.callee}' called inside block-varying loop (uneven CTA arrivals)",
                                evidence=f"{block_loop_ctx.kind} ({block_loop_ctx.cond_expr}) at line {block_loop_ctx.line}",
                            )
                        )
                    if block_divergent_exit_line is not None:
                        diagnostics.append(
                            Diagnostic(
                                severity="ERROR",
                                rule_id="GRID_BARRIER_UNDERFLOW",
                                file=fn.file,
                                line=st.line,
                                kernel=fn.name,
                                message=f"Grid barrier '{st.callee}' reached after block-divergent early return",
                                evidence=f"exit at line {block_divergent_exit_line}",
                            )
                        )
                    if not summ.has_release_fence:
                        diagnostics.append(
                            Diagnostic(
                                severity="ERROR",
                                rule_id="GRID_BARRIER_MISSING_RELEASE_FENCE",
                                file=fn.file,
                                line=st.line,
                                kernel=fn.name,
                                message=f"Grid barrier '{st.callee}' lacks __threadfence() before atomic arrival",
                            )
                        )
                    if loop_depth > 0 and not summ.advances_stage_target:
                        diagnostics.append(
                            Diagnostic(
                                severity="ERROR",
                                rule_id="GRID_BARRIER_NON_MONOTONIC_TARGET",
                                file=fn.file,
                                line=st.line,
                                kernel=fn.name,
                                message=f"Grid barrier '{st.callee}' inside loop does not advance monotonic stage target",
                            )
                        )
                    if not is_helper:
                        stages.append(
                            TaskGraphStage(
                                stage_id=len(stages),
                                kernel=fn.name,
                                barrier_line=st.line,
                                barrier_kind="grid_barrier",
                                in_loop=loop_depth > 0,
                                loop_depth=loop_depth,
                                expected_arrivals_per_cta=summ.arrivals_per_cta,
                            )
                        )
                continue

            if isinstance(st, AtomicAddStmt):
                if st.delta_expr.strip() != "0" and _is_barrier_counter_name(st.target_expr):
                    pending_arrivals.append(st)
                    if thread_branch_ctx is None or not thread_branch_ctx.is_single_thread_guard:
                        diagnostics.append(
                            Diagnostic(
                                severity="ERROR",
                                rule_id="GRID_BARRIER_OVERFLOW",
                                file=fn.file,
                                line=st.line,
                                kernel=fn.name,
                                message="Inter-CTA barrier atomicAdd is not guarded by a single-thread predicate (threadIdx.x == 0); arrival count overflows by blockDim.x",
                                evidence=st.raw_expr,
                            )
                        )
                    if block_branch_ctx is not None:
                        diagnostics.append(
                            Diagnostic(
                                severity="ERROR",
                                rule_id="GRID_BARRIER_UNDERFLOW",
                                file=fn.file,
                                line=st.line,
                                kernel=fn.name,
                                message="Inter-CTA barrier atomicAdd inside block-divergent branch (arrival underflow deadlock)",
                                evidence=f"if ({block_branch_ctx.cond_expr}) at line {block_branch_ctx.line}",
                            )
                        )
                    if not seen_fence_before_atomic:
                        diagnostics.append(
                            Diagnostic(
                                severity="ERROR",
                                rule_id="GRID_BARRIER_MISSING_RELEASE_FENCE",
                                file=fn.file,
                                line=st.line,
                                kernel=fn.name,
                                message="Inter-CTA barrier atomicAdd without preceding __threadfence() release barrier",
                                evidence=st.raw_expr,
                            )
                        )
                continue

            if isinstance(st, SpinWaitStmt):
                grid_checked += 1
                if len(pending_arrivals) > 1:
                    diagnostics.append(
                        Diagnostic(
                            severity="ERROR",
                            rule_id="GRID_BARRIER_OVERFLOW",
                            file=fn.file,
                            line=st.line,
                            kernel=fn.name,
                            message=f"Duplicate inter-CTA barrier arrivals ({len(pending_arrivals)} atomicAdds) before spin-wait -> premature barrier release",
                            evidence=f"arrivals at lines {[a.line for a in pending_arrivals]}",
                        )
                    )
                elif len(pending_arrivals) == 0 and not is_helper:
                    diagnostics.append(
                        Diagnostic(
                            severity="ERROR",
                            rule_id="GRID_BARRIER_UNDERFLOW",
                            file=fn.file,
                            line=st.line,
                            kernel=fn.name,
                            message="Inter-CTA barrier spin-wait without matching atomicAdd arrival in this block",
                            evidence=st.raw_cond,
                        )
                    )

                if block_branch_ctx is not None:
                    diagnostics.append(
                        Diagnostic(
                            severity="ERROR",
                            rule_id="GRID_BARRIER_UNDERFLOW",
                            file=fn.file,
                            line=st.line,
                            kernel=fn.name,
                            message="Inter-CTA spin-wait inside block-divergent branch (deadlock)",
                            evidence=f"if ({block_branch_ctx.cond_expr}) at line {block_branch_ctx.line}",
                        )
                    )

                if loop_depth > 0:
                    target_e = st.target_expr.strip()
                    # A loop-invariant target like gridDim.x or num_blocks without an advancing
                    # stage/phase/target variable fails on iteration 2!
                    looks_static = bool(
                        re.fullmatch(r"(?:gridDim\.x|num_blocks|\d+)", target_e)
                    )
                    if looks_static:
                        diagnostics.append(
                            Diagnostic(
                                severity="ERROR",
                                rule_id="GRID_BARRIER_NON_MONOTONIC_TARGET",
                                file=fn.file,
                                line=st.line,
                                kernel=fn.name,
                                message=f"Loop spin-wait uses non-monotonic static target '{target_e}'; iteration >= 2 will pass immediately without waiting",
                                evidence=st.raw_cond,
                            )
                        )

                if not is_helper:
                    stages.append(
                        TaskGraphStage(
                            stage_id=len(stages),
                            kernel=fn.name,
                            barrier_line=st.line,
                            barrier_kind="inline_grid_barrier",
                            in_loop=loop_depth > 0,
                            loop_depth=loop_depth,
                            expected_arrivals_per_cta=max(1, len(pending_arrivals)),
                        )
                    )
                pending_arrivals = []
                seen_fence_before_atomic = False
                continue

            if isinstance(st, BlockStmt):
                walk(
                    st.stmts,
                    thread_branch_ctx,
                    block_branch_ctx,
                    thread_loop_ctx,
                    block_loop_ctx,
                    loop_depth,
                )
            elif isinstance(st, IfStmt):
                new_t_ctx = thread_branch_ctx
                new_b_ctx = block_branch_ctx
                if st.cond_uniformity == Uniformity.THREAD_VARYING:
                    new_t_ctx = st
                elif st.cond_uniformity == Uniformity.BLOCK_UNIFORM:
                    new_b_ctx = st

                walk(st.then_body, new_t_ctx, new_b_ctx, thread_loop_ctx, block_loop_ctx, loop_depth)
                if st.else_body:
                    walk(st.else_body, new_t_ctx, new_b_ctx, thread_loop_ctx, block_loop_ctx, loop_depth)

                # Propagate block-divergent early return (e.g., if (bid >= N) return;)
                if st.cond_uniformity == Uniformity.BLOCK_UNIFORM and not st.else_body:
                    if any(isinstance(x, ControlJumpStmt) and x.kind == "return" for x in st.then_body):
                        block_divergent_exit_line = st.line
                if st.cond_uniformity == Uniformity.THREAD_VARYING and not st.else_body:
                    if any(isinstance(x, ControlJumpStmt) and x.kind == "return" for x in st.then_body):
                        thread_divergent_exit_line = st.line

            elif isinstance(st, LoopStmt):
                new_t_loop = thread_loop_ctx
                new_b_loop = block_loop_ctx
                if st.cond_uniformity == Uniformity.THREAD_VARYING:
                    new_t_loop = st
                elif st.cond_uniformity == Uniformity.BLOCK_UNIFORM:
                    new_b_loop = st
                walk(
                    st.body,
                    thread_branch_ctx,
                    block_branch_ctx,
                    new_t_loop,
                    new_b_loop,
                    loop_depth + 1,
                )

    walk(fn.body, None, None, None, None, 0)
    return sync_checked, grid_checked


def _explicit_state_check_task_graph(
    stages: list[TaskGraphStage],
    diagnostics: list[Diagnostic],
    filename: str,
    num_ctas: int = 4,
    num_iters: int = 2,
) -> None:
    """Explicit-state model checker over K CTAs x L iterations of the extracted stage graph."""
    counter = 0
    stage_target = 0
    for _it in range(num_iters):
        for stg in stages:
            next_target = stage_target + num_ctas
            for _cta in range(num_ctas):
                counter += stg.expected_arrivals_per_cta
            if counter < next_target:
                diagnostics.append(
                    Diagnostic(
                        severity="ERROR",
                        rule_id="TASK_GRAPH_DEADLOCK",
                        file=filename,
                        line=stg.barrier_line,
                        kernel=stg.kernel,
                        message=f"Explicit-state deadlock at stage {stg.stage_id}: counter={counter} < target={next_target}",
                    )
                )
                return
            if counter > next_target:
                diagnostics.append(
                    Diagnostic(
                        severity="ERROR",
                        rule_id="TASK_GRAPH_ARRIVAL_OVERFLOW",
                        file=filename,
                        line=stg.barrier_line,
                        kernel=stg.kernel,
                        message=f"Explicit-state arrival overflow at stage {stg.stage_id}: counter={counter} > target={next_target}",
                    )
                )
                return
            stage_target = next_target
