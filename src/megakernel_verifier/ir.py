"""Intermediate Representation (IR) for CUDA barrier & task-graph verification."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Uniformity(Enum):
    """Abstract uniformity domain for CUDA expressions and control flow."""

    UNIFORM = 0          # Identical across all threads and all CTAs
    BLOCK_UNIFORM = 1    # Identical across all threads in a CTA, varies across CTAs (e.g. blockIdx.x)
    THREAD_VARYING = 2   # Varies across threads within a CTA (e.g. threadIdx.x, lane, warp_id)

    @staticmethod
    def join(a: "Uniformity", b: "Uniformity") -> "Uniformity":
        return a if a.value >= b.value else b


@dataclass
class Stmt:
    line: int


@dataclass
class BlockStmt(Stmt):
    stmts: list[Stmt] = field(default_factory=list)


@dataclass
class IfStmt(Stmt):
    cond_expr: str
    cond_uniformity: Uniformity
    is_single_thread_guard: bool  # True for e.g. threadIdx.x == 0 or tid == 0
    then_body: list[Stmt] = field(default_factory=list)
    else_body: list[Stmt] = field(default_factory=list)


@dataclass
class LoopStmt(Stmt):
    kind: str  # "for" | "while" | "do_while"
    cond_expr: str
    cond_uniformity: Uniformity
    init_expr: str = ""
    step_expr: str = ""
    body: list[Stmt] = field(default_factory=list)


@dataclass
class SyncThreadsStmt(Stmt):
    pass


@dataclass
class ThreadFenceStmt(Stmt):
    kind: str = "__threadfence"


@dataclass
class AtomicAddStmt(Stmt):
    target_expr: str
    delta_expr: str
    raw_expr: str


@dataclass
class SpinWaitStmt(Stmt):
    counter_expr: str
    target_expr: str
    raw_cond: str


@dataclass
class BarrierCallStmt(Stmt):
    callee: str
    args: list[str]


@dataclass
class AssignStmt(Stmt):
    lhs: str
    rhs: str
    is_shared: bool = False
    is_decl: bool = False


@dataclass
class ControlJumpStmt(Stmt):
    kind: str  # "break" | "continue" | "return"


@dataclass
class FunctionIR:
    name: str
    qualifier: str  # "__global__" | "__device__"
    file: str
    line: int
    params: list[str]
    body: list[Stmt]
    var_uniformity: dict[str, Uniformity] = field(default_factory=dict)
    shared_vars: set[str] = field(default_factory=set)


@dataclass
class TaskGraphStage:
    stage_id: int
    kernel: str
    barrier_line: int
    barrier_kind: str  # "grid_barrier" | "inline_grid_barrier"
    in_loop: bool
    loop_depth: int
    expected_arrivals_per_cta: int = 1


@dataclass
class Diagnostic:
    severity: str  # "ERROR" | "WARNING"
    rule_id: str
    file: str
    line: int
    kernel: str
    message: str
    evidence: str = ""

    def format(self) -> str:
        ev = f" [{self.evidence}]" if self.evidence else ""
        return f"{self.severity} {self.rule_id} {self.file}:{self.line} ({self.kernel}): {self.message}{ev}"


@dataclass
class VerificationReport:
    file: str
    passed: bool
    kernels_analyzed: list[str]
    device_helpers_analyzed: list[str]
    syncthreads_checked: int
    grid_barriers_checked: int
    stages: list[TaskGraphStage]
    diagnostics: list[Diagnostic]

    @property
    def errors(self) -> list[Diagnostic]:
        return [d for d in self.diagnostics if d.severity == "ERROR"]

    @property
    def rule_ids(self) -> set[str]:
        return {d.rule_id for d in self.errors}
