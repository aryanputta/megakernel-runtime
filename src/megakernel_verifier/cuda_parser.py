"""Recursive-descent CUDA C++ (.cu/.cuh) parser for barrier & synchronization analysis."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .ir import (
    AssignStmt,
    AtomicAddStmt,
    BarrierCallStmt,
    BlockStmt,
    ControlJumpStmt,
    FunctionIR,
    IfStmt,
    LoopStmt,
    SpinWaitStmt,
    Stmt,
    SyncThreadsStmt,
    ThreadFenceStmt,
    Uniformity,
)


@dataclass
class Token:
    kind: str  # IDENT, NUMBER, OP, PUNCT, STRING
    text: str
    line: int


_TOKEN_RE = re.compile(
    r"""
    (?P<STRING>"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')
    |(?P<IDENT>[A-Za-z_][A-Za-z0-9_]*)
    |(?P<NUMBER>0x[0-9A-Fa-f]+|\d+(?:\.\d*)?(?:[eE][+-]?\d+)?[fFuUlL]*)
    |(?P<OP><<=|>>=|<=|>=|==|!=|&&|\|\||->|::|\+\+|--|\+=|-=|\*=|/=|<<|>>|[+\-*/%&|^~!<>=?:])
    |(?P<PUNCT>[(){}\[\];,.])
    |(?P<WS>\s+)
    """,
    re.VERBOSE,
)

_SINGLE_THREAD_PATTERNS = [
    re.compile(r"^\s*(?:threadIdx\.x|tid)\s*==\s*0\s*$"),
    re.compile(r"^\s*0\s*==\s*(?:threadIdx\.x|tid)\s*$"),
    re.compile(r"^\s*(?:threadIdx\.x|tid)\s*==\s*0\s*&&\s*threadIdx\.y\s*==\s*0"),
]


def strip_comments_preserve_lines(source: str) -> str:
    """Remove // and /* */ comments while preserving exact line numbers."""
    out: list[str] = []
    i = 0
    n = len(source)
    in_str: Optional[str] = None
    while i < n:
        ch = source[i]
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(source[i + 1])
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
        elif ch in ('"', "'"):
            in_str = ch
            out.append(ch)
            i += 1
        elif ch == "/" and i + 1 < n and source[i + 1] == "/":
            while i < n and source[i] != "\n":
                i += 1
        elif ch == "/" and i + 1 < n and source[i + 1] == "*":
            i += 2
            while i + 1 < n and not (source[i] == "*" and source[i + 1] == "/"):
                if source[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def tokenize(source: str) -> list[Token]:
    clean = strip_comments_preserve_lines(source)
    tokens: list[Token] = []
    line = 1
    pos = 0
    n = len(clean)
    while pos < n:
        if clean[pos] == "#":
            while pos < n and clean[pos] != "\n":
                pos += 1
            continue
        m = _TOKEN_RE.match(clean, pos)
        if not m:
            if clean[pos] == "\n":
                line += 1
            pos += 1
            continue
        kind = m.lastgroup
        text = m.group(0)
        if kind == "WS":
            line += text.count("\n")
        else:
            tokens.append(Token(kind=kind or "PUNCT", text=text, line=line))
            line += text.count("\n")
        pos = m.end()
    return tokens


def classify_expr_uniformity(
    expr: str,
    var_uniformity: dict[str, Uniformity],
    shared_vars: set[str],
) -> Uniformity:
    """Abstract-interpret an expression's uniformity across threads and CTAs."""
    if not expr.strip():
        return Uniformity.UNIFORM

    if re.search(r"\bthreadIdx\b", expr):
        return Uniformity.THREAD_VARYING

    u = Uniformity.UNIFORM
    if re.search(r"\bblockIdx\b", expr):
        u = Uniformity.join(u, Uniformity.BLOCK_UNIFORM)

    for ident in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", expr):
        if ident in shared_vars:
            u = Uniformity.join(u, Uniformity.BLOCK_UNIFORM)
        elif ident in var_uniformity:
            u = Uniformity.join(u, var_uniformity[ident])
    return u


def is_single_thread_guard(cond_expr: str) -> bool:
    for pat in _SINGLE_THREAD_PATTERNS:
        if pat.match(cond_expr):
            return True
    return False


class _CudaParser:
    def __init__(self, tokens: list[Token], filename: str) -> None:
        self.tokens = tokens
        self.filename = filename
        self.i = 0
        self.n = len(tokens)

    def peek(self, offset: int = 0) -> Optional[Token]:
        idx = self.i + offset
        return self.tokens[idx] if 0 <= idx < self.n else None

    def advance(self) -> Token:
        tok = self.tokens[self.i]
        self.i += 1
        return tok

    def match(self, text: str) -> bool:
        tok = self.peek()
        if tok and tok.text == text:
            self.i += 1
            return True
        return False

    def read_balanced(self, open_ch: str, close_ch: str) -> tuple[str, int]:
        start = self.advance()
        assert start.text == open_ch
        depth = 1
        parts: list[str] = []
        while self.i < self.n and depth > 0:
            tok = self.advance()
            if tok.text == open_ch:
                depth += 1
                parts.append(tok.text)
            elif tok.text == close_ch:
                depth -= 1
                if depth > 0:
                    parts.append(tok.text)
            else:
                parts.append(tok.text)
        return _join_tokens(parts), start.line

    def parse_functions(self) -> list[FunctionIR]:
        funcs: list[FunctionIR] = []
        while self.i < self.n:
            tok = self.peek()
            if tok and tok.text in ("__global__", "__device__"):
                fn = self._try_parse_function()
                if fn is not None:
                    funcs.append(fn)
                    continue
            self.i += 1
        return funcs

    def _try_parse_function(self) -> Optional[FunctionIR]:
        qual_tok = self.advance()
        qualifier = qual_tok.text
        start_line = qual_tok.line

        header_tokens: list[Token] = []
        while self.i < self.n:
            tok = self.peek()
            assert tok is not None
            if tok.text == "(":
                break
            if tok.text in (";", "{"):
                return None
            header_tokens.append(self.advance())

        if not header_tokens or self.peek() is None or self.peek().text != "(":
            return None

        fn_name = header_tokens[-1].text
        params_str, _ = self.read_balanced("(", ")")

        while self.i < self.n:
            tok = self.peek()
            assert tok is not None
            if tok.text == "{":
                break
            if tok.text == ";":
                self.advance()
                return None
            self.advance()

        if self.peek() is None or self.peek().text != "{":
            return None

        params = [p.strip() for p in params_str.split(",") if p.strip()]
        var_u: dict[str, Uniformity] = {}
        shared_vars: set[str] = set()
        for p in params:
            idents = re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", p)
            if idents:
                var_u[idents[-1]] = Uniformity.UNIFORM

        body = self._parse_block_stmts(var_u, shared_vars)
        return FunctionIR(
            name=fn_name,
            qualifier=qualifier,
            file=self.filename,
            line=start_line,
            params=params,
            body=body,
            var_uniformity=var_u,
            shared_vars=shared_vars,
        )

    def _parse_block_stmts(
        self,
        var_u: dict[str, Uniformity],
        shared_vars: set[str],
    ) -> list[Stmt]:
        stmts: list[Stmt] = []
        if not self.match("{"):
            st = self._parse_stmt(var_u, shared_vars)
            if st is not None:
                stmts.append(st)
            return stmts

        while self.i < self.n:
            tok = self.peek()
            assert tok is not None
            if tok.text == "}":
                self.advance()
                break
            st = self._parse_stmt(var_u, shared_vars)
            if st is not None:
                stmts.append(st)
        return stmts

    def _parse_stmt(
        self,
        var_u: dict[str, Uniformity],
        shared_vars: set[str],
    ) -> Optional[Stmt]:
        tok = self.peek()
        if tok is None:
            return None
        if tok.text == ";":
            self.advance()
            return None
        if tok.text == "{":
            line = tok.line
            inner = self._parse_block_stmts(var_u, shared_vars)
            return BlockStmt(line=line, stmts=inner)
        if tok.text == "if":
            return self._parse_if(var_u, shared_vars)
        if tok.text == "for":
            return self._parse_for(var_u, shared_vars)
        if tok.text == "while":
            return self._parse_while(var_u, shared_vars)
        if tok.text == "do":
            return self._parse_do_while(var_u, shared_vars)
        if tok.text in ("break", "continue", "return"):
            kw = self.advance()
            while self.i < self.n and self.peek().text != ";":
                self.advance()
            self.match(";")
            return ControlJumpStmt(line=kw.line, kind=kw.text)

        return self._parse_simple_stmt(var_u, shared_vars)

    def _parse_if(
        self,
        var_u: dict[str, Uniformity],
        shared_vars: set[str],
    ) -> IfStmt:
        if_tok = self.advance()
        cond_expr, _ = self.read_balanced("(", ")")
        cond_u = classify_expr_uniformity(cond_expr, var_u, shared_vars)
        single_t = is_single_thread_guard(cond_expr)
        then_body = self._parse_block_stmts(var_u, shared_vars)
        else_body: list[Stmt] = []
        if self.peek() and self.peek().text == "else":
            self.advance()
            else_body = self._parse_block_stmts(var_u, shared_vars)
        return IfStmt(
            line=if_tok.line,
            cond_expr=cond_expr,
            cond_uniformity=cond_u,
            is_single_thread_guard=single_t,
            then_body=then_body,
            else_body=else_body,
        )

    def _parse_for(
        self,
        var_u: dict[str, Uniformity],
        shared_vars: set[str],
    ) -> LoopStmt:
        for_tok = self.advance()
        header, _ = self.read_balanced("(", ")")
        parts = header.split(";")
        init_expr = parts[0].strip() if len(parts) > 0 else ""
        cond_expr = parts[1].strip() if len(parts) > 1 else ""
        step_expr = parts[2].strip() if len(parts) > 2 else ""

        self._record_decl_or_assign(init_expr, var_u, shared_vars)
        cond_u = Uniformity.join(
            classify_expr_uniformity(init_expr, var_u, shared_vars),
            classify_expr_uniformity(cond_expr, var_u, shared_vars),
        )
        cond_u = Uniformity.join(cond_u, classify_expr_uniformity(step_expr, var_u, shared_vars))

        body = self._parse_block_stmts(var_u, shared_vars)
        return LoopStmt(
            line=for_tok.line,
            kind="for",
            cond_expr=cond_expr,
            cond_uniformity=cond_u,
            init_expr=init_expr,
            step_expr=step_expr,
            body=body,
        )

    def _parse_while(
        self,
        var_u: dict[str, Uniformity],
        shared_vars: set[str],
    ) -> Stmt:
        w_tok = self.advance()
        cond_expr, _ = self.read_balanced("(", ")")
        cond_u = classify_expr_uniformity(cond_expr, var_u, shared_vars)
        body = self._parse_block_stmts(var_u, shared_vars)

        spin = _try_extract_spin_wait(cond_expr, body, w_tok.line)
        if spin is not None:
            return spin

        return LoopStmt(
            line=w_tok.line,
            kind="while",
            cond_expr=cond_expr,
            cond_uniformity=cond_u,
            body=body,
        )

    def _parse_do_while(
        self,
        var_u: dict[str, Uniformity],
        shared_vars: set[str],
    ) -> LoopStmt:
        d_tok = self.advance()
        body = self._parse_block_stmts(var_u, shared_vars)
        cond_expr = ""
        if self.peek() and self.peek().text == "while":
            self.advance()
            cond_expr, _ = self.read_balanced("(", ")")
        self.match(";")
        cond_u = classify_expr_uniformity(cond_expr, var_u, shared_vars)
        return LoopStmt(
            line=d_tok.line,
            kind="do_while",
            cond_expr=cond_expr,
            cond_uniformity=cond_u,
            body=body,
        )

    def _parse_simple_stmt(
        self,
        var_u: dict[str, Uniformity],
        shared_vars: set[str],
    ) -> Optional[Stmt]:
        start_line = self.tokens[self.i].line
        parts: list[str] = []
        paren_depth = 0
        while self.i < self.n:
            tok = self.peek()
            assert tok is not None
            if tok.text == ";" and paren_depth == 0:
                self.advance()
                break
            if tok.text == "}" and paren_depth == 0:
                break
            if tok.text == "(":
                paren_depth += 1
            elif tok.text == ")":
                paren_depth = max(0, paren_depth - 1)
            parts.append(self.advance().text)

        stmt_text = _join_tokens(parts).strip()
        if not stmt_text:
            return None

        if re.search(r"\b__syncthreads\s*\(", stmt_text):
            return SyncThreadsStmt(line=start_line)

        m_fence = re.search(r"\b(__threadfence(?:_system|_block)?)\s*\(", stmt_text)
        if m_fence:
            return ThreadFenceStmt(line=start_line, kind=m_fence.group(1))

        is_shared = "__shared__" in stmt_text
        self._record_decl_or_assign(stmt_text, var_u, shared_vars)

        m_atomic = re.search(r"\batomicAdd\s*\(([^,]+),\s*([^)]+)\)", stmt_text)
        if m_atomic:
            return AtomicAddStmt(
                line=start_line,
                target_expr=m_atomic.group(1).strip(),
                delta_expr=m_atomic.group(2).strip(),
                raw_expr=stmt_text,
            )

        m_call = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*\((.*)\)$", stmt_text)
        if m_call:
            callee = m_call.group(1)
            args = _split_args(m_call.group(2))
            return BarrierCallStmt(line=start_line, callee=callee, args=args)

        m_assign = re.match(r"^(.+?)(?<!=)=(?!=)(.+)$", stmt_text)
        if m_assign:
            return AssignStmt(
                line=start_line,
                lhs=m_assign.group(1).strip(),
                rhs=m_assign.group(2).strip(),
                is_shared=is_shared,
                is_decl=bool(re.match(r"^(?:const\s+|volatile\s+|__shared__\s+)*(?:int|float|size_t|unsigned|long|bool)\b", stmt_text)),
            )

        return None

    def _record_decl_or_assign(
        self,
        stmt_text: str,
        var_u: dict[str, Uniformity],
        shared_vars: set[str],
    ) -> None:
        if not stmt_text:
            return
        if "__shared__" in stmt_text:
            m_sh = re.search(r"__shared__\s+(?:[A-Za-z_][A-Za-z0-9_:\s\*]*?)\b([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[|=|$)", stmt_text)
            if m_sh:
                shared_vars.add(m_sh.group(1))
                var_u[m_sh.group(1)] = Uniformity.BLOCK_UNIFORM
            return

        m_eq = re.match(r"^(.+?)(?<![=!<>+\-*/])=(?!=)(.+)$", stmt_text)
        if not m_eq:
            return
        lhs = m_eq.group(1).strip()
        rhs = m_eq.group(2).strip()
        idents = re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", lhs)
        if not idents:
            return
        var_name = idents[-1]
        if var_name in shared_vars:
            return
        var_u[var_name] = classify_expr_uniformity(rhs, var_u, shared_vars)


def _try_extract_spin_wait(cond_expr: str, body: list[Stmt], line: int) -> Optional[SpinWaitStmt]:
    if body:
        non_trivial = [s for s in body if not isinstance(s, ThreadFenceStmt)]
        if non_trivial:
            return None
    m1 = re.search(r"atomicAdd\s*\(([^,]+),\s*0\s*\)\s*(?:<|!=)\s*(.+)", cond_expr)
    if m1:
        return SpinWaitStmt(
            line=line,
            counter_expr=m1.group(1).strip(),
            target_expr=m1.group(2).strip(),
            raw_cond=cond_expr,
        )
    m2 = re.search(r"(?:\*\s*)?([A-Za-z_][A-Za-z0-9_.\->\[\]]*)\s*(?:<|!=)\s*(.+)", cond_expr)
    if m2 and any(k in cond_expr.lower() for k in ("barrier", "flag", "counter", "arrive", "done", "sense")):
        return SpinWaitStmt(
            line=line,
            counter_expr=m2.group(1).strip(),
            target_expr=m2.group(2).strip(),
            raw_cond=cond_expr,
        )
    return None


def _join_tokens(parts: list[str]) -> str:
    out: list[str] = []
    for p in parts:
        if not out:
            out.append(p)
        elif p in (".", "->", "::", ",", ";", ")", "]", "++", "--") or out[-1] in (".", "->", "::", "(", "[", "!"):
            out.append(p)
        else:
            out.append(" " + p)
    return "".join(out)


def _split_args(arg_str: str) -> list[str]:
    args: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in arg_str:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            args.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    if cur:
        args.append("".join(cur).strip())
    return args


def parse_cuda_file(path: str | Path, resolve_local_includes: bool = True) -> list[FunctionIR]:
    """Parse a CUDA .cu/.cuh file and optionally its local #include headers."""
    file_path = Path(path).resolve()
    visited: set[Path] = set()
    functions: list[FunctionIR] = []

    def _load(p: Path) -> None:
        if p in visited or not p.exists():
            return
        visited.add(p)
        src = p.read_text(encoding="utf-8")
        if resolve_local_includes:
            for inc in re.findall(r'^\s*#include\s*"([^"]+)"', src, flags=re.MULTILINE):
                inc_path = (p.parent / inc).resolve()
                _load(inc_path)
        toks = tokenize(src)
        parser = _CudaParser(toks, filename=str(p))
        functions.extend(parser.parse_functions())

    _load(file_path)
    return functions
