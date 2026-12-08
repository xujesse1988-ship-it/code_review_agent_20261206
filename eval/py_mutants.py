"""The five mutation operators of eval.inject_bugs for Python source, worked out on its ast.

Each operator yields edits ``(line, original lines, replacement lines)``, 1-based, that keep the
file valid Python. Only code changes: nothing inside an f-string, a ``raise`` statement, an
``assert`` or a logging/print call (those are messages), and an edit stays on one line, except a
deleted guard. ast columns are UTF-8 byte offsets; they are turned into str offsets here.

- off_by_one: ``<`` and ``<=``, ``>`` and ``>=`` swapped; ``x + 1`` / ``x - 1`` lose the ``± 1``.
- negate_condition: in an if/while/conditional expression/comprehension filter/return value,
  ``==`` and ``!=``, ``is`` and ``is not``, ``in`` and ``not in``, ``and`` and ``or`` swapped, or ``not`` dropped.
- missing_null_check: ``if x is None`` / ``if not x`` whose body ends in raise or return, deleted.
- unused_result: ``r = f(...)`` then ``r.attr`` (or ``r["key"]``) read from another object that
  was read the same way earlier in the function.
- wrong_default: the default after ``or``, in ``.get(key, default)``, of a parameter or of a
  class field, changed (a number halved, 0 and 1 swapped, True and False swapped).
"""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from typing import Callable, Iterator

Edit = tuple[int, list[str], list[str]]

_MESSAGE_CALL = re.compile(r"(^|\.)(_?log|_?logger|LOGGER|logging|warnings)\.\w+$|^print$")
_NOT_A_VALUE = {"self", "cls"}
_SWAP_COMPARE = {"<": "<=", "<=": "<", ">": ">=", ">=": ">"}
_NEGATED = {ast.Eq: (r"==", "!="), ast.NotEq: (r"!=", "=="), ast.IsNot: (r"\bis\s+not\b", "is"),
            ast.Is: (r"\bis\b", "is not"), ast.NotIn: (r"\bnot\s+in\b", "in"), ast.In: (r"\bin\b", "not in")}


class Source:
    """A parsed file: its lines, its ast, each node's parent, and the nodes that hold messages."""

    def __init__(self, text: str):
        self.lines = text.splitlines()
        self.tree = ast.parse(text)
        self.parent: dict[ast.AST, ast.AST] = {}
        for node in ast.walk(self.tree):
            for child in ast.iter_child_nodes(node):
                self.parent[child] = node
        self.skipped: set[ast.AST] = set()
        for node in ast.walk(self.tree):
            if isinstance(node, (ast.JoinedStr, ast.Raise, ast.Assert)) or (
                isinstance(node, ast.Call) and _MESSAGE_CALL.search(_dotted(node.func))
            ):
                self.skipped.update(ast.walk(node))

    def col(self, lineno: int, byte_col: int) -> int:
        return len(self.lines[lineno - 1].encode("utf-8")[:byte_col].decode("utf-8", "replace"))

    def start(self, node: ast.AST) -> tuple[int, int]:
        return node.lineno, self.col(node.lineno, node.col_offset)  # type: ignore[attr-defined]

    def end(self, node: ast.AST) -> tuple[int, int]:
        return node.end_lineno, self.col(node.end_lineno, node.end_col_offset)  # type: ignore[attr-defined]

    def between(self, left: ast.AST, right: ast.AST) -> tuple[int, int, int] | None:
        """(line, from, to) of the text between two nodes, if both edges are on one line."""
        (l1, c1), (l2, c2) = self.end(left), self.start(right)
        return (l1, c1, c2) if l1 == l2 else None

    def replace(self, lineno: int, a: int, b: int, new: str) -> Edit:
        line = self.lines[lineno - 1]
        return lineno, [line], [line[:a] + new + line[b:]]


def _dotted(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_dotted(node.value)}.{node.attr}"
    return ""


def _int_or_bool(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and type(node.value) in (int, bool)


def _changed(value: int | bool) -> str:
    if isinstance(value, bool):
        return str(not value)
    return "1" if value == 0 else "0" if value == 1 else str(value // 2)


def off_by_one(src: Source) -> Iterator[Edit]:
    for node in ast.walk(src.tree):
        if node in src.skipped:
            continue
        if isinstance(node, ast.Compare):
            for i, op in enumerate(node.ops):
                if not isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
                    continue
                gap = src.between(node.left if i == 0 else node.comparators[i - 1], node.comparators[i])
                if gap is None:
                    continue
                n, a, b = gap
                m = re.search(r"<=|>=|<|>", src.lines[n - 1][a:b])
                if m:
                    yield src.replace(n, a + m.start(), a + m.end(), _SWAP_COMPARE[m.group()])
        elif (isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub))
              and isinstance(node.right, ast.Constant) and type(node.right.value) is int and node.right.value == 1
              and node.lineno == node.end_lineno):
            n, start = src.start(node)
            _, left_end = src.end(node.left)
            _, end = src.end(node)
            line = src.lines[n - 1]
            new = line[:left_end] + line[end:]
            # (page - 1) * size becomes page * size, not (page) * size; range(n - 1) keeps its call
            if (start > 0 and line[start - 1] == "(" and new[left_end:left_end + 1] == ")"
                    and isinstance(node.left, (ast.Name, ast.Attribute))
                    and not re.match(r"[\w)\]]", line[start - 2:start - 1] if start >= 2 else "")):
                new = new[:start - 1] + new[start:left_end] + new[left_end + 1:]
            yield n, [line], [new]


def _conditions(src: Source) -> Iterator[ast.AST]:
    for node in ast.walk(src.tree):
        if isinstance(node, (ast.If, ast.While, ast.IfExp)):
            yield node.test
        elif isinstance(node, ast.comprehension):
            yield from node.ifs
        elif isinstance(node, ast.Return) and node.value is not None:
            yield node.value


def negate_condition(src: Source) -> Iterator[Edit]:
    seen: set[ast.AST] = set()
    for root in _conditions(src):
        for node in ast.walk(root):
            if node in seen or node in src.skipped:
                continue
            seen.add(node)
            if isinstance(node, ast.Compare):
                for i, op in enumerate(node.ops):
                    swap = _NEGATED.get(type(op))
                    gap = src.between(node.left if i == 0 else node.comparators[i - 1], node.comparators[i])
                    if swap is None or gap is None:
                        continue
                    n, a, b = gap
                    m = re.search(swap[0], src.lines[n - 1][a:b])
                    if m:
                        yield src.replace(n, a + m.start(), a + m.end(), swap[1])
            elif isinstance(node, ast.BoolOp):
                word, other = ("and", "or") if isinstance(node.op, ast.And) else ("or", "and")
                for left, right in zip(node.values, node.values[1:]):
                    gap = src.between(left, right)
                    if gap is None:
                        continue
                    n, a, b = gap
                    m = re.search(rf"\b{word}\b", src.lines[n - 1][a:b])
                    if m:
                        yield src.replace(n, a + m.start(), a + m.end(), other)
            elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
                (n, a), (n2, b) = src.start(node), src.start(node.operand)
                m = re.match(r"not\b\s*", src.lines[n - 1][a:b]) if n == n2 else None
                if m:
                    yield src.replace(n, a, a + m.end(), "")


def _missing(test: ast.AST) -> bool:
    """``x is None``, ``x == None``, ``not x`` (x a name or attribute), or ``<one of these> or ...``."""
    if isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], (ast.Is, ast.Eq)):
        right = test.comparators[0]
        return isinstance(right, ast.Constant) and right.value is None
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        return isinstance(test.operand, (ast.Name, ast.Attribute))
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.Or):
        return _missing(test.values[0])
    return False


def missing_null_check(src: Source) -> Iterator[Edit]:
    for node in ast.walk(src.tree):
        blocks = [getattr(node, f, None) for f in ("body", "orelse", "finalbody")]
        for stmts in blocks:
            if not isinstance(stmts, list) or len(stmts) < 2:  # deleting the only statement leaves no block
                continue
            for st in stmts:
                if (isinstance(st, ast.If) and not st.orelse and _missing(st.test) and len(st.body) <= 3
                        and isinstance(st.body[-1], (ast.Raise, ast.Return))):
                    yield st.lineno, src.lines[st.lineno - 1:st.end_lineno], []


def _own_nodes(func: ast.AST) -> Iterator[ast.AST]:
    """The nodes of a function's body, not of the functions, classes and lambdas inside it."""
    stack = list(reversed(func.body))  # type: ignore[attr-defined]
    while stack:
        node = stack.pop()
        yield node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        stack.extend(reversed(list(ast.iter_child_nodes(node))))


def unused_result(src: Source) -> Iterator[Edit]:
    imported = {(a.asname or a.name).split(".")[0] for n in ast.walk(src.tree)
                if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    for func in ast.walk(src.tree):
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        nodes = list(_own_nodes(func))
        reads: list[tuple[int, str, str, ast.Name]] = []  # line, object, field, the object's Name node
        stores: dict[str, list[int]] = defaultdict(list)
        calls: list[tuple[str, int, int]] = []  # result name, first and last line of the assignment
        for node in nodes:
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                stores[node.id].append(node.lineno)
            elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                value = node.value.value if isinstance(node.value, ast.Await) else node.value
                if isinstance(value, ast.Call):
                    calls.append((node.targets[0].id, node.lineno, node.end_lineno or node.lineno))
            elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load) and isinstance(node.value, ast.Name):
                parent = src.parent.get(node)
                if not (isinstance(parent, ast.Call) and parent.func is node):  # a field, not a method call
                    reads.append((node.lineno, node.value.id, "." + node.attr, node.value))
            elif (isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load) and isinstance(node.value, ast.Name)
                  and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str)):
                reads.append((node.lineno, node.value.id, f"[{node.slice.value!r}]", node.value))
        for result, first, last in calls:
            before: dict[str, set[str]] = defaultdict(set)
            for line, obj, key, _ in reads:
                if line < first:
                    before[key].add(obj)
            until = min((ln for ln in stores[result] if ln > last), default=10**9)  # assigned again: stop
            for line, obj, key, name in reads:
                if obj != result or not last < line < until or name in src.skipped:
                    continue
                others = sorted(o for o in before.get(key, ()) if o != result and o not in _NOT_A_VALUE
                                and o not in imported)
                if others:
                    n, a = src.start(name)
                    yield src.replace(n, a, a + len(result), others[0])


def wrong_default(src: Source) -> Iterator[Edit]:
    defaults: list[ast.AST] = []
    for node in ast.walk(src.tree):
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
            defaults.append(node.values[-1])
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get"
              and len(node.args) == 2):
            defaults.append(node.args[1])
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            defaults += node.args.defaults + [d for d in node.args.kw_defaults if d is not None]
        elif isinstance(node, ast.ClassDef):
            defaults += [st.value for st in node.body if isinstance(st, ast.AnnAssign) and st.value is not None]
    for d in defaults:
        if _int_or_bool(d) and d not in src.skipped:
            (n, a), (_, b) = src.start(d), src.end(d)
            yield src.replace(n, a, b, _changed(d.value))  # type: ignore[attr-defined]


OPERATORS: dict[str, Callable[[Source], Iterator[Edit]]] = {
    "off_by_one": off_by_one,
    "negate_condition": negate_condition,
    "missing_null_check": missing_null_check,
    "unused_result": unused_result,
    "wrong_default": wrong_default,
}


def generate(text: str, operators: list[str]) -> list[tuple[str, Edit]]:
    """(operator, edit) for every mutant of ``text`` that still parses, in line order; none if ``text``
    does not parse."""
    try:
        src = Source(text)
    except SyntaxError:
        return []
    out: list[tuple[str, Edit]] = []
    seen: set[tuple[str, int, tuple[str, ...]]] = set()
    for op in operators:
        for start, original, replacement in sorted(OPERATORS[op](src)):
            key = (op, start, tuple(replacement))
            if replacement == original or key in seen:
                continue
            seen.add(key)
            lines = src.lines[:start - 1] + replacement + src.lines[start - 1 + len(original):]
            try:
                ast.parse("\n".join(lines))
            except SyntaxError:
                continue
            out.append((op, (start, original, replacement)))
    return out
