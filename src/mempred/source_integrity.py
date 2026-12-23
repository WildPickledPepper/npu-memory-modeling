"""Recover full local sources without relying on a terminal's display window."""
import ast
from copy import deepcopy
from functools import lru_cache
import hashlib
import os
import re


_TRUNCATED = re.compile(rb"(?im)^\s*(?:#\s*)?(?:\[earlier output truncated\]|\[output truncated.*?\]|"
                        rb"\.\.\.\s*\d+\s+tokens truncated\s*\.\.\.|<truncated>)\s*$")


@lru_cache(maxsize=192)
def source_tree(data: bytes):
    """Read-only AST for indexed bytes. Callers must not attach parents or rewrite nodes."""
    return ast.parse(data)


def active_syntax(tree):
    """Exclude docstrings and provably unreachable sites from structural matching."""
    class Prune(ast.NodeTransformer):
        def visit_Expr(self, node):
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                return None
            return self.generic_visit(node)

        def visit_If(self, node):
            node = self.generic_visit(node)
            if isinstance(node.test, ast.Constant):
                return node.body if node.test.value else node.orelse
            return node

        def visit_IfExp(self, node):
            node = self.generic_visit(node)
            if isinstance(node.test, ast.Constant):
                return node.body if node.test.value else node.orelse
            return node

        def generic_visit(self, node):
            node = super().generic_visit(node)
            for field in ("body", "orelse", "finalbody"):
                statements = getattr(node, field, None)
                if not isinstance(statements, list):
                    continue
                for i, stmt in enumerate(statements):
                    if isinstance(stmt, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
                        # Synthetic modules may use a top-level raise as a no-import sentinel.
                        if not isinstance(node, ast.Module):
                            del statements[i+1:]
                        break
            return node

    return Prune().visit(deepcopy(tree))


@lru_cache(maxsize=32)
def active_tree(data: bytes):
    return active_syntax(source_tree(data))


def read_complete(path, expected=None, *, chunk_size=65536):
    """Read through short reads, retry a changing file once and verify its indexed digest."""
    if chunk_size <= 0:
        raise ValueError("Invalid source chunk size")
    for _ in range(2):
        with path.open("rb") as stream:
            before = os.fstat(stream.fileno())
            data = bytearray()
            while len(data) < before.st_size:
                part = stream.read(min(chunk_size, before.st_size - len(data)))
                if not part:
                    break
                data.extend(part)
            after = os.fstat(stream.fileno())
        if len(data) == before.st_size == after.st_size and before.st_mtime_ns == after.st_mtime_ns:
            if expected is None or hashlib.sha256(data).hexdigest() == expected:
                if path.suffix == ".py" and _TRUNCATED.search(data):
                    raise ValueError(f"Truncated source {path.name}: supply the complete original file")
                return bytes(data)
    raise ValueError(f"Indexed source changed or incomplete: {path.name}")


def source_window(path, digest, first, last, seen=(), excerpt=None):
    """Re-fetch gaps in an agent's line coverage from the original hash-pinned file."""
    lines = read_complete(path, digest).decode("utf-8-sig").splitlines()
    if not 1 <= first <= last <= len(lines):
        raise ValueError(f"Expected lines within 1..{len(lines)}")
    pending = set(range(first, last + 1))
    # A clipped display can omit a prefix, a middle section or a suffix.
    # Only line numbers whose text still matches the original count as read.
    if excerpt is not None:
        for shown in excerpt.splitlines():
            match = re.match(r"^\s*(\d+)\s*[:|]\s?(.*)$", shown)
            if match:
                number = int(match[1])
                if number in pending and match[2].strip() == lines[number-1].strip():
                    pending.remove(number)
    for start, end in seen:
        if not 1 <= start <= end <= len(lines):
            raise ValueError("Invalid observed range")
        pending.difference_update(range(start, end + 1))
    return {"sha256": digest, "total_lines": len(lines), "requested": [first, last],
            "missing_count": len(pending),
            "recovered": [{"line": i, "text": lines[i-1]} for i in sorted(pending)]}
