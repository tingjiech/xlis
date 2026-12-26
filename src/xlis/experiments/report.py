"""Aggregation of sweep results into tables."""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np


def load_records(*paths) -> list[dict]:
    recs = []
    for p in paths:
        with open(p) as f:
            recs += [json.loads(line) for line in f if line.strip()]
    return recs


def pivot(records, rows="policy", cols="rate", metric="slo", where=None):
    """Mean and standard deviation of ``metric`` over seeds for every (row, column) pair."""
    where = where or {}
    cells = defaultdict(list)
    for r in records:
        if all(str(r.get(k)) == str(v) for k, v in where.items()):
            cells[(r[rows], r[cols])].append(r[metric])
    row_keys = list(dict.fromkeys(r for r, _ in cells))
    col_keys = sorted({c for _, c in cells}, key=lambda x: (isinstance(x, str), x))
    table = {r: {c: (float(np.mean(cells[r, c])), float(np.std(cells[r, c]))) for c in col_keys if (r, c) in cells}
             for r in row_keys}
    return table, row_keys, col_keys


def to_markdown(table, row_keys, col_keys, fmt="{:.1f}", rows_label="") -> str:
    lines = ["| " + " | ".join([rows_label] + [str(c) for c in col_keys]) + " |",
             "|" + "---|" * (len(col_keys) + 1)]
    for r in row_keys:
        lines.append("| " + " | ".join([str(r)] + [fmt.format(table[r][c][0]) if c in table[r] else "" for c in col_keys]) + " |")
    return "\n".join(lines)
