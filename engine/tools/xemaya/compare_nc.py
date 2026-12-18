#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare two NemoChonk dumps in nc_host's format (nc_host --dump, nc_gpu --dump), tensor by tensor.

    compare_nc.py A.dump B.dump [--tail] [NAME ...]

Each line: the tensor, the two sums and their relative difference, and the worst relative difference among the
excerpt values (the first and last rows' first and last values), relative to the largest excerpt value.  Only the
tensors both dumps hold (a name dumped more than once: its last dump); NAME filters by prefix (attn_norm, gdp_out,
kqv_out, l_out, result_norm, ...).  --tail: the last three rows' values only, and no sums (a prompt run in chunks, or
a token at a time, dumps its last chunk last: its last rows are the whole prompt's).
"""
import re
import sys

LINE = re.compile(r"^dump (\S+) = \{(\d+), (\d+)\} sum = (\S+) vals(.*)$")


def read(path):
    out = {}
    with open(path) as f:
        for line in f:
            m = LINE.match(line.strip())
            if m:
                width, rows = int(m.group(2)), int(m.group(3))
                vals = [float(v) for v in m.group(5).split()]
                out[m.group(1)] = (float(m.group(4)), vals, min(width, 6), rows)
    return out


def main():
    if len(sys.argv) < 3:
        print(__doc__.strip())
        return 2
    a, b = read(sys.argv[1]), read(sys.argv[2])
    tail = "--tail" in sys.argv[3:]
    names = [n for n in sys.argv[3:] if n != "--tail"]
    print(f"{'tensor':18s} {'A sum':>14s} {'B sum':>14s} {'sum rel':>9s} {'vals rel':>9s}")
    for key in a:
        if key not in b or (names and not any(key.startswith(n) for n in names)):
            continue
        (sa, va, pa, ra), (sb, vb, pb, rb) = a[key], b[key]
        if tail:
            # the last min(3, rows) rows of the excerpt (each row min(width, 6) values)
            n = min(3, ra, rb)
            va, vb, sa, sb = va[-n * pa:], vb[-n * pb:], 0.0, 0.0
        scale = max([abs(v) for v in va] + [1e-12])
        worst = max((abs(x - y) for x, y in zip(va, vb)), default=0.0) / scale
        srel = abs(sa - sb) / max(abs(sa), abs(sb), 1e-12)
        print(f"{key:18s} {sa:14.4f} {sb:14.4f} {srel:9.5f} {worst:9.5f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
