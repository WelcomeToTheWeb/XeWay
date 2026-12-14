# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Expert-parallel phase 0: how evenly a model's routing splits between two cards, and the windows ep_bench times.

Expert parallel (EP) gives each card half of every layer's routed experts; a token's experts then run on whichever
card owns them, both cards at once, and one exchange a layer sums the two partial outputs.  A layer takes as long as
its busier card, so the split's evenness is the question.  This tool reads routings (synthetic, or an engine's
STRATA_ROUTE_DUMP), places the experts on the cards several ways, and reports the busier card's share; it also writes
the windows and the placement for ep_bench (src/kernels/ep_bench.cpp), which times the real kernels.

    ep_study.py spec GGUF -o spec.txt                  the expert formats a layer (ep_bench's first argument)
    ep_study.py balance --spec spec.txt [--dump F] [--rows 1,2,4,6] [--mode solo|multi]
    ep_study.py windows --spec spec.txt --rows T --n N [--dump F] [--mode solo|multi] --place P -o study.bin

Placements: parity (expert id even/odd), halves (ids below / above n_expert/2), count (each layer's experts dealt by
how often they are picked, heaviest to the lighter card), pairs (count, then swaps that separate experts picked
together: the variance of a token's card counts).  count and pairs learn from the dump's first half and are scored on
its second half (and, for windows, written from the second half), so their score is not fit to what it measures.
"""
from __future__ import annotations

import argparse
import pathlib
import struct
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from gguf_reader import GGML_TYPES, GGUFFile  # noqa: E402

TYPE_ID = {v: k for k, v in GGML_TYPES.items()}


# ---------------------------------------------------------------- spec
def cmd_spec(a) -> None:
    import re
    first = pathlib.Path(a.gguf)
    files = sorted(first.parent.glob(re.sub(r"-\d{5}-of-(\d{5})\.gguf$", r"-*-of-\1.gguf", first.name))) or [first]
    meta, per = {}, {}
    for f in files:
        g = GGUFFile(f)
        meta.update(g.metadata)
        for t in g.tensors:
            m = re.match(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$", t.name)
            if m:
                per.setdefault(int(m[1]), {})[m[2]] = TYPE_ID[t.type_name]
    arch = meta["general.architecture"]
    L = int(meta[f"{arch}.block_count"]) - int(meta.get(f"{arch}.nextn_predict_layers", 0))
    hdr = (L, int(meta[f"{arch}.embedding_length"]), int(meta[f"{arch}.expert_feed_forward_length"]),
           int(meta[f"{arch}.expert_used_count"]), int(meta[f"{arch}.expert_count"]))
    lines = ["%d %d %d %d %d" % hdr] + ["%d %d %d" % (per[i]["gate"], per[i]["up"], per[i]["down"]) for i in range(L)]
    pathlib.Path(a.o).write_text("\n".join(lines) + "\n")
    print(f"{a.o}: {L} layers, n_embd {hdr[1]}, n_ff {hdr[2]}, top-{hdr[3]} of {hdr[4]}")


def read_spec(p: str) -> dict:
    rows = [list(map(int, ln.split())) for ln in pathlib.Path(p).read_text().split("\n") if ln.strip()]
    L, embd, ff, k, ne = rows[0]
    return {"layers": L, "n_embd": embd, "n_ff": ff, "k": k, "n_expert": ne, "types": rows[1:1 + L]}


# ---------------------------------------------------------------- routings
def read_dump(p: str, L: int, K: int) -> list[np.ndarray]:
    """A STRATA_ROUTE_DUMP's requests, each [positions, L, K] ids (positions without every layer dropped; a position
    read again keeps its last routing, as the engine's replay does)."""
    raw = pathlib.Path(p).read_bytes()
    reqs: dict[int, dict[int, np.ndarray]] = {}
    off = 0
    while off + 16 <= len(raw):
        r, pos, layer, k = struct.unpack_from("<4i", raw, off)
        if k != K:
            sys.exit(f"{p}: records of k {k}, the spec routes {K}")
        ids = np.frombuffer(raw, np.int32, k, off + 16)
        off += 16 + 8 * k
        if layer >= L:
            continue
        reqs.setdefault(r, {}).setdefault(pos, np.full((L, K), -1, np.int32))[layer] = ids
    out = []
    for r in sorted(reqs):
        ps = sorted(reqs[r])
        arr = np.stack([reqs[r][q] for q in ps])
        full = (arr >= 0).all(axis=(1, 2))
        # keep runs of consecutive full positions (solo windows need neighbours)
        cur = []
        for i, q in enumerate(ps):
            if full[i] and (not cur or q == cur[-1][0] + 1):
                cur.append((q, arr[i]))
            else:
                if len(cur) > 8:
                    out.append(np.stack([x for _, x in cur]))
                cur = [(q, arr[i])] if full[i] else []
        if len(cur) > 8:
            out.append(np.stack([x for _, x in cur]))
    if not out:
        sys.exit(f"{p}: no request with routing for every layer")
    return out


def synthetic(L: int, K: int, NE: int, n: int, rng: np.random.Generator) -> list[np.ndarray]:
    return [np.stack([np.stack([rng.choice(NE, K, replace=False) for _ in range(L)]) for _ in range(n)])]


def split_halves(reqs: list[np.ndarray]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    if len(reqs) >= 2:
        h = len(reqs) // 2
        return reqs[:h], reqs[h:]
    r = reqs[0]
    h = len(r) // 2
    return [r[:h]], [r[h:]]


# ---------------------------------------------------------------- placements
def place(kind: str, train: list[np.ndarray], L: int, NE: int, rng: np.random.Generator) -> np.ndarray:
    """owner[L][NE] in {0, 1}, NE/2 experts a card a layer."""
    own = np.zeros((L, NE), np.uint8)
    if kind == "parity":
        own[:] = np.arange(NE) % 2
        return own
    if kind == "halves":
        own[:] = np.arange(NE) >= NE // 2
        return own
    toks = np.concatenate(train)                     # [P, L, K]
    for li in range(L):
        ids = toks[:, li, :]
        cnt = np.bincount(ids.ravel(), minlength=NE).astype(np.float64)
        load, room = [0.0, 0.0], [NE // 2, NE // 2]
        for e in np.argsort(-cnt, kind="stable"):
            c = 0 if (load[0] <= load[1] and room[0]) or not room[1] else 1
            own[li, e] = c
            load[c] += cnt[e]
            room[c] -= 1
        if kind == "pairs":
            # minimise sum over tokens of (n0 - n1)^2 = s^T C s, s = +-1, C = co-occurrence (diag = counts)
            P = ids.shape[0]
            A = np.zeros((P, NE), np.float32)
            A[np.repeat(np.arange(P), ids.shape[1]), ids.ravel()] = 1
            C = (A.T @ A).astype(np.float64)
            s = np.where(own[li] == 0, 1.0, -1.0)
            g = C @ s                                  # gradient: moving e changes s^T C s by -4 s_e g_e + 4 C_ee
            for _ in range(4 * NE):
                # best swap of one expert from each side:
                #   delta = -4(s_i g_i + s_j g_j) + 4(C_ii + C_jj) + 8 s_i s_j C_ij
                a_ = np.where(s > 0)[0]
                b_ = np.where(s < 0)[0]
                da = -4 * s[a_] * g[a_] + 4 * C[a_, a_]
                db = -4 * s[b_] * g[b_] + 4 * C[b_, b_]
                # only the 32 best each side, pair term exact
                ia = a_[np.argsort(da)[:32]]
                ib = b_[np.argsort(db)[:32]]
                d = (-4 * s[ia, None] * g[ia, None] + 4 * C[ia, ia][:, None]
                     - 4 * s[None, ib] * g[None, ib] + 4 * C[ib, ib][None, :]
                     + 8 * s[ia, None] * s[None, ib] * C[np.ix_(ia, ib)])
                i, j = np.unravel_index(np.argmin(d), d.shape)
                if d[i, j] >= -1e-9:
                    break
                ei, ej = ia[i], ib[j]
                g -= 2 * s[ei] * C[:, ei] + 2 * s[ej] * C[:, ej]
                s[ei], s[ej] = -s[ei], -s[ej]
            own[li] = (s < 0).astype(np.uint8)
    return own


# ---------------------------------------------------------------- windows and scores
def windows(reqs: list[np.ndarray], T: int, n: int, mode: str, rng: np.random.Generator) -> np.ndarray:
    """[n, L, T, K]: solo = T consecutive positions of one request (a drafted window), multi = T rows from different
    requests (or far-apart positions of one)."""
    out = []
    for _ in range(n):
        if mode == "solo" or T == 1:
            r = reqs[rng.integers(len(reqs))]
            p = rng.integers(0, len(r) - T + 1)
            w = r[p:p + T]
        else:
            rows = []
            for t in range(T):
                r = reqs[rng.integers(len(reqs))] if len(reqs) >= T else reqs[0]
                rows.append(r[rng.integers(len(r))])
            w = np.stack(rows)
        out.append(np.transpose(w, (1, 0, 2)))       # [L, T, K]
    return np.stack(out)


def score(win: np.ndarray, own: np.ndarray) -> dict:
    """distinct experts and entries a layer: full (one card), each EP card; busier card / ideal half."""
    n, L, T, K = win.shape
    dfull, emax, dmax, dsum = [], [], [], []
    for w in win:
        for li in range(L):
            ids = w[li].ravel()
            o = own[li][ids]
            e1 = int(o.sum())
            e0 = len(ids) - e1
            u = np.unique(ids)
            u1 = int(own[li][u].sum())
            u0 = len(u) - u1
            dfull.append(len(u))
            dmax.append(max(u0, u1))
            emax.append(max(e0, e1))
            dsum.append(u0 + u1)
    dfull, dmax, emax = map(np.asarray, (dfull, dmax, emax))
    return {"distinct_full": dfull.mean(), "distinct_busier": dmax.mean(), "entries_busier": emax.mean(),
            "busier_share": dmax.mean() / dfull.mean(), "imbalance": dmax.mean() / (dfull.mean() / 2)}


def load(a, s, rng):
    if a.dump:
        reqs = read_dump(a.dump, s["layers"], s["k"])
        n_pos = sum(len(r) for r in reqs)
        print(f"{a.dump}: {len(reqs)} runs, {n_pos} positions")
        return split_halves(reqs)
    tr = synthetic(s["layers"], s["k"], s["n_expert"], 600, rng)
    te = synthetic(s["layers"], s["k"], s["n_expert"], 600, rng)
    print("synthetic routing (uniform, independent rows): a lower bound on imbalance")
    return tr, te


def cmd_balance(a) -> None:
    s = read_spec(a.spec)
    rng = np.random.default_rng(7)
    train, test = load(a, s, rng)
    kinds = ["parity", "halves"] + (["count", "pairs"] if a.dump else [])
    owns = {k: place(k, train, s["layers"], s["n_expert"], rng) for k in kinds}
    print(f"{'rows':>4} {'place':>7} {'distinct':>9} {'busier':>7} {'share':>6} {'x ideal':>8}  (a layer, {a.mode})")
    for T in [int(x) for x in a.rows.split(",")]:
        win = windows(test, T, a.n, a.mode, rng)
        for k in kinds:
            r = score(win, owns[k])
            print(f"{T:>4} {k:>7} {r['distinct_full']:>9.2f} {r['distinct_busier']:>7.2f} {r['busier_share']:>6.3f}"
                  f" {r['imbalance']:>8.3f}")


def cmd_windows(a) -> None:
    s = read_spec(a.spec)
    rng = np.random.default_rng(11)
    train, test = load(a, s, rng)
    own = place(a.place, train, s["layers"], s["n_expert"], rng)
    win = windows(test, a.rows, a.n, a.mode, rng).astype(np.int32)
    with open(a.o, "wb") as f:
        f.write(struct.pack("<6i", 0x31535045, s["layers"], s["k"], a.rows, a.n, s["n_expert"]))
        f.write(win.tobytes())
        f.write(own.tobytes())
    r = score(win, own)
    print(f"{a.o}: {a.n} windows of {a.rows} row(s), place {a.place}: busier card {r['busier_share']:.3f} of the "
          f"distinct experts (x{r['imbalance']:.3f} the even half)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("spec")
    q.add_argument("gguf")
    q.add_argument("-o", required=True)
    for name in ("balance", "windows"):
        q = sub.add_parser(name)
        q.add_argument("--spec", required=True)
        q.add_argument("--dump")
        q.add_argument("--mode", choices=("solo", "multi"), default="solo")
        q.add_argument("--n", type=int, default=400)
        if name == "balance":
            q.add_argument("--rows", default="1,2,4,6")
        else:
            q.add_argument("--rows", type=int, required=True)
            q.add_argument("--place", choices=("parity", "halves", "count", "pairs"), default="parity")
            q.add_argument("-o", required=True)
    a = p.parse_args()
    {"spec": cmd_spec, "balance": cmd_balance, "windows": cmd_windows}[a.cmd](a)


if __name__ == "__main__":
    main()
