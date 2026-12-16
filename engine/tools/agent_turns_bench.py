# SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""Decode and prompt A/B on coding-agent turns over this repository: arms restarted per round, per-turn ratios.

    python tools/agent_turns_bench.py strata-iq2_xs.json base: hcq8:XESTRATA_HC_Q8=2 [--rounds 2] [--chats 2]

The workload is six simulated coding-agent sessions over this repository's own files (README, serve/, setup.py, the
expert cache, the hyper-connection kernels, the tokenizer): a system prompt, four tools, a task (four in English, two
in French), then tool calls whose results are the real files, at most 2,000 lines per read as agents' read tools
return them.  Every point right after a tool result is one turn the model continues, consecutive turns sharing their
prefix as in a real session.  The sixth session (small-steps) reads three large files and then continues with short
tool results, as most turns of a real agent do: those turns measure what a few hundred new tokens cost on a long
cached context.  Nothing personal and nothing downloaded: anyone with this checkout gets the same requests.

Arms are NAME:key=value,...: `config` takes another config file (another layout), `cfg.KEY` sets one of its top-level
entries (`cfg.parallel=1`), `exe` replaces the engine, `xargs` gives ';'-separated engine arguments (a flag the
config has already is replaced), `drop` removes ';'-separated flags, any other key goes to the engine's environment
("-" removes a variable the config sets).  The config's own state files (the learned expert profile's save, the saved
conversations) are left out, so a served config can be measured without touching its server's files.  The rounds
mirror the arm order (A B, B A, ...), each arm on a fresh server.  --chats N deals the sessions to N chats that run at
once.  Sampling is the agent's (temperature 1, top-p 0.95, top-k 20, a fixed seed), 256 new tokens per turn.  The
result per arm: the median decode tok/s over turns and the per-turn ratios to the first arm, the median prompt time of
the short turns (the time to the first token on a cached conversation), and the generated tok/s of the whole plan.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ab_engine import start_server, stop_server, wait_ready  # noqa: E402

SYSTEM = ("You are an autonomous coding agent working in the user's repository. You can read files, search the code, "
          "edit files and run commands with the tools below. Work step by step: read the code you need before changing "
          "it, make small and correct edits, keep the existing style, and explain briefly what you did. Never invent "
          "file contents: read them. When the task is done, give a short summary of the changes and how to test them.")

TOOLS = [
    {"type": "function", "function": {
        "name": "read_file", "description": "Read a file of the repository (UTF-8 text).",
        "parameters": {"type": "object",
                       "properties": {"path": {"type": "string", "description": "path from the repository root"}},
                       "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "grep", "description": "Search the repository for a regular expression; returns matching lines.",
        "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}},
                       "required": ["pattern"]}}},
    {"type": "function", "function": {
        "name": "edit_file", "description": "Replace an exact string in a file with a new one.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old": {"type": "string"},
                                                        "new": {"type": "string"}},
                       "required": ["path", "old", "new"]}}},
    {"type": "function", "function": {
        "name": "run", "description": "Run a shell command in the repository and return its output.",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
]

# (name, task, [(tool, argument, what the assistant says before the call)])
SESSIONS = [
    ("server-option",
     "Add a `--max-queue N` option to the HTTP server that rejects new chat requests with HTTP 503 when N requests are "
     "already waiting, document it in the README's settings section, and add a test.",
     [("read_file", "README.md", "I'll start with the README to see how settings are documented."),
      ("grep", "add_argument", "Now let me find where the server parses its options."),
      ("read_file", "serve/server.py", "The options are in serve/server.py; reading it."),
      ("read_file", "serve/frontend.py", "Requests go through the frontend; let me read it too."),
      ("read_file", "docs/BATCHING.md", "Checking BATCHING.md for how concurrent requests are documented.")]),
    ("expert-cache",
     "Explain precisely how the expert cache decides which experts stay in VRAM during decode, then propose and "
     "implement a small improvement to its eviction policy with a measurement plan.",
     [("read_file", "docs/XESTRATA.md", "Let me read the design overview first."),
      ("read_file", "include/strata/core/expert_cache.hpp", "Now the cache's interface."),
      ("read_file", "src/core/expert_cache.cpp", "And its implementation."),
      ("grep", "adapt_every", "Searching for the adaptive swap logic."),
      ("read_file", "src/core/expert_source.cpp", "The dispatch that consults the cache is in expert_source.cpp.")]),
    ("installer-fr",
     "Dans l'installateur, la détection de la RAM disponible se trompe parfois sous Windows quand un autre programme "
     "réserve beaucoup de mémoire. Trouve où elle est faite, corrige-la, ajoute un test et explique la correction en "
     "français.",
     [("read_file", "setup.py", "Je commence par lire l'installateur."),
      ("grep", "def .*ram", "Je cherche les fonctions qui mesurent la RAM."),
      ("read_file", "INSTALL.md", "Je vérifie ce que la documentation promet sur la RAM."),
      ("read_file", "docs/MODELS.md", "Le choix du modèle dépend de la RAM ; je lis cette page aussi.")]),
    ("cuda-kernel",
     "The hyper-connection read kernels are latency bound on small batches. Read them, explain where the time goes, "
     "and write a faster variant for 1-4 tokens that keeps the same results bit for bit.",
     [("read_file", "include/strata/kernels/fused_gr.hpp", "First the kernel interface."),
      ("read_file", "src/kernels/xe/fused_gr.cpp", "Now the kernels themselves."),
      ("grep", "fused_gr_read_multi", "Where are they called from?"),
      ("read_file", "src/core/verify.cpp", "The verify window calls them; reading it.")]),
    ("tokenizer-fr",
     "Écris une suite de tests pytest pour le tokenizer Python (encodage, décodage, tokens spéciaux, texte "
     "multilingue, cas limites), puis corrige les bugs que les tests révèlent. Réponds en français.",
     [("read_file", "tools/strata_tokenizer.py", "Je lis d'abord le tokenizer."),
      ("grep", "strata_tokenizer", "Je cherche qui l'utilise."),
      ("read_file", "serve/frontend.py", "Le frontend l'appelle ; je le lis pour voir les usages réels."),
      ("read_file", "serve/test_chat_template.jinja", "Je regarde aussi le modèle de conversation."),
      ("read_file", "chat.py", "Et le client en ligne de commande.")]),
    # Real agent traffic on Flash-Next (the production log, 2026-12): 97% of prompt tokens reused, the median turn adds
    # ~200 tokens to a 30K-110K context.  This session reads three large files, then continues with short tool results.
    ("small-steps",
     "Find every engine option that changes how many drafts a verify window takes, explain each in one line, and say "
     "which ones a server config sets.",
     [("read_file", "serve/server.py", "I'll read the server first, since it builds the engine's command line."),
      ("read_file", "src/core/expert_source.cpp", "Now the expert dispatch, which the windows call."),
      ("read_file", "src/core/verify.cpp", "And the verify window itself."),
      ("grep", "spec_min_p =", "Where is the min-p floor set?"),
      ("grep", "o.suffix_draft", "And the suffix drafter's switch?"),
      ("grep", "mtp_max_t", "The MTP's own window cap."),
      ("grep", "lookup_chain_min", "The chained lookup's shortest match."),
      ("grep", "kCostBucket", "The cost-aware rule's first bucket."),
      ("grep", "pipeline_windows = ", "Do pipelined windows change the drafts?"),
      ("grep", "draft_conf", "The DFlash2 confidence floor."),
      ("grep", "short_read_given", "Last, the short-read limit.")]),
    ("small-steps-b",
     "Explain how the expert cache learns from traffic and how a parked conversation is kept, then list the settings "
     "a user can change for each.",
     [("read_file", "serve/frontend.py", "The frontend first: it holds the conversation cache's client side."),
      ("read_file", "src/core/expert_cache.cpp", "Now the expert cache."),
      ("read_file", "setup.py", "And the installer, which writes the settings."),
      ("grep", "adapt_min_gain", "The adaptive tier's threshold."),
      ("grep", "conversation_cache_park_gain", "When a conversation is parked again."),
      ("grep", "kExploreUpTo", "The short-read explorer's limit."),
      ("grep", "prompt_cache_every", "Checkpoints inside a long prompt."),
      ("grep", "reply_checkpoint_every", "Checkpoints inside a reply."),
      ("grep", "draft_rule", "Which drafter a request takes."),
      ("grep", "adapt_min_gain", "Once more the threshold, with its default."),
      ("grep", "turn_token", "Last, where a turn begins.")]),
]


def tool_result(tool: str, arg: str) -> str:
    if tool == "read_file":
        lines = (ROOT / arg).read_text(encoding="utf-8", errors="replace").splitlines()
        text = "\n".join(lines[:2000])
        return text + (f"\n... (truncated: lines 1-2000 of {len(lines)})" if len(lines) > 2000 else "")
    if tool == "grep":
        r = subprocess.run(["git", "-C", str(ROOT), "grep", "-n", "-I", "-E", arg, "--", "."], capture_output=True,
                           text=True, encoding="utf-8", errors="replace")
        lines = r.stdout.splitlines()
        return "\n".join(lines[:200]) + (f"\n... ({len(lines) - 200} more lines)" if len(lines) > 200 else "")
    raise ValueError(tool)


def sessions(names: list[str] | None = None) -> list[tuple[str, list[tuple[str, list[dict]]]]]:
    """[(session, [(tag, messages)])]: one entry per point right after a tool result."""
    out = []
    for name, task, steps in SESSIONS:
        if names and name not in names:
            continue
        msgs: list[dict] = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task}]
        turns = []
        for i, (tool, arg, before) in enumerate(steps):
            cid = f"call_{name}_{i}"
            args = {"path": arg} if tool == "read_file" else {"pattern": arg}
            msgs.append({"role": "assistant", "content": before,
                         "tool_calls": [{"id": cid, "type": "function",
                                         "function": {"name": tool, "arguments": json.dumps(args)}}]})
            msgs.append({"role": "tool", "tool_call_id": cid, "content": tool_result(tool, arg)})
            turns.append((f"{name}.{i}", [dict(m) for m in msgs]))
        out.append((name, turns))
    return out


def turns() -> list[tuple[str, list[dict]]]:
    return [t for _, ts in sessions() for t in ts]


def post(port: int, messages: list[dict], max_tokens: int, seed: int) -> dict:
    # never the script guard in a measurement
    body = {"messages": messages, "tools": TOOLS, "max_tokens": max_tokens, "temperature": 1.0, "top_p": 0.95,
            "top_k": 20, "seed": seed, "reasoning_effort": "high",
            "script_guard": "off", "context_compress": "off"}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.loads(r.read())


# Arguments a measurement must not take from a served config: they write the server's own state (the learned expert
# profile, the saved conversations), which a bench would overwrite or fill with its own sessions.
SCRUB = {"--expert-profile-save": 1, "--conversation-save": 1, "--conversation-save-mib": 1}


def scrub_args(args: list[str]) -> list[str]:
    out, i = [], 0
    while i < len(args):
        if args[i] in SCRUB:
            i += 1 + SCRUB[args[i]]
            continue
        out.append(args[i])
        i += 1
    return out


def drop_arg(args: list[str], flag: str) -> list[str]:
    """args without `flag` and its value (a flag an arm gives again replaces the config's)."""
    out, i = [], 0
    while i < len(args):
        if args[i] == flag:
            i += 2 if i + 1 < len(args) and not args[i + 1].startswith("--") else 1
            continue
        out.append(args[i])
        i += 1
    return out


def arm_config(base: dict, env: dict, port: int, log: Path) -> tuple[dict, dict]:
    """(config, engine environment) of one arm: `config` takes another config file as the base, `cfg.KEY` sets one of
    its top-level entries, `exe` replaces the engine, `xargs` gives ';'-separated engine arguments (a flag the config
    has already is replaced), `drop` removes ';'-separated flags, any other key is an environment variable ("-" as a
    value removes it from the config's env)."""
    e = dict(env)
    if "config" in e:   # another served config for this arm (another layout of the same model)
        base = json.loads(Path(e.pop("config")).read_text())
    cfg = json.loads(json.dumps(base))
    for k in [k for k in e if k.startswith("cfg.")]:   # cfg.KEY=VALUE: a top-level config entry (VALUE as JSON)
        v = e.pop(k)
        try:
            cfg[k[4:]] = json.loads(v)
        except ValueError:
            cfg[k[4:]] = v
    if "exe" in e:
        cfg["exe"] = e.pop("exe")
    args = scrub_args(list(base["args"]))
    for flag in [f for f in e.pop("drop", "").split(";") if f]:
        args = drop_arg(args, flag)
    if "xargs" in e:
        extra = e.pop("xargs").split(";")
        for x in extra:
            if x.startswith("--"):
                args = drop_arg(args, x)
        args += extra
    cfg["args"] = args
    cfg["expert_profile_save"] = False   # nor the server's own save of what the tier learned (#477), which the next
                                         # arm would start from
    cenv = dict(cfg.get("env") or {})
    for k, v in list(e.items()):
        if v == "-":
            cenv.pop(k, None)
            e.pop(k)
        else:
            cenv[k] = v
    cfg["env"] = cenv
    cfg["port"] = port
    cfg["log"] = str(log)
    return cfg, e


def wait_engine(port: int, proc, log: Path) -> None:
    """wait_ready, but a start the engine refuses ends the arm: the server starts its engine again after a failed
    start, so a second "engine started" line in its log before it is ready means the first start failed."""
    import threading as _t
    done = _t.Event()
    failed: list[str] = []

    def watch() -> None:
        while not done.wait(5):
            try:
                text = log.read_text(errors="replace")
            except OSError:
                continue
            if text.count("engine started:") > 1:
                words = ("error", "needs", "does not fit", "FATAL")
                tail = [ln for ln in text.splitlines() if "xestrata" in ln and any(w in ln for w in words)]
                failed.append(tail[-1] if tail else "the engine started twice")
                proc.terminate()
                return
    w = _t.Thread(target=watch, daemon=True)
    w.start()
    try:
        wait_ready(port, proc)
    except (RuntimeError, TimeoutError):
        if failed:
            raise RuntimeError(f"the engine's start failed: {failed[0]}") from None
        raise
    finally:
        done.set()


def run_turn(port: int, tag: str, msgs: list[dict], max_new: int, seed: int) -> dict:
    t0 = time.time()
    r = post(port, msgs, max_new, seed)
    wall = time.time() - t0
    t = r.get("timings", {}) or {}
    msg = ((r.get("choices") or [{}])[0].get("message") or {})
    calls = [{k: v for k, v in c.items() if k != "id"} for c in (msg.get("tool_calls") or [])]   # ids are random
    text = (msg.get("reasoning_content") or "") + "\x00" + (msg.get("content") or "") + "\x00" + \
        json.dumps(calls, sort_keys=True)
    return {"turn": tag, "decode": t.get("predicted_per_second"), "prompt_n": t.get("prompt_n"),
            "cache_n": t.get("cache_n"), "prompt_ms": t.get("prompt_ms"), "prompt": t.get("prompt_per_second"),
            "decode_ms": t.get("predicted_ms"), "n": r.get("usage", {}).get("completion_tokens"), "wall": wall,
            # the reply's hash: arms that should give the same text (same seed, same bits) can be checked for it
            "text_sha": hashlib.sha256(text.encode()).hexdigest()[:16]}


def is_long(msgs: list[dict], small: int) -> bool:
    """Whether a turn's new text (its last tool result) is longer than `small` tokens, at ~3.5 characters a token."""
    return len(msgs[-1].get("content") or "") > small * 3.5


def run_arm(port: int, plan: list[list[tuple[str, list[dict]]]], max_new: int, seed: int, rnd: int, name: str,
            out, res: dict, barrier_small: int = 0) -> float:
    """Every chat's turns in order, the chats at once (one thread each); returns the wall time of the whole plan.
    barrier_small > 0: each chat first runs its turns up to its last long one (a tool result of more than that many
    tokens), then all chats wait for each other and run their short turns together - the steady state of agents on long
    cached conversations, without one chat's long reads in the other's short turns."""
    lock = threading.Lock()
    errors: list[BaseException] = []
    bar = threading.Barrier(len(plan)) if barrier_small > 0 else None

    def chat(ci: int, work: list[tuple[str, list[dict]]]) -> None:
        cut = 0
        if bar is not None:
            longs = [i for i, (_, m) in enumerate(work) if is_long(m, barrier_small)]
            cut = longs[-1] + 1 if longs else 0
        try:
            for i, (tag, msgs) in enumerate(work):
                if bar is not None and i == cut:
                    bar.wait()
                row = dict(run_turn(port, tag, msgs, max_new, seed + ci), round=rnd, arm=name, chat=ci)
                with lock:
                    out.write(json.dumps(row) + "\n")
                    out.flush()
                    res[name].setdefault(tag, []).append(row)
                    pm = row["prompt_ms"]
                    print(f"  [{ci}] {tag:16s} decode {row['decode']} tok/s  prompt {row['prompt_n']} new of "
                          f"{(row['prompt_n'] or 0) + (row['cache_n'] or 0)} in {pm} ms", flush=True)
            if bar is not None and cut >= len(work):
                bar.wait()
        except BaseException as ex:   # noqa: BLE001 - reported after the join
            errors.append(ex)
            if bar is not None:
                bar.abort()

    t0 = time.time()
    th = [threading.Thread(target=chat, args=(i, w)) for i, w in enumerate(plan)]
    for x in th:
        x.start()
    for x in th:
        x.join()
    if errors:
        raise errors[0]
    return time.time() - t0


def summary(arms: list[tuple[str, dict]], res: dict, walls: dict, tags: list[str], small: int) -> None:
    first = arms[0][0]

    def per_turn(name: str, tag: str, key: str = "decode") -> float:
        v = [x[key] for x in res[name].get(tag, []) if x.get(key)]
        return statistics.mean(v) if v else float("nan")

    def med(xs: list[float]) -> float:
        xs = [x for x in xs if x == x]
        return statistics.median(xs) if xs else float("nan")

    print(f"\nper arm (per-turn ratios to {first}: mean over rounds per turn, then the median over turns):")
    for name, _ in arms:
        rows = [x for v in res[name].values() for x in v]
        srows = [x for x in rows if x.get("prompt_ms") is not None and (x["prompt_n"] or 0) <= small
                 and (x["cache_n"] or 0) > 0]
        short = [x["prompt_ms"] for x in srows]
        sdec = med([x["decode"] for x in srows if x.get("decode")])
        gen = sum(x["n"] or 0 for x in rows)
        dec = med([per_turn(name, t) for t in tags])
        wall = statistics.mean(walls[name]) if walls[name] else float("nan")
        line = (f"  {name:12s} decode {dec:6.1f} tok/s  short turns: prompt {med(short):6.0f} ms, decode {sdec:6.1f} "
                f"tok/s (n={len(short)})  "
                f"whole plan {wall:6.0f} s, {gen / max(1, len(walls[name])) / wall:5.1f} generated tok/s")
        if name != first:
            ratios = [per_turn(name, t) / per_turn(first, t) for t in tags]
            ratios = [r for r in ratios if r == r]
            if ratios:
                line += (f"  x{statistics.median(ratios):.3f} (x{min(ratios):.2f}..x{max(ratios):.2f}, "
                         f"{sum(r > 1 for r in ratios)}/{len(ratios)} faster)")
        print(line)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("arms", nargs="+")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--max-turns", type=int, default=0, help="only the first N turns of each session (0: all)")
    ap.add_argument("--sessions", default="", help="comma-separated session names (default: all)")
    ap.add_argument("--chats", type=int, default=1, help="run the sessions as N chats at once (dealt round robin)")
    ap.add_argument("--small", type=int, default=1024, help="a turn reading at most this many new tokens is short")
    ap.add_argument("--barrier", action="store_true",
                    help="the chats' short turns start together, after every chat's long reads")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--log", default="agent_turns_bench.jsonl")
    ap.add_argument("--keep-logs", default=tempfile.gettempdir(), help="folder for each arm's engine log")
    a = ap.parse_args()
    base = json.loads(Path(a.config).read_text())
    arms = []
    for s in a.arms:
        name, _, kv = s.partition(":")
        arms.append((name, dict(x.split("=", 1) for x in kv.split(",") if x)))
    sess = sessions([x for x in a.sessions.split(",") if x] or None)
    if a.max_turns:
        sess = [(n, ts[:a.max_turns]) for n, ts in sess]
    plan: list[list[tuple[str, list[dict]]]] = [[] for _ in range(max(1, a.chats))]
    for i, (_, ts) in enumerate(sess):
        plan[i % len(plan)].extend(ts)
    tags = [t for _, ts in sess for t, _ in ts]
    out = open(a.log, "a")
    res: dict = {n: {} for n, _ in arms}
    walls: dict = {n: [] for n, _ in arms}
    for rnd in range(a.rounds):
        for name, env in (arms if rnd % 2 == 0 else arms[::-1]):
            log = Path(a.keep_logs) / f"agent_turns_{name}_r{rnd}.log"
            log.unlink(missing_ok=True)
            cfg, penv = arm_config(base, env, a.port, log)
            cpath = Path(tempfile.gettempdir()) / f"agent_turns_{name}.json"
            cpath.write_text(json.dumps(cfg, indent=1))
            proc = start_server(cpath, a.port, dict(os.environ, **penv))
            try:
                t0 = time.time()
                wait_engine(a.port, proc, log)
                print(f"round {rnd} {name}: ready in {time.time() - t0:.0f} s (engine log {log})", flush=True)
                walls[name].append(run_arm(a.port, plan, a.max_new, a.seed, rnd, name, out, res,
                                           a.small if a.barrier else 0))
            except RuntimeError as ex:
                print(f"round {rnd} {name}: {ex}", flush=True)
            finally:
                stop_server(proc)
    summary(arms, res, walls, tags, a.small)
    return 0


if __name__ == "__main__":
    sys.exit(main())
