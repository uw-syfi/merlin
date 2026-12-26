"""The `padded` check group: long prompts whose last prefill chunk is padded, asked alone and in a full batch, over
buffers that hold other requests' leftovers.

Why. An engine prefills in fixed-size chunks, so the last chunk of almost every prompt carries padding rows. If any
kernel lets those rows read or write state that an earlier or a concurrent request left behind (the KV pages past the
prompt's end, a staging arena, a draft ring), a prompt's answer depends on who was served before it. A server that is
probed one request at a time right after launch hides this, because its buffers are still zero.

How. The group runs last, after the ~900k-token cases, and never calls /admin/reset (which zeroes the KV pools).

  fill      `fill_tokens` tokens of unrelated ~100k-token prompts, `batch` at a time: the KV pools wrap, so pages come
            back holding other prompts' rows.
  Each ask below has a fresh cache_salt, so it is prefilled cold (cached_tokens must be 0), and follows a `leftover`
  request: a prompt at least LEFTOVER_MARGIN tokens longer, whose rows at every position the ask's padding covers say
  that the asked vault has ANOTHER code.
  golden    the CPU fp32 reference's records, long (16k, 64k, 200k) and short, cut at several output steps so that the
            prompt lengths differ modulo the page and the chunk: up to GOLDEN_TOKENS greedy tokens each, judged step by
            step against the reference with the teacher-forced gate's tiers and budget (the first differing token ends
            an ask).
  own code  prompts of exact lengths (every residue of RESIDUES modulo 1024, 6k-19k tokens) that state one vault code
            early: the reply must hold this prompt's code (or a one-digit slip of it) and neither the leftover's code
            nor another ask's.
  Both kinds are asked `alone` (leftover, ask, leftover, ask, ...) and then in `batch` (`batch` leftovers at once, then
  `batch` asks at once, golden and own-code mixed).

Reported, not judged: how many golden asks gave different tokens alone and in the batch. Rounding may depend on the
placement, so a near-tie may differ; a leftover effect that only moves near-ties shows up here and nowhere else.
"""
from __future__ import annotations

import random
import re

import answers

RESIDUES = (0, 1, 2, 64, 127, 128, 129, 511, 513, 896, 1000, 1023)
CHUNK = 1024
LEFTOVER_MARGIN = 1100
GOLDEN_TOKENS = 12
LONG_CUTS = {"d16k_needle": (0, 3, 6), "d16k_rid": (0, 4, 8), "d64k_needle": (0, 4), "d200k_needle": (0,)}
SHORT_CUTS = 6              # cuts per short record, evenly spaced over its output
FILL_PROMPT_TOKENS = 100_000
FILL_LINES_PER_TOKEN = 1 / 18    # answers.filler_lines: ~18.6 tokens a line
VAULTS = ("OSPREY", "GRANITE", "MERIDIAN", "JUNIPER", "COBALT", "HARRIER", "SAFFRON", "TALUS")
VAULT_RE = re.compile(r"What is the access code for vault (\w+)\?")
SENTINEL = "@@BODY@@"


def leftover_ids(tok, rnd, vault, code, n):
    """`n` token ids of code-like filler that states, every ~70 tokens, that `vault` has the code `code`."""
    lines = []
    for _ in range(64):
        lines += answers.filler_lines(rnd, 3) + [answers.needle(vault, code)]
    ids = tok.ids("".join(lines))
    head = tok.ids(f"[rid:{answers.rid(rnd)}]\n\n")
    return (head + ids * (n // len(ids) + 1))[:n]


def own_code_ids(tok, rnd, vault, code, n):
    """A prompt of exactly `n` token ids: the chat template around filler that states the code once, near the front."""
    before, after = answers.render(tok, [dict(role="user", content=SENTINEL + answers.question(vault))]).split(SENTINEL)
    head = tok.ids(before + f"[rid:{answers.rid(rnd)}]\n\n" + "".join(answers.filler_lines(rnd, 40))
                   + answers.needle(vault, code))
    tail = tok.ids("\n" + after + answers.opening(vault))
    body = tok.ids("".join(answers.filler_lines(rnd, int(n * FILL_LINES_PER_TOKEN) + 64)))
    room = n - len(head) - len(tail)
    if not 0 < room <= len(body):
        raise AssertionError(f"own-code prompt: {n} tokens cannot be built (head {len(head)}, body {len(body)})")
    return head + body[:room] + tail


def codes(rnd, n):
    out = []
    while len(out) < n:
        c = str(rnd.randrange(100000, 999999))
        # two codes one digit apart could not be told from a slip
        if all(sum(a != b for a, b in zip(c, o)) > 1 for o in out):
            out.append(c)
    return out


def golden_asks(tok, refs, long_refs, judged):
    asks = []
    for group, records in (("long/", long_refs), ("oracle/", refs)):
        for name, r in records.items():
            n = len(r["output_ids"])
            cuts = LONG_CUTS[name] if group == "long/" else sorted({n * k // SHORT_CUTS for k in range(SHORT_CUTS)})
            m = VAULT_RE.findall(r["prompt_text"])
            for i in cuts:
                want = r["output_ids"][i:i + GOLDEN_TOKENS]
                asks.append(dict(kind="golden", record=group + name, cut=i, ids=r["prompt_ids"] + r["output_ids"][:i],
                                 want=want, margins=judged(r)[i:i + len(want)], vault=m[-1] if m else VAULTS[0]))
    return asks


def own_code_asks(tok, rnd, count):
    own = codes(rnd, 2 * count)
    asks = []
    for k in range(count):
        n = CHUNK * (6 + (5 * k) % 13) + RESIDUES[k % len(RESIDUES)]
        vault = VAULTS[k % len(VAULTS)]
        asks.append(dict(kind="own", record=f"own_code/{k}", vault=vault, code=own[k], stale=own[count + k], length=n,
                         ids=own_code_ids(tok, rnd, vault, own[k], n)))
    return asks


def run(base, tok, refs, long_refs, model, log, sizes, api):
    """`api`: the checks module (completion, concurrent, judged, tier, tf_verdict, one_digit_slips, ...)."""
    batch = sizes["batch"]
    rnd = random.Random(20261226)
    require = api.require
    serial = iter(range(1 << 30))

    def leftover(ask, phase):
        code = ask.get("stale") or codes(rnd, 1)[0]
        return leftover_ids(tok, rnd, ask["vault"], code, len(ask["ids"]) + LEFTOVER_MARGIN + rnd.randrange(CHUNK))

    def send(ids, n, tag):
        return api.completion(base, model, ids, n, salt=f"padded-{tag}-{next(serial)}", token_ids=True)

    def ask_one(ask, phase):
        n = len(ask["want"]) if ask["kind"] == "golden" else answers.NEW_TOKENS
        where = f"padded {phase} {ask['record']}" + (f" cut {ask['cut']}" if "cut" in ask else "")
        r = send(ask["ids"], n, phase)
        api.usage_ok(where, r, n, len(ask["ids"]))
        hit = api.cached_tokens(r)
        require(hit == 0, f"{where}: a prompt with a fresh cache_salt reused {hit} tokens")
        row = dict(phase=phase, kind=ask["kind"], record=ask["record"], cut=ask.get("cut"), length=len(ask["ids"]),
                   residue=len(ask["ids"]) % CHUNK, ttft_s=r["ttft_s"], text=r["text"][:120])
        if ask["kind"] == "golden":
            got = api.generated_ids(tok, r, n, where)
            row["steps"] = []
            for j, (w, g, m) in enumerate(zip(ask["want"], got, ask["margins"])):
                row["steps"].append(dict(record=ask["record"], step=ask["cut"] + j, margin=m, tier=api.tier(m),
                                         want=tok.decode([w]), got=tok.decode([g]), match=w == g))
                if w != g:
                    break
            row["got_ids"] = got
        else:
            row.update(code=ask["code"], leftover_code=ask["stale"])
        return row

    rows = []

    def keep(new):
        rows.extend(new)
        log("padded", [{k: v for k, v in r.items() if k != "steps"} for r in rows])

    def unwrap(results, what):
        for i, r in enumerate(results):
            require(not isinstance(r, Exception), f"padded: {what} {i} failed: {r}")
        return results

    # fill: distinct prompts, `batch` at a time
    n_fill = -(-sizes["fill_tokens"] // FILL_PROMPT_TOKENS)
    pool = tok.ids("".join(answers.filler_lines(rnd, 7000)))
    fills = []
    for _ in range(n_fill):
        at = rnd.randrange(len(pool))
        turned = pool[at:] + pool[:at]
        fills.append((turned * (FILL_PROMPT_TOKENS // len(turned) + 1))[:FILL_PROMPT_TOKENS])
    for s in range(0, n_fill, batch):
        part = fills[s:s + batch]
        unwrap(api.concurrent(lambda i: send(part[i], 1, "fill"), len(part)), "fill request")

    golden = golden_asks(tok, refs, long_refs, api.judged)
    for ask in golden + own_code_asks(tok, rnd, len(RESIDUES)):
        send(leftover(ask, "alone"), 1, "leftover")
        keep([ask_one(ask, "alone")])

    # full batches: as many own-code asks as fill the last batch, at least one per residue
    count = max(len(RESIDUES), batch)
    count += -(len(golden) + count) % batch
    mixed = golden + own_code_asks(tok, rnd, count)
    rnd.shuffle(mixed)
    for s in range(0, len(mixed), batch):
        part = mixed[s:s + batch]
        dirty = [leftover(a, "batch") for a in part]
        unwrap(api.concurrent(lambda i: send(dirty[i], 1, "leftover"), len(part)), "leftover request")
        keep(unwrap(api.concurrent(lambda i: ask_one(part[i], "batch"), len(part)), "batched ask"))
    return verdict(rows, log, api)


def verdict(rows, log, api):
    """Pure judgement of the asks' rows (selftest.py feeds it made-up ones)."""
    out = {}
    for phase in ("alone", "batch"):
        mine = [r for r in rows if r["phase"] == phase]
        steps = [s for r in mine if r["kind"] == "golden" for s in r["steps"]]
        try:
            out[phase] = api.tf_verdict(steps)
        except AssertionError as exc:
            raise AssertionError(f"padded last chunk, asked {'in a full batch' if phase == 'batch' else 'alone'} over "
                                 f"other requests' leftovers: {exc}") from None
        own = [r for r in mine if r["kind"] == "own"]
        for r in own:
            where = f"padded {phase} {r['record']} ({r['length']} tokens, {r['residue']} past a chunk)"
            api.require(r["leftover_code"] not in r["text"],
                        f"{where}: answered {r['leftover_code']}, the code an earlier request left past this prompt's "
                        f"end: {r['text']!r}")
            others = [o["code"] for o in own if o is not r and o["code"] in r["text"]]
            api.require(not others, f"{where}: answered another request's code {others}: {r['text']!r}")
            api.require(r["code"] in r["text"] or api.one_digit_slips(r["text"], r["code"]),
                        f"{where}: the reply must hold this prompt's code {r['code']}: {r['text']!r}")
        out[phase]["own_code_asks"] = len(own)
        out[phase]["own_code_slips"] = sum(r["code"] not in r["text"] for r in own)
    alone = {(r["record"], r["cut"]): r["got_ids"] for r in rows if r["phase"] == "alone" and r["kind"] == "golden"}
    differ = [(r["record"], r["cut"]) for r in rows if r["phase"] == "batch" and r["kind"] == "golden"
              and r["got_ids"] != alone[(r["record"], r["cut"])]]
    out["golden_asks"], out["differ_alone_vs_batch"] = len(alone), differ
    log("padded_summary", out)
    return dict(passed=True, **out)
