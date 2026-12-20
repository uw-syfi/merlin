"""Test-only stand-ins for the P/D pools' engines (plan 57) over the engine's real host allocator (state.Alloc).

A functional token model whose every output depends on the KV the request attends:
- the "KV" of position p is v_p = FNV chain of the tokens [0, p] (prompt_key) with the token itself; a block row
  encodes (v_p, token) as bytes in BF16 elements (exact), so a pd_record of the stub is a real record (pd_record
  schema, the wire format, the arenas) whose content can be checked;
- the "state" (GDN) of a request at c is v_{c-1} (its chain);
- the next token after a sequence S at output index i is model_token(chain(S), sum_{p < |S| - 1} v_p mod 2^31, u_i,
  i): the chained key AND the sum over every earlier position's KV. A block that is missing, misplaced, stale or
  taken from another lineage (prefix cache restore, export, arena, import, decode retention) changes the stream.
`pd_expected` is the stream the service must produce (greedy or sampled with the scheduler's uniforms).

`FakePDPrefillEngine` (FakeEngine + plan 48's window step + export): every rank stores every group's KV (like
FakeEngine's bits), y1 at output 0 with the request's output-0 uniform, d1 the exact greedy guess of output 1 unless
fake_accept says the draft is wrong. Its pd_record has kv layers "0" and "mtp", state gdn.0.ssm / gdn.0.conv.
`FakePDDecodeEngine`: plan 48's import API (Engine.import_request) into its own shard's blocks (each rank stores
only its group's blocks of its KV shard, as the device), the decode step with MTP k (rows [next_tok, d1 .. dk],
real or forced acceptance), the per-row uniforms, and one gloo all_reduce per step for the chained key (tp rank 0)
and the per-shard KV sums (the tp ranks < kv_shards): the cross-core dependency of the real engine's collectives.
`FakePDConfig` reports every engine kwarg back (check_engine_report).
"""

from __future__ import annotations

import collections
import random
import time
from dataclasses import dataclass
from types import SimpleNamespace

import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import pd_record as PR
from merlin.serving.qwen3_8_flash_next.neuron.engine.state import BLOCK, Alloc
from merlin.serving.qwen3_8_flash_next.service.profiles import AgentXFP8Profile

from .fake_engine import (MASK, TEXT_CFG, UNIT_BYTES, FakeConfig, FakeEngine, _mix, fake_accept, fake_token,
                          prompt_key)

M31 = (1 << 31) - 1
KMUL = 0x9E3779B97F4A7C15
BASIS = prompt_key([])
LAYERS = ("0", "mtp")
HEAD, IDX = PR.HEAD_DIM, PR.IDX_DIM


def chain(key: int, tok: int) -> int:
    return prompt_key([tok], key)


def salt(u) -> int:
    return 0 if not u else _mix(int(u * (1 << 53)))


def model_token(c: int, s: int, u, i: int) -> int:
    return fake_token(c ^ ((s * KMUL) & MASK) ^ salt(u), i)


def uniform(key: str, i: int) -> float:
    """AgentXScheduler.sampling / PDDecodeScheduler's uniform of output index i ("s<seed>" or "r<rid>")."""
    return random.Random(f"{key}:{i}").random()


def pd_expected(prompt, max_new: int, skey: str | None = None) -> list[int]:
    """The tokens of a request (skey None: greedy; else sampled with the uniforms of key skey)."""
    c, s, last = BASIS, 0, None
    for t in prompt:
        if last is not None:
            s = (s + (last & M31)) & M31
        c = chain(c, t)
        last = c
    out = []
    for i in range(max_new):
        y = model_token(c, s, uniform(skey, i) if skey else None, i)
        out.append(y)
        s = (s + (c & M31)) & M31
        c = chain(c, y)
    return out


def _bytes_row(v: int, tok: int, n: int = HEAD) -> list:
    return [(v >> (8 * b)) & 255 for b in range(8)] + [(tok >> (8 * b)) & 255 for b in range(4)] + [0] * (n - 12)


def _parse_row(row) -> tuple[int, int]:
    b = [int(x) for x in row[:12].tolist()]
    return sum(b[i] << (8 * i) for i in range(8)), sum(b[8 + i] << (8 * i) for i in range(4))


def _state_arrays(key: int, c1: int) -> dict:
    ssm = torch.zeros(16, dtype=torch.float32)
    ssm[:12] = torch.tensor(_bytes_row(key, c1, 12), dtype=torch.float32)
    return {"gdn.0.ssm": ssm, "gdn.0.conv": torch.full((4,), float(c1 % 251), dtype=torch.float32)}


def _parse_state(arrays: dict) -> int:
    return _parse_row(arrays["gdn.0.ssm"])[0]


def fake_geometry(kv_shards: int) -> dict:
    rows = dict(k=[[BLOCK, 1, HEAD], "bfloat16"], v=[[BLOCK, 1, HEAD], "bfloat16"],
                comp=[[PR.GPB, IDX], "bfloat16"], raw=[[IDX], "bfloat16"])
    return dict(kv_shards=kv_shards, kv_layers=list(LAYERS), kv_rows={L: rows for L in LAYERS},
                state=[["gdn.0.conv", [4], "float32"], ["gdn.0.ssm", [16], "float32"]])


def build_record(rank_info: dict, r, c0: int, c1: int, vals, key: int, meta: dict | None):
    """pd_record (meta, arrays) of [c0, c1) for TP rank rank_info["tp_rank"]: vals(p) -> (v_p, token) | None."""
    t, S = rank_info["tp_rank"], rank_info["kv_shards"]
    shard = t % S
    jb = PR.owned_blocks(c0, c1, shard, S)
    k = torch.zeros(len(jb), BLOCK, 1, HEAD, dtype=torch.bfloat16)
    for n, j in enumerate(jb):
        for i in range(BLOCK):
            p = j * BLOCK + i
            if c0 <= p < c1:
                x = vals(r, p)
                if x is not None:
                    k[n, i, 0] = torch.tensor(_bytes_row(*x), dtype=torch.bfloat16)
    pos = PR.open_positions(c1, shard, S)
    keys = torch.zeros(len(pos), IDX, dtype=torch.bfloat16)
    for n, p in enumerate(pos):
        x = vals(r, p)
        if x is not None:
            keys[n] = torch.tensor(_bytes_row(*x, IDX), dtype=torch.bfloat16)
    arrays = {}
    for L in LAYERS:
        arrays[f"kv.{L}.blocks"] = torch.tensor(jb, dtype=torch.int64)
        arrays[f"kv.{L}.k"] = k.clone()
        arrays[f"kv.{L}.v"] = k.clone()
        arrays[f"kv.{L}.comp"] = torch.zeros(len(jb), PR.GPB, IDX, dtype=torch.bfloat16)
        arrays[f"raw.{L}.pos"] = torch.tensor(pos, dtype=torch.int64)
        arrays[f"raw.{L}.keys"] = keys.clone()
    arrays.update(_state_arrays(key, c1))
    m = dict(version=PR.VERSION, rid=r.rid, session=None, c0=c0, c1=c1, y1=r.next_tok, drafts=list(r.drafts),
             ngram_ctx=list(r.ngram_ctx), temperature=0.0, top_k=0, top_p=1.0, seed=0, tp=rank_info["tp"],
             kv_shards=S, tp_rank=t)
    m.update(meta or {})
    return m, arrays


class FakePDConfig(FakeConfig):
    """FakeConfig plus the P/D engine kwargs; to_dict reports every kwarg it was built with."""

    def __init__(self, **kw):
        base = {k: v for k, v in kw.items() if k in FakeConfig.__init__.__code__.co_varnames}
        super().__init__(**base)
        self.kw = dict(kw)
        self.prefill_varlen = kw.get("prefill_varlen", "off")
        self.prefill_window = kw.get("prefill_window", 512)
        self.pd_mtp = bool(kw.get("pd_mtp", False))
        self.kv_sink = bool(kw.get("kv_sink", False))

    def to_dict(self):
        return dict(super().to_dict(), **self.kw)


# ---------------------------------------------------------------------------------------------- prefill stand-in
class FakePDPrefillEngine(FakeEngine):
    EXPORT_CHUNK = 64  # blocks per export gather (pd_export.CHUNK); tests of export rounds set fewer

    def __init__(self, ecfg, rank, world, **kw):
        super().__init__(ecfg, rank, world, **kw)
        self.tp = ecfg.tp
        self.tp_rank = rank % self.tp
        self.kv_shards = ecfg.kv_shards
        self.kv_shard = self.tp_rank % self.kv_shards
        self.window = ecfg.prefill_window
        self.vals = [dict() for _ in range(self.n_groups)]  # group -> global block -> [(v, tok) | None] * 32
        self.host_vals: dict = {}  # group -> hb -> the spilled block's value row (host tier)
        self.exports = 0

    def pd_geometry(self):
        return fake_geometry(self.kv_shards)

    def _val(self, r, p):
        row = self.vals[r.group].get(r.blocks[p // BLOCK])
        return None if row is None else row[p % BLOCK]

    # ---- host tier: the per-position values travel with their blocks (FakeEngine moves the lineage bits)
    def _host_copy(self, group, gb, hb):
        super()._host_copy(group, gb, hb)
        row = self.vals[group].get(gb)
        self.host_vals.setdefault(group, {})[hb] = None if row is None else list(row)

    def host_free(self, group, hbs, hss):
        super().host_free(group, hbs, hss)
        hv = self.host_vals.setdefault(group, {})
        for hb in hbs:
            hv.pop(hb, None)

    def new_request_host(self, group, rid, prefix):
        r = super().new_request_host(group, rid, prefix)
        hv, vals = self.host_vals.setdefault(group, {}), self.vals[group]
        rows = [(gb, hv.get(hb)) for hb, gb in zip(prefix.hbs, r.blocks)]  # the host side is read now

        def fill():
            for gb, row in rows:
                if row is None:
                    vals.pop(gb, None)
                else:
                    vals[gb] = list(row)

        stager = getattr(self, "stager", None)
        if stager is not None and (not self.stager_local or group == self.own):  # deferred like the bits: no values
            for gb, _ in rows:  # in the fresh blocks until the pieces run (plan 111's group-local stager: its own)
                vals.pop(gb, None)
            stager.add(fill, group=group)
        else:
            fill()
        return r

    def _write(self, r, p, v, tok):
        gb = r.blocks[p // BLOCK]
        if self._dq_gb:  # plan 126: a queued spill copy of gb must have launched (the scheduler's fences)
            self._dq_check_write(r.group, gb)
        row = self.vals[r.group].setdefault(gb, [None] * BLOCK)
        if p % BLOCK == 0:
            row[:] = [None] * BLOCK
        row[p % BLOCK] = (v, tok)

    def prefill_windows(self, windows, C=None, keep=False, hold=(), advance=True, read=True, follow=None,
                        sampling=None, between=None):
        assert len(windows) == self.n_groups and advance and read
        out, res = self._pw_writes(windows, C, follow, sampling)
        self._pw_outputs(res)
        self.forwards.append(self._pw_forward(C))
        self._pw_between(between)
        return out, {}

    CARRY_REGIONS = 16  # plan 172's pacing: the target's region launches when REGIONS is None

    def prefill_region_count(self, C) -> int:
        """Engine.prefill_region_count: the forward's region launches (plan 172's pacing)."""
        return self.REGIONS if self.REGIONS is not None else self.CARRY_REGIONS

    def _ctx_bucket(self, n: int) -> int:
        return next((c for c in sorted(self.ecfg.context_buckets) if c >= n), max(self.ecfg.context_buckets))

    @staticmethod
    def _pw_outputs(res) -> None:
        for r, y1, drafts in res:
            if y1 is not None:
                r.next_tok = y1
            if drafts is not None:
                r.drafts = drafts

    def _pw_writes(self, windows, C, follow, sampling):
        """The step's KV writes (in launch order) and its outputs: (per group per window ids, [(req, y1, drafts)])."""
        t0 = time.perf_counter()
        T = max(self.ecfg.prefill_buckets)
        W = T // self.window
        follow, sampling = follow or {}, sampling or {}
        out, ends = [], {}
        for g, wins in enumerate(windows):
            assert len(wins) == W, (len(wins), W)
            seen, og = [], []
            for w, it in enumerate(wins):
                if it is None:
                    og.append(None)
                    continue
                r, chunk = it
                assert r.group == g and 0 < len(chunk) <= self.window, (r.rid, len(chunk))
                if seen and seen[-1] is r:
                    assert len(wins[w - 1][1]) == self.window, "a continued chunk follows a short window"
                else:
                    assert r not in seen, f"request {r.rid}'s chunks are not consecutive windows"
                seen.append(r)
                al = self.allocs[g]
                al.ensure_blocks(r, r.seq_len + len(chunk))
                al.assert_writable(r, r.seq_len, r.seq_len + len(chunk))
                for t in chunk:
                    r.key = chain(r.key, t)
                    self._write(r, r.seq_len, r.key, t)
                    self._kv_write(r, r.seq_len, r.seq_len + 1, t)
                    r.seq_len += 1
                r.ngram_ctx = (r.ngram_ctx + list(chunk))[-2:]
                ends[r.rid] = (r, g, w)
                og.append(fake_token(r.key ^ 2, r.seq_len))
            out.append(og)
        res = []
        for rid, (r, g, w) in ends.items():
            if follow.get(rid) is not None:
                res.append((r, None, []))  # a mid-prompt chunk: no y1, no drafts
                continue
            s = 0
            for p in range(r.seq_len - 1):
                x = self._val(r, p)
                assert x is not None, f"request {rid}: no KV at position {p} (prefix restore lost it)"
                s = (s + (x[0] & M31)) & M31
            samp = sampling.get(rid)
            u = samp[3] if samp is not None and samp[0] > 0 else None
            y1 = model_token(r.key, s, u, 0)
            out[g][w] = y1
            drafts = None
            if self.ecfg.pd_mtp:
                d1 = model_token(chain(r.key, y1), (s + (r.key & M31)) & M31, None, 1)
                drafts = [d1 if fake_accept(r.key, 0) else d1 ^ 1]
            res.append((r, y1, drafts))
        self.launches += 2
        for name in ("fake_prefill", "fake_head"):  # Engine.run_regions' per-region hooks: progress, region_trace
            if getattr(self, "progress", None) is not None:
                self.progress(name)
            if getattr(self, "region_trace", None) is not None:
                self.region_trace.append(("R", "prefill", len(self.region_trace), name, t0, time.perf_counter()))
        self._record(dict(op="prefill", T=T, items=[[None if it is None else [it[0].rid, len(it[1])] for it in w]
                                                   for w in windows]))
        return out, res

    def _pw_forward(self, C) -> dict:
        T = max(self.ecfg.prefill_buckets)
        return dict(phase="prefill", L=1, T=T, C=C, B=1, rows=T, n_regions=1, wall_ms=0.0, launch_ms=0.0, wait_ms=0.0,
                    t0=time.perf_counter())

    def _pw_between(self, between) -> None:
        self.pw_n = getattr(self, "pw_n", 0) + 1  # prefill_windows calls; bcalls: between calls in this one
        self.bcalls = 0
        if between is not None:  # after the step's writes (a block reused by this step would show in the export); in
            # pieces, as Engine.prefill_windows runs them between its region launches; BETWEEN_MAX: at most this many
            # calls (a step with fewer region launches than the export's pieces: the rest carries / drains)
            self.in_pw = True
            try:
                if self.REGIONS is None:
                    while self.BETWEEN_MAX is None or self.bcalls < self.BETWEEN_MAX:
                        self.bcalls += 1
                        if between() is not True:
                            break
                else:  # Engine.prefill_windows: a piece after each of REGIONS region launches (Engine.launches
                    # counts them), then `while bw.more: bw.step()` (no launch): post_calls counts that loop's
                    # calls, POST_MAX fails a loop that spins (j314)
                    more, post = True, 0
                    for _ in range(self.REGIONS):
                        self.launches += 1
                        if more:
                            self.bcalls += 1
                            more = between() is True
                    st = getattr(self, "stager", None)
                    if st is not None and st.pending:  # a restore outlasted the launches
                        self.post_pending = getattr(self, "post_pending", 0) + 1
                    while more:
                        post += 1
                        assert post <= self.POST_MAX, f"the post-launch loop spun ({post} calls)"
                        self.bcalls += 1
                        more = between() is True
                    self.post_calls_max = max(getattr(self, "post_calls_max", 0), post)
            finally:
                self.in_pw = False

    BETWEEN_MAX = None
    REGIONS = None
    POST_MAX = 2000

    HOST_LAG = 1  # plan 96: a host-sourced export's host job is done this many prefill_windows calls after its begin

    def export_request_begin(self, r, c0=0, meta=None, chunks=None, host=None):
        """Engine.export_request_begin on the stub: the record is built at export_request_finish, from the blocks the
        request then holds (released too early, its export reads another request's KV). chunks: the first round's
        (export_request_more launches the rest; every round is logged in export_rounds as (rid, chunks)). host (plan
        96): {"c_h", "hbs"}: the device chunks cover [c_h, c1) only, and the record's positions [c0, c_h) are read
        from the host tier's values of hbs at the finish (a freed host block fails it: the export hold must keep
        them); logged in host_exports as (rid, c0, c_h, hbs)."""
        from merlin.serving.qwen3_8_flash_next.neuron.engine.pd_export import import_chunks

        n = import_chunks(c0 if host is None else host["c_h"], r.seq_len, self.kv_shards, self.EXPORT_CHUNK)
        b = dict(r=r, c0=c0, meta=meta, blocks=list(r.blocks), n=n, next=0, host=host)
        if host is not None and self._dq_hb:  # plan 126: pd_export's read fence on the host rows
            self._dq_fence_hb(r.group, host["hbs"])
        if host is not None:
            assert c0 % BLOCK == 0 and host["c_h"] % BLOCK == 0 and c0 < host["c_h"] < r.seq_len, (c0, host["c_h"])
            assert len(host["hbs"]) == (host["c_h"] - c0) // BLOCK, (c0, host["c_h"], len(host["hbs"]))
            self.__dict__.setdefault("host_exports", []).append((r.rid, c0, host["c_h"], list(host["hbs"])))
        self.export_request_more(b, n if chunks is None else chunks)
        return b

    def export_request_more(self, b, k):
        """Logs each round in export_rounds as [rid, chunks]: with a `step_tag` (the test harness's scheduler step),
        the launches of one step (export2's final form launches one chunk per piece) merge into its round; a begin's
        empty launch (chunks 0) logs nothing."""
        assert b["r"].blocks == b["blocks"], f"request {b['r'].rid} lost its blocks between export rounds"
        k = min(k, b["n"] - b["next"])
        b["next"] += k
        rounds = self.__dict__.setdefault("export_rounds", [])
        last = self.__dict__.setdefault("_round_at", {})
        rid, tag = b["r"].rid, getattr(self, "step_tag", None)
        if k == 0 and tag is not None:
            return
        if tag is not None and rid in last and last[rid][1] == tag:
            rounds[last[rid][0]][1] += k
        else:
            rounds.append([rid, k])
            last[rid] = (len(rounds) - 1, tag)

    def export_request_read(self, b):
        assert b["r"].blocks == b["blocks"], f"request {b['r'].rid} lost its blocks before a round was read back"

    def export_request_packer(self, b, buf, offset, cap, geom, tick=0, copy_into=False, host_plane=None,
                              host_stage=None):
        """Engine.export_request_packer on the stub (pd_export.ExportPacker's protocol): FakeExportPacker."""
        return FakeExportPacker(self, b, buf, offset, cap, geom, tick)

    def export_request_finish(self, b):
        assert b["r"].blocks == b["blocks"], f"request {b['r'].rid} lost its blocks before its export was read back"
        assert b["next"] == b["n"], f"request {b['r'].rid}: export finished with {b['n'] - b['next']} chunks unlaunched"
        return self.export_request(b["r"], b["c0"], b["meta"], host=b.get("host"))

    def export_request(self, r, c0=0, meta=None, host=None):
        info = dict(tp_rank=self.tp_rank, kv_shards=self.kv_shards, tp=self.tp)
        if r.group != self.own:
            m, _ = build_record(info, r, c0, r.seq_len, lambda *_: None, r.key, meta)
            return dict(m, tp_rank=None), None
        self.exports += 1
        vals = self._val
        if host is not None:  # plan 96: [c0, c_h) from the host tier's values of the export's host blocks
            hv, c_h, hbs = self.host_vals.setdefault(r.group, {}), host["c_h"], host["hbs"]

            def vals(r, p):
                if not c0 <= p < c_h:
                    return self._val(r, p)
                hb = hbs[p // BLOCK - c0 // BLOCK]
                assert hb in hv, f"host block {hb} of request {r.rid}'s export freed under it (no export hold)"
                row = hv[hb]
                return None if row is None else row[p % BLOCK]
        return build_record(info, r, c0, r.seq_len, vals, r.key, meta)


class FakeExportPacker:
    """pd_export.ExportPacker on the stub: ITEMS per launched chunk plus one for the first round's state slot, each
    read in `piece` (at least one per call, more while the budget lasts) asserting that the request still holds its
    blocks; `finish` builds the stub's record and packs it into the extent (pd_wire.pack). Every piece is logged in
    the engine's export_pieces as (rid, items read, items left)."""

    ITEMS = 3
    ITEM_BYTES = 4096  # a device item's bytes in `stats` (plan 96's device-read split; a host row's: UNIT_BYTES)

    def __init__(self, eng, b, buf, offset, cap, geom, tick=0):
        self.eng, self.b, self.buf, self.offset, self.cap, self.geom = eng, b, buf, offset, cap, geom
        self.queued, self.read, self.tick = 0, 0, tick
        # plan 96: the host job of a host-sourced begin, done FakePDPrefillEngine.HOST_LAG prefill_windows calls on
        # (or when joined); its rows: the own shard's blocks of [c0, c_h)
        host, S = b.get("host"), eng.kv_shards
        self.n_host = 0 if host is None else sum(1 for j in range(b["c0"] // BLOCK, host["c_h"] // BLOCK)
                                                 if S == 1 or j % S == eng.kv_shard)
        self.hjob = object() if host is not None else None
        self.hdone = getattr(eng, "pw_n", 0) + eng.HOST_LAG
        self.hstats = dict(rows=0, bytes=0, busy_s=0.0, wait_s=0.0, waits=0, slices=0)
        self.stats = dict(bytes=0)
        self.cancelled = False
        self.ticks = collections.deque([tick])  # each unread item's launch tick (the state slot's: the begin's)
        self.at = collections.deque([self._at()])  # each unread item's launch position (pw_n, between call)
        self.log = eng.__dict__.setdefault("export_pieces", [])
        self.reads = eng.__dict__.setdefault("export_reads", [])  # (rid, launch tick, upto) per item read

    @property
    def items(self) -> int:
        return len(self.ticks)

    def _at(self) -> tuple:
        """Where the stub engine is: (prefill_windows calls, between calls in the last one; -1 once it returned)."""
        e = self.eng
        return getattr(e, "pw_n", 0), getattr(e, "bcalls", -1) if getattr(e, "in_pw", False) else -1

    def _take(self) -> None:
        new = self.b["next"] - self.queued
        self.ticks.extend([self.tick] * (new * self.ITEMS))
        self.at.extend([self._at()] * (new * self.ITEMS))
        self.queued = self.b["next"]

    def queue(self, tick) -> None:
        self.tick = tick
        self._take()

    def pending(self) -> int:
        self._take()
        return self.items

    def ready(self, upto=float("inf")) -> bool:
        self._take()
        return bool(self.ticks) and self.ticks[0] <= upto

    def _item(self, upto) -> None:
        r = self.b["r"]
        assert r.blocks == self.b["blocks"], f"request {r.rid} lost its blocks before a piece was read back"
        self.reads.append((r.rid, self.ticks.popleft(), upto, self.at.popleft(), self._at()))
        self.read += 1
        self.stats["bytes"] += self.ITEM_BYTES

    def piece(self, budget_s: float, upto=float("inf")) -> bool:
        self._take()
        if not self.ready(upto):
            return self.items > 0
        t0, n = time.perf_counter(), 1
        self._item(upto)
        while self.ready(upto) and time.perf_counter() - t0 < budget_s:
            self._item(upto)
            n += 1
        self.log.append((self.b["r"].rid, n, self.items))
        return self.items > 0

    def host_busy(self) -> bool:
        return self.hjob is not None and getattr(self.eng, "pw_n", 0) < self.hdone

    def host_join(self) -> float:
        if self.hjob is None:
            return 0.0
        if self.host_busy():
            self.hstats["waits"] += 1
            self.eng.__dict__["host_joins_waited"] = self.eng.__dict__.get("host_joins_waited", 0) + 1
        self.hjob = None
        self.hstats["rows"] += self.n_host
        self.hstats["bytes"] += self.n_host * UNIT_BYTES
        return 0.0

    def host_cancel(self) -> None:
        self.hjob, self.cancelled = None, True

    def finish(self):
        import hashlib

        from merlin.serving.qwen3_8_flash_next.neuron.engine import pd_wire

        b = self.b
        if b["next"] < b["n"]:  # normally none left: the scheduler's rounds launched them
            self.eng.export_request_more(b, b["n"] - b["next"])
        while self.piece(float("inf")):
            pass
        self.host_join()
        m, arrays = self.eng.export_request_finish(b)
        n = pd_wire.pack(self.buf, self.offset, self.cap, m, arrays, self.geom)
        h = hashlib.sha256()  # (rid, c0) -> (c1, sha256 of the record's arrays) (plan 96's flag on / off comparisons)
        for name in sorted(arrays):
            h.update(name.encode())
            h.update(arrays[name].contiguous().view(torch.uint8).numpy().tobytes())
        self.eng.__dict__.setdefault("record_digests", {})[(b["r"].rid, b["c0"])] = (m["c1"], h.hexdigest())
        return n


# ---------------------------------------------------------------------------------------------- decode stand-in
class FakePDDecodeEngine:
    """Plan 56's decode engine API surface used by pd_decode_sched / pd_rank, over real allocators."""

    def __init__(self, ecfg, rank, world, *, n_groups=None, log=print, collective=None):
        self.ecfg, self.rank, self.world, self.log = ecfg, rank, world, log
        self.n_groups = n_groups or ecfg.dp
        self.tp = ecfg.tp
        self.own = rank // self.tp
        self.tp_rank = rank % self.tp
        self.kv_shards = ecfg.kv_shards
        self.kv_shard = self.tp_rank % self.kv_shards
        self.allocs = [Alloc(ecfg, TEXT_CFG, g) for g in range(self.n_groups)]
        self.vals: dict = {}  # global block (own group, own shard) -> [(v, tok) | None] * 32
        self.raw: dict = {}  # global block -> {(layer, kind): row tensor} as imported (export round trip)
        self.ring: dict = {}  # (global block, position) -> raw key row
        self.state: dict = {}  # slot (own group) -> {name: tensor}
        self.collective = collective  # None: torch.distributed when initialized and world > 1
        self.forwards: list = []
        self.launches = 0
        self.weight_bytes = self.pool_bytes = 0
        self.stats = {"drafted": 0, "accepted": 0, "verify_rows": 0}
        self.imports = 0
        self.lookahead_stats = dict(prepared=0, prep_hit=0, prep_miss=0, unprepared=0, launches=0)

    # ---- the service API
    def alloc(self, g):
        return self.allocs[g]

    def new_request(self, group=0, rid=None, prefix=None):
        r = self.allocs[group].new_request(rid, prefix)
        r.n_out = 0
        return r

    def release(self, r):
        self.allocs[r.group].release(r)

    def warmup(self, shapes, log=None, compile_only=False):
        for s in shapes:  # the decode shapes, and the self-tests' prefill shape (pd_rank.role_shapes)
            assert s[0] == "decode" or (s[0] == "prefill" and s[1:] == (max(self.ecfg.prefill_buckets),
                                                                           min(self.ecfg.context_buckets))), s

    def decode_pool_check(self, log=print):
        """Engine.decode_pool_check's surface: None when off (EngineConfig.decode_pool_check), else a passing report
        over the allocators' blocks (the fake has no pools)."""
        if not getattr(self.ecfg, "decode_pool_check", False):
            return None
        held = [c for a in self.allocs for c in a.free_counts() if c != self.ecfg.num_blocks - a.first_block]
        assert not held, held  # the check overwrites the pools: no block may be held
        return dict(ok=True, s=0.0, rows=24, C=262144, layers={"qsa_cache.L3": dict(blocks=self.ecfg.num_blocks)})

    def warm_copy(self):
        raise AssertionError("the decode pool loads no snapshot copy regions")

    def warm_host(self):
        raise AssertionError("the decode pool has no host tier")

    def host_layout(self):
        return None

    def kv_layout(self):
        return dict(kv_shards=self.kv_shards, num_blocks=self.ecfg.num_blocks)

    def pd_geometry(self):
        return fake_geometry(self.kv_shards)

    # ---- the hand-off
    def _import_book(self, meta, arrays, group, r, rid, prefix):
        a = self.allocs[group]
        c0, c1 = int(meta["c0"]), int(meta["c1"])
        if r is None:
            r = a.new_request(rid, prefix)
        assert r.seq_len == c0, (r.rid, r.seq_len, c0)
        a.ensure_blocks(r, c1)
        a.assert_writable(r, c0, c1)
        if group == self.own:
            assert arrays is not None and meta["tp_rank"] == self.tp_rank, (meta.get("tp_rank"), self.tp_rank)
            jb = arrays["kv.0.blocks"].tolist()
            assert jb == PR.owned_blocks(c0, c1, self.kv_shard, self.kv_shards), jb
        return r

    def _import_rows(self, r, arrays, c0, c1, rows):
        """The record's block rows `rows` (indices into kv.0.blocks) into r's blocks."""
        jb = arrays["kv.0.blocks"].tolist()
        for n in rows:
            j = jb[n]
            gb = r.blocks[j]
            row = self.vals[gb] = [None] * BLOCK
            for i in range(BLOCK):
                if c0 <= j * BLOCK + i < c1:
                    row[i] = _parse_row(arrays["kv.0.k"][n, i, 0])
            self.raw[gb] = {(L, kind): arrays[f"kv.{L}.{kind}"][n].clone()
                            for L in LAYERS for kind in ("k", "v", "comp")}

    def _import_final(self, r, arrays):
        for n, p in enumerate(arrays["raw.0.pos"].tolist()):
            self.ring[(r.blocks[p // BLOCK], p)] = {L: arrays[f"raw.{L}.keys"][n].clone() for L in LAYERS}
        self.state[r.slot] = {k: arrays[k].clone() for k in ("gdn.0.ssm", "gdn.0.conv")}
        self.imports += 1

    @staticmethod
    def _import_host(r, meta):
        r.seq_len, r.next_tok = int(meta["c1"]), int(meta["y1"])
        r.drafts = [int(d) for d in meta["drafts"]]
        r.ngram_ctx = [int(t) for t in meta["ngram_ctx"]]
        r.n_out = 1
        return r

    def import_request(self, meta, arrays, group, r=None, rid=None, prefix=None):
        r = self._import_book(meta, arrays, group, r, rid, prefix)
        if group == self.own:
            c0, c1 = int(meta["c0"]), int(meta["c1"])
            self._import_rows(r, arrays, c0, c1, range(len(arrays["kv.0.blocks"])))
            self._import_final(r, arrays)
        return self._import_host(r, meta)

    def import_stager(self, per_step):
        return FakeImportStager(self, per_step)

    def export_request(self, r, c0=0, meta=None):
        info = dict(tp_rank=self.tp_rank, kv_shards=self.kv_shards, tp=self.tp)
        if r.group != self.own:
            return None, None
        m, arrays = build_record(info, r, c0, r.seq_len, self._val, _parse_state(self.state[r.slot]), meta)
        for n, j in enumerate(arrays["kv.0.blocks"].tolist()):  # imported rows back as they came
            raw = self.raw.get(r.blocks[j])
            if raw is not None:
                for (L, kind), row in raw.items():
                    arrays[f"kv.{L}.{kind}"][n] = row
        for n, p in enumerate(arrays["raw.0.pos"].tolist()):
            ring = self.ring.get((r.blocks[p // BLOCK], p))
            if ring is not None:
                for L in LAYERS:
                    arrays[f"raw.{L}.keys"][n] = ring[L]
        for k, v in self.state[r.slot].items():
            arrays[k] = v.clone()
        return m, arrays

    # ---- decode
    def _val(self, r, p):
        row = self.vals.get(r.blocks[p // BLOCK])
        return None if row is None else row[p % BLOCK]

    def _write(self, r, p, v, tok):
        gb = r.blocks[p // BLOCK]
        self.raw.pop(gb, None)
        row = self.vals.setdefault(gb, [None] * BLOCK)
        row[p % BLOCK] = (v, tok)

    def _allreduce(self, x):
        if self.collective is not None:
            return self.collective(x)
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(x)
        return x

    def decode_step(self, batches, B=None, C=None, trace=False, sampling=None, accept=None, between=None):
        assert not trace
        h = self.decode_launch(batches, sampling=sampling, accept=accept, B=B, C=C)
        if between is not None:  # Engine.decode_step: after the launches (the KV of this batch is read at launch)
            between()
        return self.decode_complete(h)

    # Engine's lookahead halves (plan 68, neuron/engine/decode_lookahead.py): prepare (nothing static here; the
    # counters of a prepared step's use), launch (reads the KV and state the step attends), complete (the collective,
    # the commit and the KV writes)
    def _check_b(self, batches, B) -> None:
        """A decode bucket the caller names (plan 100's pool-wide rung) is one of the engine's and holds every group's
        rows (the real engine pads each group to B: a smaller B would drop rows)."""
        assert B is None or (B in self.ecfg.decode_buckets and B >= max(len(b) for b in batches)), (
            B, [len(b) for b in batches], self.ecfg.decode_buckets)

    def decode_prepare(self, batches, B=None, C=None, pending=None):
        self._check_b(batches, B)
        self.commit_rest()  # plan 141 own-first: the step before's deferred commits precede a prepare
        st = self.lookahead_stats
        st["prepared"] += 1
        return dict(key=[[id(r) for r in b] for b in batches])

    def decode_launch(self, batches, sampling=None, accept=None, prep=None, B=None, C=None):
        self._check_b(batches, B)
        st = self.lookahead_stats
        st["launches"] += 1
        if prep is None:
            st["unprepared"] += 1
        else:
            st["prep_hit" if prep["key"] == [[id(r) for r in b] for b in batches] else "prep_miss"] += 1
        h = self._decode_read(batches, sampling, accept, C)
        self.commit_rest()  # plan 141 own-first: the other groups' commits once the step's reads are issued
        return h

    def decode_complete(self, h):
        return self._decode_commit(h, own_first=True)

    def commit_rest(self) -> None:
        """Plan 141 own-first (Engine.commit_rest's protocol): the deferred commits of the other groups, in order."""
        for fn in self.__dict__.pop("_own_first_rest", None) or ():
            fn()

    def _decode_read(self, batches, sampling, accept, C):
        assert len(batches) == self.n_groups
        k = self.ecfg.mtp_k
        L = k + 1
        nmax = max(len(b) for b in batches)
        assert nmax <= max(self.ecfg.decode_buckets), nmax
        x = torch.zeros(self.n_groups, nmax, 3, dtype=torch.int64)
        for g, reqs in enumerate(batches):
            for b, r in enumerate(reqs):
                al = self.allocs[g]
                al.ensure_blocks(r, r.seq_len + L)
                al.assert_writable(r, r.seq_len, r.seq_len + L)
                assert len(r.drafts) <= k
                if g != self.own:
                    continue
                if self.tp_rank == 0:
                    key = _parse_state(self.state[r.slot])
                    x[g, b, 0], x[g, b, 1] = key & 0xFFFFFFFF, key >> 32
                if self.tp_rank < self.kv_shards:
                    s = 0
                    for j in range(self.kv_shard, -(-r.seq_len // BLOCK), self.kv_shards):
                        for p in range(j * BLOCK, min(r.seq_len, j * BLOCK + BLOCK)):
                            v = self._val(r, p)
                            assert v is not None, f"request {r.rid}: no KV at position {p} (shard {self.kv_shard})"
                            s += v[0] & M31
                    x[g, b, 2] = s & M31
        return dict(batches=batches, x=x, sampling=sampling, accept=accept, C=C, nmax=nmax)

    def _decode_commit(self, h, own_first: bool = False):
        """The step's commits. Plan 141 own-first (`_own_first`, the lookahead read-back only; Engine._chain_commit's
        protocol): the own group commits here; every other group's requests advance seq_len and hand out their
        emitted ids, the rest of their commits waits for `commit_rest` (the next launch / prepare / read-back)."""
        self.commit_rest()
        batches, sampling, accept, C, nmax = h["batches"], h["sampling"], h["accept"], h["C"], h["nmax"]
        k = self.ecfg.mtp_k
        L = k + 1
        x = self._allreduce(h["x"])
        on = own_first and bool(self.__dict__.get("_own_first"))
        defer = on and all(r.group == g for g, reqs in enumerate(batches) for r in reqs)
        rest = []
        out = []
        for g, reqs in enumerate(batches):
            og = []
            for b, r in enumerate(reqs):
                key = int(x[g, b, 0]) | (int(x[g, b, 1]) << 32)
                s = int(x[g, b, 2]) & M31
                rows = ([r.next_tok] + list(r.drafts) + [(r.drafts or [r.next_tok])[-1]] * (k - len(r.drafts)))[:L]
                samp = sampling[g][b] if sampling is not None else None
                c, cs, ys, ss = key, s, [], []
                for j in range(L):
                    if j:
                        cs = (cs + (c & M31)) & M31
                    c = chain(c, rows[j])
                    cs_j = cs
                    u = samp[j][3] if samp is not None and samp[j][0] > 0 else None
                    ys.append(model_token(c, cs_j, u, r.n_out + j))
                    ss.append((c, cs_j))
                a = None if accept is None else accept[g][b]
                if a is not None:  # Engine.decode_step: clamped to [0, len(r.drafts)], commits [d1 .. da, y_a]
                    j = max(0, min(int(a), len(r.drafts)))
                    emitted = rows[1:j + 1] + [ys[j]]
                else:
                    j = 0
                    while j < len(r.drafts) and r.drafts[j] == ys[j]:
                        j += 1
                    emitted = ys[:j + 1]
                # KV of the processed rows [next_tok, d1 .. dj] at positions seq_len .. seq_len + j
                if g == self.own:
                    for q in range(j + 1):
                        p = r.seq_len + q
                        if (p // BLOCK) % self.kv_shards == self.kv_shard:
                            self._write(r, p, ss[q][0], rows[q])
                    self.state.pop(r.slot, None)
                if defer and g != self.own:  # own-first: seq_len now, the rest at the next launch
                    r.seq_len += j + 1
                    rest.append(lambda r=r, g=g, j=j, emitted=emitted, ss=ss: self._commit_fields(
                        r, g, j, emitted, ss, k, L, advanced=True))
                else:
                    self._commit_fields(r, g, j, emitted, ss, k, L)
                og.append(emitted)
            out.append(og)
        if rest:
            self._own_first_rest = rest
        if on and self.__dict__.get("own_first_stats") is not None:
            self.own_first_stats["deferred" if rest else "in_order"] += 1
        self.launches += 2
        self.forwards.append(dict(phase="decode", L=L, B=nmax, C=C, rows=nmax * L, n_regions=1, wall_ms=0.0))
        return out


    def _commit_fields(self, r, g, j, emitted, ss, k, L, advanced=False) -> None:
        """One request's commits after its emitted ids (advanced: seq_len was advanced at the read-back)."""
        if L > 1:
            r.slot = r.slots[j]
        if g == self.own:
            self.state[r.slot] = _state_arrays(ss[j][0], r.seq_len + j + 1)
        if not advanced:
            r.seq_len += j + 1
        r.n_out += len(emitted)
        r.next_tok = emitted[-1]
        # drafts: the exact greedy guesses of the next outputs, some deliberately wrong
        c2, s2, nxt, d = ss[j][0], ss[j][1], r.next_tok, []
        for q in range(k):
            s2 = (s2 + (c2 & M31)) & M31
            c2 = chain(c2, nxt)
            guess = model_token(c2, s2, None, r.n_out + q)
            d.append(guess if fake_accept(c2, q) else guess ^ 1)
            nxt = d[-1]
        r.drafts = d
        self.stats["drafted"] += k
        self.stats["accepted"] += j
        self.stats["verify_rows"] += 1


class FakeImportStager:
    """pd_export.ImportStager's protocol on the stub: begin = bookkeeping and host fields (no KV), each issued chunk
    writes its CHUNK block rows, the final round the open keys and the state. A request decoded before its final round
    has missing KV and the stub's decode step fails (no KV at position p)."""

    CHUNK = 2  # block rows per chunk: imports of a few hundred tokens take several rounds

    def __init__(self, eng, per_step):
        self.eng, self.per_step = eng, per_step
        self.chunk_bytes, self.final_bytes = 1000, 10
        self.staging_bytes = 2 * (per_step * self.chunk_bytes + self.final_bytes)
        self.issued = []  # (parity, [(rid, chunk)], [rid]) per call, for the tests
        self.drains = 0

    def begin(self, meta, arrays, group, rid=None, prefix=None):
        from merlin.serving.qwen3_8_flash_next.neuron.engine.pd_export import import_chunks

        eng = self.eng
        r = eng._import_book(meta, arrays, group, None, rid, prefix)
        job = SimpleNamespace(r=r, own=group == eng.own, arrays=arrays, c0=int(meta["c0"]), c1=int(meta["c1"]),
                              n_chunks=import_chunks(int(meta["c0"]), int(meta["c1"]), eng.kv_shards, self.CHUNK),
                              done=set(), final=False)
        eng._import_host(r, meta)
        return job

    def issue(self, work, finals, parity):
        assert len(work) <= self.per_step and len(finals) <= 1
        eng, C = self.eng, self.CHUNK
        for job, c in work:
            assert job.own and c not in job.done and 0 <= c < job.n_chunks, (c, job.done, job.n_chunks)
            job.done.add(c)
            n = len(job.arrays["kv.0.blocks"])
            eng._import_rows(job.r, job.arrays, job.c0, job.c1, range(c * C, min(n, (c + 1) * C)))
        for job in finals:
            assert job.done == set(range(job.n_chunks)) and not job.final
            job.final = True
            eng._import_final(job.r, job.arrays)
        self.issued.append((parity, [(j.r.rid, c) for j, c in work], [j.r.rid for j in finals]))
        return None, len(work) * self.chunk_bytes + len(finals) * self.final_bytes

    def drain(self):
        self.drains += 1


# ---------------------------------------------------------------------------------------------- test profiles
@dataclass(frozen=True)
class FakePrefillPoolProfile(AgentXFP8Profile):
    """A small window prefill pool (FakePDPrefillEngine): T 256 = 4 windows of 64 per DP group."""
    # PDPrefillProfile's async export budget per DP group and host-sourced exports (pd_prefill_sched; False: main's)
    export_per_group: bool = False
    host_export: bool = False
    window: int = 64
    host_kv_bytes: int = 0
    # PDPrefillProfile's proactive pre-spill (pd_prefill_sched._proactive_spill; 0: off)
    proactive_spill_free_blocks: int = 0
    proactive_spill_budget_blocks: int = 0
    # PDPrefillProfile's coded host tier (plan 173's refusal reads it; the fakes' tier is raw either way) and plan
    # 173's agreed restore readiness (pd_prefill_sched; False: main's)
    host_codec: bool = False
    restore_agree: bool = False
    restore_agree_wait_ms: float = 10.0
    restore_agree_verify: int = 0
    spill_carry: bool = False  # PDPrefillProfile's plans 126 / 172 spill carry (pd_prefill_sched; False: main's)

    def engine_kwargs(self) -> dict:
        return dict(super().engine_kwargs(), impls={}, prefill_varlen="window", prefill_window=self.window,
                    pd_mtp=True, load_mtp=True)


@dataclass(frozen=True)
class FakeDecodePoolProfile(AgentXFP8Profile):
    decode_rungs: bool = False  # PDDecodeProfile's plan 100 fields (decode_rungs.make_rungs, pd_rank)
    decode_rung_hold: int = 64

    def engine_kwargs(self) -> dict:
        return dict(super().engine_kwargs(), impls={}, load_mtp=True, kv_sink=True)


def fake_pool_profiles(tp: int = 2, dp: int = 2, prefill_blocks: int = 513, decode_blocks: int = 513,
                       decode_seqs: int = 4, prefill_seqs: int = 8, ctx=(4096, 16384), kv_shards: int = 2,
                       prefill_dp: int | None = None, decode_buckets=None, decode_rungs: bool = False,
                       rung_hold: int = 64):
    """decode_buckets: the decode pool's buckets (default (decode_seqs,); plan 100's rung ladder: several, with
    decode_rungs and its rung_hold)."""
    world = tp * dp
    pdp = prefill_dp or dp
    pre = FakePrefillPoolProfile(
        "FAKE_PD_PREFILL", attn_dp=pdp, attn_tp=tp, max_batch_tokens=256, prefill_buckets=(256,), draft_tokens=0,
        decode_buckets=(4,), context_buckets=tuple(ctx), num_blocks=prefill_blocks, num_slots=16,
        kv_shards=kv_shards, snapshot_bank=0, sample_k=64, max_num_seqs=prefill_seqs, moe_ep=tp * pdp,
        granularity="block", world=tp * pdp, replicas=1, chips=tp * pdp // 4 or 1, bench_concurrency=0,
        warmup_stall_s=60.0)
    dec = FakeDecodePoolProfile(
        "FAKE_PD_DECODE", attn_dp=dp, attn_tp=tp, max_batch_tokens=64, prefill_buckets=(64,), draft_tokens=2,
        decode_buckets=tuple(sorted(decode_buckets)) if decode_buckets else (decode_seqs,),
        context_buckets=tuple(ctx), num_blocks=decode_blocks,
        num_slots=3 * decode_seqs + 2, kv_shards=kv_shards, snapshot_bank=0, sample_k=20, max_num_seqs=decode_seqs,
        moe_ep=world, granularity="layer", world=world, replicas=1, chips=world // 4 or 1, bench_concurrency=0,
        warmup_stall_s=60.0, decode_rungs=decode_rungs, decode_rung_hold=rung_hold)
    return pre, dec


def make_engine(profile, role: str, rank: int, world: int, log=print, collective=None):
    ecfg = FakePDConfig(**profile.engine_kwargs())
    if role == "prefill":
        return FakePDPrefillEngine(ecfg, rank, world, log=log, n_groups=profile.attn_dp), ecfg
    return FakePDDecodeEngine(ecfg, rank, world, n_groups=profile.attn_dp, log=log, collective=collective), ecfg
