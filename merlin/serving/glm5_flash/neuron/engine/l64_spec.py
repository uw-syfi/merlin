"""The latency layout's speculative decode (C1, `EngineConfig.mtp_k` = k on decode_layout "l64"): the host loop over engine/l64.py's MTP
regions and the MTP layer's prompt fill on the prefill layout.

One iteration of the request at committed length p (tokens 0 .. p-1, y = the token at p-1) whose drafts d1..dk sit on
device (two launches, `SpecDriver._launch`):

  verify  `L64Decode.verify`: the k + 1 rows [y, d1 .. dk] at positions p-1 .. p+k-1 -> greedy ids g0 .. gk. The KDA
          layers start from the request's current KDA slot and store row i's post-row state into its other KSNAP - 1
          KDA slots.
  draft   `L64Decode.spec_draft`: a = the leading run of d_{i+1} == g_i (real; synthetic: the host's target), commit
          d1 .. da, g_a (a + 1 tokens: exactly the plain greedy ids, every committed row having been fed the plain
          greedy prefix), the MTP drafts for the next iteration and its ids / positions / KDA slots, all on device.

Both accept modes keep one iteration in flight: `step` launches the next iteration from the current one's device
outputs, then reads the current one's (a, tokens), so the device never waits for the host. A request that ends leaves
that iteration a zombie: its writes land in the request's own slots, which the next request's handoff rewrites.

accept "synthetic" (GLM_MTP_ACCEPT=synthetic, the measure): the same drafts and verify run; only a's source differs:
n = a + 1 committed tokens from deterministic error diffusion over the run, n = clamp(round(AL (S + 1) - C), 1, k + 1)
after S steps that committed C tokens; `debit` takes back the tokens the scheduler dropped past a request's end, so C
counts the tokens actually appended and C / S stays within ~1 / S of AL.

The MTP layer's caches over the prompt (`r_mtp_fill`, on the prefill layout with every prefill chunk): row t of a
chunk (token t + 1, the final hidden h_t) fills the MTP layer's DSA caches at its position, and the chunk's last row
leaves h_t in a per-slot buffer. After the handoff (`L64Decode.handoff_mtp`) the latency layout holds positions
0 .. L - 2 and h_{L-2}; a request's first drafts are the MTP step at L - 2 with token y = prompt[L - 1] plus k - 1
chained steps (`L64Decode.mtp_first`, one launch before the first verify).

Ported from glm5-trn2 00974375 (`glmflash/neuron/engine/mtp.py`, the device-acceptance loop of glm-8k1k-c1-mtp plan 2;
`engine.r_mtp_fill` of its plan 3).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import torch

from ..ops import common as C
from ..ops import mhc


# ------------------------------------------------------------------------------------------- the prompt fill
def r_mtp_fill(streams, mids, w_head, wm, lat, ik, ig, pk, hb, slots, start, n_valid, trk, Cb: int, eps):
    """The MTP layer over a prefill chunk, as far as its state reaches the decode: row t of the chunk (position
    start + t; token mids[t] = the prompt token at start + t + 1; hidden h_t = the chunk's final normed hidden) gives
        x = eh_proj(cat(enorm(embed(token)), hnorm(h_t))),  the DSA caches of input_layernorm(x)
    (latent / indexer key / compress gate at the row's position, pooled keys over [:Cb]) for the chunk's n_valid rows.
    Each rank projects its own sequence-parallel rows (embed: the vocab-parallel partial reduce-scattered over the TP
    group; eh_proj: the whole weight), then the TP group gathers the projected cache rows [T, 768] and every rank of
    the group writes them (replicated in the group, as the main DSA layers' caches). hb[slot] = h of the chunk's last
    row on the one rank of the group that owns it, zeros on the others (trk [1]: this rank's TP rank). -> a tiny
    output to wait on."""
    from ..ops import dsa
    from . import engine as E

    T, own = mids.shape[0], streams.shape[0]
    h = mhc.final_hidden(streams, w_head)  # [own, D] bf16
    e = E._rs(mhc.embed_partial(mids, w_head), "tp")  # [own, D]: one nonzero shard per token (exact)
    xin = torch.cat([C.rms_norm(e, wm["enorm"], eps), C.rms_norm(h, wm["hnorm"], eps)], -1)
    x = torch.nn.functional.linear(xin, wm["eh"])
    latent, k_i, g_i = dsa.project_kv(C.rms_norm(x, wm["in_norm"], eps), wm["attn"])
    kv = E._ag(torch.cat([latent, k_i, g_i], -1), "tp")  # [T, 768] in row order (rank t: rows [t own, (t + 1) own))
    KL, ID = latent.shape[-1], k_i.shape[-1]
    dsa.cache_write(lat, slots, start, n_valid, kv[:, :KL].reshape(1, T, KL))
    dsa.cache_write(ik, slots, start, n_valid, kv[:, KL:KL + ID].reshape(1, T, ID))
    dsa.cache_write(ig, slots, start, n_valid, kv[:, KL + ID:].reshape(1, T, ID))
    pkc = dsa.pool_keys(dsa.read_ctx(ik, slots, Cb), dsa.read_ctx(ig, slots, Cb), wm["attn"]["idx_ape"])
    ws = torch.where(n_valid > 0, slots, torch.zeros_like(slots))  # (as `dsa_forward`'s prefill pk store)
    jj = torch.arange(Cb // dsa.KPOOL, device=mids.device, dtype=torch.int32)[None, :]
    dsa.pk_write(pk, ws, jj, pkc)
    last = n_valid - 1
    lo = trk * own
    mine = (last >= lo) & (last < lo + own) & (n_valid > 0)  # [1]
    hr = h.index_select(0, (last - lo).clamp(0, own - 1).long())  # [1, D]
    hb[slots.long()] = torch.where(mine.view(1, 1), hr, torch.zeros((), dtype=hr.dtype, device=hr.device))
    return hb[slots.long()][0:1, 0:1].float()


def load_prefill(eng, ck) -> dict:
    """The prefill layout's share of the MTP layer (`l64.shard_mtp_prefill`) on the engine's device; its caches come
    with `alloc_prefill_pools`."""
    from . import l64 as L64M

    w = C.to_device(L64M.shard_mtp_prefill(ck, eng.cfg, eng.tp_rank, eng.tp), eng.dev)
    return dict(w=w, pools=None, hb=None, trk=torch.tensor([eng.tp_rank], dtype=torch.int32).to(eng.dev))


def alloc_prefill_pools(eng, mp: dict) -> None:
    """The prefill layout's MTP-layer caches (one per request slot) and the per-slot hidden buffer."""
    from ..ops import dsa

    c = dsa.new_cache(eng.ecfg.slots, eng.ecfg.cmax, eng.dev, pooled=True)
    mp["pools"] = (c["lat"], c["ik"], c["ig"], c["pk"])
    mp["hb"] = torch.zeros(eng.ecfg.slots, eng.cfg.hidden_size, dtype=torch.bfloat16, device=eng.dev)


def mtp_fill(eng, streams, mine, T: int, Cb: int, meta: dict, pend) -> None:
    """Launch `r_mtp_fill` for this rank's group's chunk `mine` (None: an idle group, n_valid 0): row t's MTP token is
    the chunk's token t + 1, the last row's the item's `nxt` (the prompt token after the chunk; the scheduler's chunks
    of a latency profile end at L - 2 with nxt = prompt[L - 1])."""
    mp = eng.mtp_pre
    if mine is None:
        mids = [0] * T
    else:
        ids = list(mine.ids)
        mids = ids[1:] + [int(getattr(mine, "nxt", 0) or 0)] + [0] * (T - len(ids))
    mids_t = eng._i32(mids)
    out = eng._compiled("l64_mtp_fill", r_mtp_fill)(streams, mids_t, eng.w_head, mp["w"], *mp["pools"], mp["hb"],
                                                     meta["slots"], meta["start"], meta["n_valid"], mp["trk"], Cb,
                                                     eng.cfg.rms_norm_eps)
    meta["mtp_fill"] = (mids_t, out)  # (the step's handle keeps meta: the inputs alive until collect)
    eng._throttle(pend, out)


# ------------------------------------------------------------------------------------------- the loop
@dataclass
class SpecState:
    p: int  # committed length (y = the token at p - 1)
    j: int = 0  # the request's current KDA slot index (0 .. KSNAP - 1) at the start of its first iteration
    hidden: bool = True  # its first drafts come from the MTP layer at p - 2 (`mtp_first`); else dummies [y] x k
    ahead: dict | None = None  # the iteration in flight (launched, not yet read)


class SpecDriver:
    """The speculative loop of one `L64Decode` (every rank runs the same calls with the same host values: the
    iteration's info is equal on every rank, so is the acceptance)."""

    def __init__(self, l64, accept: str = "real", al: float | None = None):
        k = l64.k
        assert l64.mtp and k + 2 <= l64.ksnap, (l64.mtp, k, l64.ksnap)
        assert accept in ("real", "synthetic") and (accept == "real" or 1.0 <= al <= k + 1), (accept, al)
        self.l64, self.k, self.accept, self.al = l64, k, accept, al
        self.syn_steps, self.syn_committed = 0, 0  # synthetic: the error diffusion's run totals
        self.state: dict[int, SpecState] = {}

    def _i32(self, key, vals):
        return self.l64._staged(("spec", key), tuple(int(v) for v in vals))

    def start(self, slot: int, p: int, pend: deque, reset_mtp: bool) -> None:
        """A new request on `slot` whose KDA state sits in KDA slot j 0 (the handoff's) and whose committed length is
        p. reset_mtp (scratch slot 0: warm-up, self-tests): zero the slot's MTP caches and hidden first; else they hold
        the handed-off prompt fill."""
        old = self.state.get(slot)
        if old is not None and old.ahead is not None:  # the slot's previous request's zombie iteration: let it run
            from .. import runtime as rt  # before its inputs are released

            rt.wait(old.ahead["info"])
        self.state[slot] = SpecState(p=p, hidden=p >= 2)
        if reset_mtp:
            self.l64.mtp_reset(slot, pend)

    def _syn_a(self, dummy: bool, pending: int = 0, pend_n: int = 0) -> int:
        """Synthetic: the accepted drafts of the next step from the error diffusion (pending / pend_n: a launched, not
        yet counted step's 1 / its committed tokens). Dummy drafts commit only the verify's own token."""
        if dummy:
            return 0
        n = int(self.al * (self.syn_steps + pending + 1) - (self.syn_committed + pend_n) + 0.5)
        return min(max(n, 1), self.k + 1) - 1

    def _a_input(self, dummy: bool, pending: int, pend_n: int):
        """(a_in, use_in, host a) of an iteration about to launch: synthetic -> the diffusion's target, use 1; real ->
        (0, 0, None): the device's match length decides."""
        if self.accept == "real":
            return self._i32(("ain", 0), [0]), self._i32(("use", 0), [0]), None
        a = self._syn_a(dummy, pending, pend_n)
        return self._i32(("ain", a), [a]), self._i32(("use", 1), [1]), a

    def _launch(self, st: SpecState, slot: int, src: dict | None, p_lo: int, pending: int, pend_n: int, y: int,
                pend: deque) -> dict:
        """Launch one verify + draft iteration. src None: a fresh request at committed length p_lo (host inputs: the
        first drafts, positions, KDA slot st.j); else the in-flight iteration src's device outputs (its committed
        length is unknown here, in [p_lo + 1, p_lo + k + 1]: the context bucket from the bound). -> dict(acc, start,
        nv, kin, kout, info, a_syn (synthetic: the host's a), keep)."""
        l64, k = self.l64, self.k
        keep: list = []  # every input the launches read, held until the iteration's info is read back
        kall = self._i32(("kall", slot), [l64.kslot(slot, j) for j in range(l64.ksnap)])
        dummy = False
        if src is None:
            others = [j for j in range(l64.ksnap) if j != st.j][:k + 1]
            start = torch.tensor([p_lo - 1 + i for i in range(k + 1)], dtype=torch.int32).to(l64.dev)
            nv = torch.tensor([int(p_lo - 1 + i < l64.cmax) for i in range(k + 1)], dtype=torch.int32).to(l64.dev)
            kin = l64.slot(l64.kslot(slot, st.j))
            kout = self._i32(("kout", slot, st.j), [l64.kslot(slot, j) for j in others])
            hi = p_lo + 2 * k - 1  # the last MTP one-row position (a <= k)
            if st.hidden:  # the first drafts from the MTP layer at p - 2 (its context bucket: the verify's bound)
                yd = torch.tensor([y], dtype=torch.int32).to(l64.dev)
                vids = l64.mtp_first(yd, slot, p_lo, l64.bucket(min(hi, l64.cmax - 1)), pend, keep)
            else:
                vids = torch.tensor([y] * (k + 1), dtype=torch.int32).to(l64.dev)
                dummy = True
        else:
            vids, start, nv, kin, kout = src["acc"], src["start"], src["nv"], src["kin"], src["kout"]
            hi = p_lo + k + 1 + 2 * k - 1
        a_in, use_in, a_syn = self._a_input(dummy, pending, pend_n)
        Cb = l64.bucket(min(hi, l64.cmax - 1))
        g = l64.verify(vids, slot, start, nv, Cb, kin, kout, pend, keep)
        acc, s2, nv2, kin2, kout2, info = l64.spec_draft(vids, g, start, kout, kall, a_in, use_in, slot, Cb, pend, keep)
        keep += [vids, start, nv, kin, kout, g, acc, s2, nv2, kin2, kout2, info]
        return dict(acc=acc, start=s2, nv=nv2, kin=kin2, kout=kout2, info=info, a_syn=a_syn, keep=keep)

    def step(self, slot: int, p: int, y: int, pend: deque) -> list[int]:
        """One iteration of the request on `slot` at committed length p (y = token p - 1) -> its committed tokens
        (1 .. k + 1). Launches the next iteration from this one's device outputs before reading this one's (a, toks)."""
        st = self.state.get(slot)
        if st is None or st.p != p:
            raise RuntimeError(f"speculative state of latency slot {slot}: {st} at committed length {p}")
        cur = st.ahead
        if cur is None:
            cur = self._launch(st, slot, None, p, 0, 0, y, pend)
        pa = cur["a_syn"]  # synthetic: the in-flight iteration's a is the host's (real: unknown until read)
        st.ahead = self._launch(st, slot, cur, p, 1, 0 if pa is None else pa + 1, y, pend)
        info = [int(v) for v in cur["info"].cpu().tolist()]  # (the iteration has run: its inputs may be released)
        a = info[0]
        assert 0 <= a <= self.k and (pa is None or a == pa), (info, pa)
        self.syn_steps += 1
        self.syn_committed += a + 1
        st.p = p + a + 1
        return info[1:a + 2]

    def reset_accounting(self) -> None:
        """Start the synthetic error diffusion afresh (the worker calls it when serving starts: the warm-up and
        self-test iterations do not count)."""
        self.syn_steps, self.syn_committed = 0, 0

    def debit(self, n: int) -> None:
        """Synthetic accounting: n committed tokens of the last step were dropped (past the request's end)."""
        self.syn_committed -= n
