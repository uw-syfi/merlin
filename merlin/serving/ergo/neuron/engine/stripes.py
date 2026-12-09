"""Where a sequence's global-layer KV pages live under context parallelism (engine2; pure Python, shared by the
scheduler's page pool and the engine's attention indices).

Ranks: DP group g (0 .. cp-1), position u (0 .. sp-1) in the TP pair sharing a KV head (sp = 2 with the KV split,
else 1). Every rank has a pool of P usable global pages (+ one scratch page).

Logical page j of a sequence is
  replicated  (j < j0): on both pair members of group j % cp, at local page l of their pools, l in [0, R)
  split       (j >= j0, sp == 2): on one rank, stripe s = j % ns (ns = cp * sp): group s % cp, pair position s // cp,
              at local page l in [R, P)
Allocation keys (one free list each): rep keys 0 .. cp-1 (R pages each), split keys cp .. cp+ns-1 (P - R pages each).
Page ids: rep key g, slot i -> i * cp + g; split key cp + s, slot i -> cp * R + i * ns + s.

Presets: sp = 1 (v1cp): everything replicated (R = P, ids i * cp + g: the plain CP4 striping). sp = 2, j0 = 0, R = 0
(v1cps): everything split (ids i * ns + s). sp = 2 with j0 > 0 (gated split): a sequence's first j0 pages replicated
(short contexts keep the H4-over-ctx/4 attention, j178: the split loses at 64k), the tail beyond j0 split (2x at
256k-1M); R sizes the replicated region per rank, P - R the split one.
"""

from __future__ import annotations

PAGE = 128


class StripeMap:
    def __init__(self, cp: int, P: int, sp: int = 1, j0: int | None = None, R: int | None = None):
        self.cp, self.P, self.sp, self.ns = cp, P, sp, cp * sp
        if sp == 1:
            j0, R = 1 << 60, P
        else:
            j0 = 0 if j0 is None else j0
            R = (0 if j0 == 0 else P // 2) if R is None else R
            if R < 0:  # negative count keeps |R| split pages per rank (replicated region scales with pool size)
                R = P + R
            assert j0 % self.ns == 0, f"split start {j0} must be a multiple of {self.ns} pages"
            assert (j0 == 0) == (R == 0), "a replicated region iff the split starts later than page 0"
        assert 0 <= R <= P
        self.j0, self.R = j0, R
        self.nkeys = cp + (self.ns if sp > 1 else 0)

    # ------------------------------------------------------------------------------------------ allocation keys
    def key(self, j: int) -> int:
        return j % self.cp if j < self.j0 else self.cp + j % self.ns

    def size(self, k: int) -> int:
        return self.R if k < self.cp else self.P - self.R

    def page_id(self, k: int, i: int) -> int:
        if k < self.cp:
            return i * self.cp + k
        return self.cp * self.R + i * self.ns + (k - self.cp)

    def key_of(self, G: int) -> int:
        if G < self.cp * self.R:
            return G % self.cp
        return self.cp + (G - self.cp * self.R) % self.ns

    def total_ids(self) -> int:
        return self.cp * self.R + self.ns * (self.P - self.R)

    def group_of(self, G: int) -> int:
        """The DP group whose ranks hold page G (its KV ops go to that group's list)."""
        return self.key_of(G) % self.cp

    # ------------------------------------------------------------------------------------------ rank view
    def local_on(self, G: int, g: int, u: int) -> int | None:
        """Local page of G on rank (group g, pair position u), None if that rank does not hold it."""
        if G < self.cp * self.R:
            return G // self.cp if G % self.cp == g else None
        x = G - self.cp * self.R
        return self.R + x // self.ns if x % self.ns == g + self.cp * u else None

    def rank_pages(self, gpages: list, end: int, g: int, u: int) -> tuple[list, list, list, list]:
        """A sequence's pages covering [0, end) held by rank (g, u): (rep logical page indices, their local pages,
        split logical page indices, their local pages), each in global order."""
        last = (end - 1) // PAGE
        cp = self.cp
        stop = min(last + 1, self.j0)
        rj = list(range(g, stop, cp))
        rl = [p // cp for p in gpages[g:stop:cp]]
        sj, sl = [], []
        if self.sp > 1:
            s = g + cp * u
            first = max(self.j0, 0)
            first += (s - first) % self.ns
            sj = list(range(first, last + 1, self.ns))
            base, R, ns = cp * self.R, self.R, self.ns
            sl = [R + (p - base) // ns for p in gpages[first:last + 1:ns]]
        return rj, rl, sj, sl

    def check_page(self, j: int, G: int) -> None:
        assert self.key_of(G) == self.key(j), f"page {G} of logical index {j}: key {self.key_of(G)} != {self.key(j)}"


def tokens_upto(js: list, pos):
    """Tokens at positions <= pos on the logical pages js (each 128 positions): pos int or torch tensor."""
    try:
        import torch
        if isinstance(pos, torch.Tensor):
            if not js:
                return torch.zeros_like(pos, dtype=torch.float32)
            j = torch.tensor(js, dtype=torch.long)
            return torch.clamp(pos[:, None] + 1 - PAGE * j[None, :], 0, PAGE).sum(-1).float()
    except ImportError:
        pass
    return sum(min(max(pos + 1 - PAGE * j, 0), PAGE) for j in js)
