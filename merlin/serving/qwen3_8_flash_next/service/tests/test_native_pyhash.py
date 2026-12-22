"""Plan 114: native/pyhash.h (CPython's int and tuple hashes in C++) against the interpreter running this file, by a
seeded randomized differential: int hashes over int64 (edges around the modulus, the sign and -1 included), tuples of
ints, 32-token block keys, the chained prefix hash hash((ph, key)) of prefix_cache (Node.ph and HostNode.ph) and
whole prompts' prefix_hashes, plus the tuple hash's -1 remap. Run it under every interpreter a native trie would
serve under (the host venv's CPython 3.12 and the job image's 3.14):

    python -m merlin.serving.qwen3_8_flash_next.service.tests.test_native_pyhash [--scale N]

prints PYHASH_OK and the counts (a mismatch raises)."""

from __future__ import annotations

import ctypes
import json
import random
import sys
import tempfile
from array import array
from pathlib import Path

from merlin.serving.qwen3_8_flash_next.service import native_trie as nt
from merlin.serving.qwen3_8_flash_next.service import prefix_cache as pc

HEADER = Path(nt.__file__).resolve().parent / "native" / "pyhash.h"
SHIM = r"""
extern "C" {
int64_t ph_int(int64_t x) { return int64_t(pyhash::int_lane(x)); }
int64_t ph_uint(uint64_t u) { return int64_t(pyhash::uint_lane(u)); }
int64_t ph_tuple_ints(const int64_t* xs, int64_t n) {
    pyhash::Tuple t;
    for (int64_t i = 0; i < n; ++i) t.add(pyhash::int_lane(xs[i]));
    return t.hash();
}
int64_t ph_key(const uint32_t* toks, int64_t n) { return pyhash::key_hash(toks, size_t(n)); }
int64_t ph_chain(int64_t ph, int64_t key_h) { return pyhash::chain(ph, key_h); }
int64_t ph_prefix(const uint32_t* toks, int64_t n, int64_t* out) {
    int64_t h = 0, j = 0;
    for (; (j + 1) * 32 <= n; ++j) out[j] = h = pyhash::chain(h, pyhash::key_hash(toks + 32 * j, 32));
    return j;
}
}
"""
M64 = 1 << 64
MOD = (1 << 61) - 1
P1, P2, P5 = 11400714785074694791, 14029467366897019727, 2870177450012600261
_LIB = None


def build_lib(header: str):
    """The shim (header text + C wrappers) built with native_trie.build into a fresh directory."""
    d = Path(tempfile.mkdtemp(prefix="pyhash-"))
    src = d / "pyhash_shim.cpp"
    src.write_text(header + SHIM)
    L = ctypes.CDLL(nt.build(src, d)["path"])
    i64, u64, p = ctypes.c_int64, ctypes.c_uint64, ctypes.c_void_p
    for name, args in (("ph_int", [i64]), ("ph_uint", [u64]), ("ph_tuple_ints", [p, i64]), ("ph_key", [p, i64]),
                       ("ph_chain", [i64, i64]), ("ph_prefix", [p, i64, p])):
        f = getattr(L, name)
        f.argtypes, f.restype = args, i64
    return L


def lib():
    """native/pyhash.h's shim, built once per process."""
    global _LIB
    if _LIB is None:
        _LIB = build_lib(HEADER.read_text())
    return _LIB


def _buf(a: array) -> int:
    return a.buffer_info()[0] if len(a) else 0


def edge_ints() -> list[int]:
    out = {0, 1, -1, 2, -2, 3, -3, (1 << 30) - 1, 1 << 30, -(1 << 30), -(1 << 30) - 1, (1 << 31) - 1, 1 << 31,
           (1 << 32) - 1, 1 << 32, (1 << 63) - 1, -(1 << 63), -(1 << 63) + 1}
    for b in (MOD, 2 * MOD, 3 * MOD, 1 << 61, 1 << 62):
        for d in (-2, -1, 0, 1, 2):
            for s in (1, -1):
                x = s * (b + d)
                if -(1 << 63) <= x < (1 << 63):
                    out.add(x)
    return sorted(out)


def rand_i64(r: random.Random) -> int:
    k = r.random()
    if k < 0.5:
        return r.getrandbits(64) - (1 << 63)  # uniform int64
    if k < 0.8:
        return r.choice((1, -1)) * r.getrandbits(r.randrange(1, 64))  # every magnitude
    return r.choice((1, -1)) * r.choice((MOD, 2 * MOD, 1 << 61, 1 << 62)) + r.randrange(-3, 4)


def rand_key(r: random.Random) -> list[int]:
    if r.random() < 0.5:
        return [r.randrange(151_936) for _ in range(32)]  # the vocabulary
    return [r.choice((0, 1, (1 << 32) - 1, (1 << 31) - 1, 1 << 31, r.getrandbits(32))) for _ in range(32)]


def check_ints(r: random.Random, n: int, L=None) -> int:
    L = L or lib()
    xs = edge_ints() + [rand_i64(r) for _ in range(n)]
    for x in xs:
        assert L.ph_int(x) == hash(x), x
    us = [0, 1, MOD - 1, MOD, MOD + 1, (1 << 63) - 1, 1 << 63, M64 - 1] + [r.getrandbits(64) for _ in range(n // 4)]
    for u in us:
        assert L.ph_uint(u) == hash(u), u
    return len(xs) + len(us)


def check_tuples(r: random.Random, n: int, L=None) -> int:
    L = L or lib()
    edges = edge_ints()
    for i in range(n):
        xs = [r.choice(edges) if r.random() < 0.3 else rand_i64(r) for _ in range(r.randrange(0, 41) if i else 0)]
        a = array("q", xs)
        assert L.ph_tuple_ints(_buf(a), len(xs)) == hash(tuple(xs)), xs
    return n


def check_keys(r: random.Random, n: int, L=None) -> int:
    L = L or lib()
    for _ in range(n):
        k = rand_key(r)
        a = array("I", k)
        assert L.ph_key(_buf(a), 32) == hash(tuple(k)), k
    return n


def check_chain(r: random.Random, n: int, L=None) -> int:
    L = L or lib()
    edges = edge_ints()
    for i in range(n):
        ph = edges[i] if i < len(edges) else rand_i64(r)
        k = tuple(rand_key(r))
        a = array("I", k)
        assert L.ph_chain(ph, L.ph_key(_buf(a), 32)) == hash((ph, k)), (ph, k)
    return n


def check_prompts(r: random.Random, n: int, max_len: int = 20_000, L=None) -> int:
    L = L or lib()
    blocks = 0
    for i in range(n):
        toks = [r.randrange(151_936) for _ in range(r.randrange(0, max_len + 1) if i else 0)]
        a = array("I", toks)
        out = array("q", bytes(8 * (len(toks) // 32 + 1)))
        nb = L.ph_prefix(_buf(a), len(toks), _buf(out))
        want = pc.prefix_hashes(toks)
        assert nb == len(want) and out.tolist()[:nb] == want, (i, len(toks))
        assert pc.prefix_hashes_keys(pc.block_keys(toks)) == want
        blocks += nb
    return blocks


def remap_pairs(limit: int = 4) -> list[tuple[int, int]]:
    """Pairs (a, b) of ints with hash((a, b)) == 1546275796: tuplehash's accumulator ends at -1 (built by inverting
    the mix for the second lane)."""
    i1, i2 = pow(P1, -1, M64), pow(P2, -1, M64)

    def rotl(x):
        return ((x << 31) | (x >> 33)) % M64

    def rotr(x):
        return ((x >> 31) | (x << 33)) % M64

    acc2 = (M64 - 1 - (2 ^ (P5 ^ 3527539))) % M64
    out = []
    for a in range(10_000):
        acc1 = rotl((P5 + (hash(a) % M64) * P2) % M64) * P1 % M64
        lb = (rotr(acc2 * i1 % M64) - acc1) * i2 % M64
        b = lb - M64 if lb >> 63 else lb
        if -MOD < b < MOD and b != -1:
            out.append((a, b))
            if len(out) == limit:
                break
    return out


def check_remap(L=None) -> int:
    L = L or lib()
    pairs = remap_pairs()
    assert pairs
    for a, b in pairs:
        assert hash((a, b)) == 1546275796, (a, b)
        x = array("q", [a, b])
        assert L.ph_tuple_ints(_buf(x), 2) == 1546275796, (a, b)
    return len(pairs)


# seeded bugs the differential must catch: (name, original text, mutant text)
MUTANTS = (
    ("int -1 remap", "return h == ~uint64_t(0) ? ~uint64_t(0) - 1 : h;", "return h;"),
    ("int sign", "if (neg) h = uint64_t(0) - h;", "if (neg && h > 1) h = uint64_t(0) - h;"),
    ("int modulus", "uint64_t h = mag % MODULUS;", "uint64_t h = neg ? mag : mag % MODULUS;"),
    ("tuple rotate", "acc = (acc << 31) | (acc >> 33);", "acc = (acc << 33) | (acc >> 31);"),
    ("tuple length mix", "(len ^ (XXPRIME_5 ^ 3527539ULL))", "(len ^ XXPRIME_5)"),
    ("tuple -1 remap", "return a == ~uint64_t(0) ? int64_t(1546275796) : int64_t(a);", "return int64_t(a);"),
    ("chain order", "t.add(int_lane(ph));\n    t.add(uint64_t(key_h));",
     "t.add(uint64_t(key_h));\n    t.add(int_lane(ph));"),
)


def caught(L) -> bool:
    r = random.Random(7)
    for f in (lambda: check_ints(r, 2_000, L), lambda: check_tuples(r, 500, L), lambda: check_keys(r, 200, L),
              lambda: check_chain(r, 500, L), lambda: check_remap(L), lambda: check_prompts(r, 3, 2_000, L)):
        try:
            f()
        except AssertionError:
            return True
    return False


def test_hash_info():
    assert sys.hash_info.width == 64 and sys.hash_info.modulus == MOD


def test_int_hash():
    check_ints(random.Random(1), 20_000)


def test_tuple_hash():
    check_tuples(random.Random(2), 5_000)


def test_key_hash():
    check_keys(random.Random(3), 5_000)


def test_chain():
    check_chain(random.Random(4), 10_000)


def test_prefix_hashes():
    check_prompts(random.Random(5), 60)


def test_remap():
    check_remap()


def test_mutants_caught():
    text = HEADER.read_text()
    for name, a, b in MUTANTS:
        assert text.count(a) == 1, name
        assert caught(build_lib(text.replace(a, b))), name


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="pyhash.h vs this interpreter")
    ap.add_argument("--scale", type=int, default=10, help="times the tests' sizes")
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args(argv)
    test_hash_info()
    r, k = random.Random(a.seed), a.scale
    counts = dict(ints=check_ints(r, 20_000 * k), tuples=check_tuples(r, 5_000 * k), keys=check_keys(r, 5_000 * k),
                  chains=check_chain(r, 10_000 * k), prompt_blocks=check_prompts(r, 60 * k), remap=check_remap())
    print("PYHASH_OK " + json.dumps(dict(python=sys.version.split()[0], seed=a.seed, scale=k, **counts)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
