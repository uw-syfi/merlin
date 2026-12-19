// CPython's int and tuple hashes on 64-bit builds, bit-exact, for native twins of prefix_cache's tries (plan 114):
// Node.ph = HostNode.ph = hash((parent.ph, key)), key = the tuple of the block's 32 token ints
// (prefix_cache.prefix_hashes, plan 105). Objects/longobject.c long_hash and Objects/tupleobject.c tuplehash (the
// xxHash-style mix of CPython 3.8 onward); neither is salted (PYTHONHASHSEED salts str and bytes only).
// tests/test_native_pyhash.py checks every function here against the interpreter that runs it.
#pragma once
#include <cstddef>
#include <cstdint>

namespace pyhash {

constexpr uint64_t MODULUS = (uint64_t(1) << 61) - 1;  // sys.hash_info.modulus
constexpr uint64_t XXPRIME_1 = 11400714785074694791ULL;
constexpr uint64_t XXPRIME_2 = 14029467366897019727ULL;
constexpr uint64_t XXPRIME_5 = 2870177450012600261ULL;

// hash(x) of an int in int64 range, as the unsigned lane tuplehash mixes: sign(x) * (|x| mod MODULUS), -1 -> -2
inline uint64_t int_lane(int64_t x) {
    const bool neg = x < 0;
    const uint64_t mag = neg ? uint64_t(0) - uint64_t(x) : uint64_t(x);  // |x| (2^63 for INT64_MIN)
    uint64_t h = mag % MODULUS;
    if (neg) h = uint64_t(0) - h;
    return h == ~uint64_t(0) ? ~uint64_t(0) - 1 : h;
}

// hash(u) of an int 0 <= u < 2^64 (never -1)
inline uint64_t uint_lane(uint64_t u) { return u % MODULUS; }

// tuplehash over the items' hashes (lanes), added in order
struct Tuple {
    uint64_t acc = XXPRIME_5;
    uint64_t len = 0;
    void add(uint64_t lane) {
        acc += lane * XXPRIME_2;
        acc = (acc << 31) | (acc >> 33);
        acc *= XXPRIME_1;
        ++len;
    }
    int64_t hash() const {
        const uint64_t a = acc + (len ^ (XXPRIME_5 ^ 3527539ULL));
        return a == ~uint64_t(0) ? int64_t(1546275796) : int64_t(a);
    }
};

// hash(tuple(toks[0:n])) of token ints 0 <= t < 2^32 (each its own lane: t < MODULUS)
inline int64_t key_hash(const uint32_t* toks, size_t n) {
    Tuple t;
    for (size_t i = 0; i < n; ++i) t.add(toks[i]);
    return t.hash();
}

// hash((ph, key)) from key_hash(key): the chained prefix hash one block below ph (a tuple's hash is never -1, so its
// lane is its value)
inline int64_t chain(int64_t ph, int64_t key_h) {
    Tuple t;
    t.add(int_lane(ph));
    t.add(uint64_t(key_h));
    return t.hash();
}

}  // namespace pyhash
