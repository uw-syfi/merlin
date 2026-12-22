// Plan 141: a decode step's host PLE rows in one GIL-free call (neuron/engine/ple_native.py loads this with
// ctypes.CDLL, compiled at start-up with g++ -O3 -shared -fPIC -std=c++17 as plan 114's native tries are).
//
// ple_embed_rows is HostNgramTable._embed(tokens[:, None], ctx) of ple_host.py for one token per row (the decode
// chain's B x L rows, each with its own n-gram context), bit for bit:
// - the row ids are ngram_ids' (reference/ops/ple.py's hash in numpy int64): the predecessor s of the token becomes
//   EOS once an EOS occurs among the s nearest context tokens; for order n, head h: (XOR_{i<n} tok_i * m_i) mod size_h
//   + offset_h, with numpy's int64 semantics (products and sums wrap modulo 2^64; np.mod takes the divisor's sign,
//   sizes are > 0, checked by the caller);
// - every id is range-checked first, as _gather does (nothing is written when one is out of range);
// - each id's E4M3 row (dim bytes in its shard) is decoded through the 256-entry BF16 LUT (np.take of _decode_into).
// _embed's shortcuts (the padded tail's cached pad / const rows) are the same rows computed the same way, so computing
// every row gives the same bytes.
// No allocation, no hash table, no pointer comparison: the output depends only on the inputs.
#include <cstdint>

extern "C" {

int64_t ple_abi_version() { return 1; }

static inline int64_t wmul(int64_t a, int64_t b) { return (int64_t)((uint64_t)a * (uint64_t)b); }
static inline int64_t wadd(int64_t a, int64_t b) { return (int64_t)((uint64_t)a + (uint64_t)b); }
static inline int64_t floor_mod(int64_t a, int64_t b) {  // b > 0
    int64_t r = a % b;
    return r < 0 ? r + b : r;
}

enum { E_ARG = -1, E_RANGE = -2 };
enum { MAX_NGRAM = 8 };

// tokens int64 [n]; ctx int64 [n, ngram_size - 1] (row-major, oldest first); mult int64 [ngram_size];
// sizes / offsets int64 [(ngram_size - 1) * heads] (bigram heads first); shards: n_shards pointers to [rows_s, dim]
// uint8 (row-major), shard_n: rows_s, every shard but the last holds shard_rows rows; lut int16 [256];
// ids (scratch) int64 [n * (ngram_size - 1) * heads]; out int16 [n, (ngram_size - 1) * heads * dim].
// Returns 0, E_RANGE (an id outside [0, num_rows)) or E_ARG.
int64_t ple_embed_rows(const int64_t* tokens, const int64_t* ctx, int64_t n, int64_t ngram_size, int64_t heads,
                       const int64_t* mult, const int64_t* sizes, const int64_t* offsets, int64_t eos,
                       const uint8_t* const* shards, const int64_t* shard_n, int64_t n_shards, int64_t shard_rows,
                       int64_t num_rows, int64_t dim, const int16_t* lut, int64_t* ids, int16_t* out) {
    if (n < 0 || ngram_size < 2 || ngram_size > MAX_NGRAM || heads < 1 || n_shards < 1 || shard_rows < 1 ||
        dim < 1 || num_rows < 0)
        return E_ARG;
    const int64_t k = ngram_size - 1;
    const int64_t kh = k * heads;
    for (int64_t h = 0; h < kh; ++h)
        if (sizes[h] <= 0) return E_ARG;
    // pass 1: the row ids, range-checked
    for (int64_t i = 0; i < n; ++i) {
        int64_t sh[MAX_NGRAM];
        sh[0] = tokens[i];
        bool clean = true;
        const int64_t* c = ctx + i * k;
        for (int64_t s = 1; s < ngram_size; ++s) {
            const int64_t prev = c[k - s];
            clean = clean && prev != eos;
            sh[s] = clean ? prev : eos;
        }
        int64_t* id = ids + i * kh;
        for (int64_t order = 2; order <= ngram_size; ++order) {
            int64_t mixed = wmul(sh[0], mult[0]);
            for (int64_t j = 1; j < order; ++j) mixed ^= wmul(sh[j], mult[j]);
            const int64_t h0 = (order - 2) * heads;
            for (int64_t h = 0; h < heads; ++h) {
                const int64_t v = wadd(floor_mod(mixed, sizes[h0 + h]), offsets[h0 + h]);
                if (v < 0 || v >= num_rows) return E_RANGE;
                const int64_t s = v / shard_rows;
                if (s >= n_shards || v - s * shard_rows >= shard_n[s]) return E_RANGE;
                id[h0 + h] = v;
            }
        }
    }
    // pass 2: prefetch every row's bytes (the table's pages are random), then decode
    const int64_t m = n * kh;
    for (int64_t j = 0; j < m; ++j) {
        const int64_t s = ids[j] / shard_rows;
        const uint8_t* src = shards[s] + (ids[j] - s * shard_rows) * dim;
        for (int64_t b = 0; b < dim; b += 64) __builtin_prefetch(src + b);
        __builtin_prefetch(src + dim - 1);
    }
    for (int64_t j = 0; j < m; ++j) {
        const int64_t s = ids[j] / shard_rows;
        const uint8_t* src = shards[s] + (ids[j] - s * shard_rows) * dim;
        int16_t* dst = out + j * dim;
        for (int64_t b = 0; b < dim; ++b) dst[b] = lut[src[b]];
    }
    return 0;
}

}  // extern "C"
