// Plan 114 stage 1: the exact native twin of service/pd_decode_sched.py's RetentionTrie (FLASHNEXT_NATIVE_TRIE=dec).
//
// service/native_trie.py compiles this file (g++ -O3 -shared -fPIC -std=c++17) into a build directory at start-up and
// loads it with ctypes.CDLL, so the GIL is released during every call. Only a C ABI crosses the boundary: integers and
// raw buffers (uint32 tokens, blocks and node ids), never a Python object. Policy and bookkeeping that the Python twin
// keeps outside the trie stay in Python (the allocator's references, the counters, the reclaimable cache).
//
// Exactness (operator rule: never iterate hash tables or compare pointer addresses in matching or eviction):
// - Node ids come from a LIFO free list, so the same operation sequence gives the same ids on every rank.
// - The child index is an open-addressing table keyed by (parent id, hash of the 32 tokens). It is only probed, never
//   iterated (it is rebuilt by walking node ids in order), and every probe hit is verified by comparing the parent id
//   and all 32 tokens: a hash collision can cost a probe, never change a result.
// - Children are enumerated through intrusive sibling links in insertion order (the Python dict's order).
// - The eviction heap is RetentionTrie._heap: lazy entries (hinted, last, depth, block, gen) taken when the node is
//   pushed, a min-heap on that tuple; gen is unique per push, so the order is total and the victim never depends on
//   the heap's layout. Entries are validated exactly as RetentionTrie.victim does and compacted on the same rule.
// - Paths cross the boundary as (node id, serial) pairs. A slot's serial is bumped when it is freed, so a path that
//   outlived its nodes (a soft hint's, whose nodes stay evictable) is detected rather than aliased to a reused slot.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <vector>

namespace {

constexpr uint32_t NIL = 0xFFFFFFFFu;
constexpr int BLK = 32;           // tokens per node (prefix_cache.BLOCK)
constexpr int MAX_SHARDS = 64;    // KV shards per allocator (state.Alloc.shards)
constexpr uint32_t CH_BITS = 12;  // node slots per storage chunk: 4096 (224 KiB of nodes, 512 KiB of tokens)
constexpr uint32_t CH = 1u << CH_BITS;

// error codes (native_trie.py raises on every one of them)
constexpr int64_t E_STALE = -1;   // a path or view names a node that is no longer in the trie
constexpr int64_t E_ASSERT = -2;  // the Python twin's assertion would fail (unpin of an unpinned node, ...)
constexpr int64_t E_ARG = -3;     // a bad argument (an output buffer too small, an unknown selector)
constexpr int64_t E_NOMEM = -4;   // allocation failure

struct Node {
    uint32_t parent;   // NIL: the root, or a free slot
    uint32_t head;     // the newest child; NIL: none (children are enumerated oldest first)
    uint32_t prev;     // the next newer sibling (NIL: this is its parent's head)
    uint32_t next;     // the next older sibling; the free list's link while the slot is free
    uint32_t block;    // the node's physical KV block (global id)
    uint32_t depth;    // tokens from the root to the end of this node
    uint32_t pins;
    uint32_t hints;
    uint32_t serial;   // the slot's incarnation: bumped when the slot is freed
    uint32_t pin_pos;  // index in Trie::pinned while pins > 0
    int64_t last;      // step of the last insert / pin through this node
    int64_t gen;       // generation of the node's latest heap entry (0: none yet); -1: evicted (free slot)
};

struct Ent {  // one lazy heap entry
    int64_t last;
    int64_t gen;
    uint32_t depth;
    uint32_t block;
    uint32_t node;
    uint32_t hinted;
};

inline bool ent_less(const Ent& a, const Ent& b) {  // RetentionTrie._heap's tuple order (gen is unique: total)
    if (a.hinted != b.hinted) return a.hinted < b.hinted;
    if (a.last != b.last) return a.last < b.last;
    if (a.depth != b.depth) return a.depth < b.depth;
    if (a.block != b.block) return a.block < b.block;
    return a.gen < b.gen;
}

struct EntAfter {  // std::*_heap keep the comparator's maximum at the front: this puts the minimum entry there
    bool operator()(const Ent& a, const Ent& b) const { return ent_less(b, a); }
};

// Node slots in fixed chunks: growing never moves a node (stable references) nor copies the store, and never holds
// two copies of it (a vector's reallocation would briefly), and the slack is at most one chunk.
struct Slab {
    std::vector<std::unique_ptr<Node[]>> nodes;
    std::vector<std::unique_ptr<uint32_t[]>> toks;
    uint32_t n = 0;  // slots in use: the high-water mark of live nodes (freed slots go to the free list)

    Node& operator[](uint32_t id) { return nodes[id >> CH_BITS][id & (CH - 1)]; }
    const Node& operator[](uint32_t id) const { return nodes[id >> CH_BITS][id & (CH - 1)]; }
    uint32_t* tok(uint32_t id) { return toks[id >> CH_BITS].get() + (size_t)(id & (CH - 1)) * BLK; }
    const uint32_t* tok(uint32_t id) const { return toks[id >> CH_BITS].get() + (size_t)(id & (CH - 1)) * BLK; }
    size_t size() const { return n; }
    uint32_t grow() {
        if ((n & (CH - 1)) == 0) {
            nodes.emplace_back(new Node[CH]);
            toks.emplace_back(new uint32_t[(size_t)CH * BLK]);
        }
        return n++;
    }
    size_t bytes() const {
        return nodes.size() * (CH * sizeof(Node) + (size_t)CH * BLK * sizeof(uint32_t)) +
               (nodes.capacity() + toks.capacity()) * sizeof(void*);
    }
};

struct Slot {
    uint32_t node;  // NIL: empty
    uint32_t tag;   // the low 32 bits of the key hash (its home slot is tag & mask)
};

inline uint64_t mix64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

inline uint64_t hash_block(const uint32_t* t) {
    uint64_t h0 = 0x243F6A8885A308D3ULL, h1 = 0x13198A2E03707344ULL;
    for (int i = 0; i < BLK; i += 4) {
        uint64_t a, b;
        std::memcpy(&a, t + i, 8);
        std::memcpy(&b, t + i + 2, 8);
        h0 = (h0 ^ a) * 0x9E3779B97F4A7C15ULL;
        h0 = (h0 << 31) | (h0 >> 33);
        h1 = (h1 ^ b) * 0xC2B2AE3D27D4EB4FULL;
        h1 = (h1 << 29) | (h1 >> 35);
    }
    return mix64(h0 ^ (h1 * 0x165667B19E3779F9ULL));
}

inline uint64_t key_hash(uint32_t parent, const uint32_t* toks) {
    return mix64(hash_block(toks) ^ ((uint64_t)parent * 0x9E3779B97F4A7C15ULL + 0x632BE59BD9B4E019ULL));
}

struct Trie {
    int shards = 1;
    Slab nodes;                   // node 0 is the root; BLK tokens per node slot
    uint32_t free_head = NIL;
    uint64_t n_free = 0;
    uint64_t n_nodes = 0;         // live nodes, the root excluded (RetentionTrie.n_nodes)
    uint64_t n_leaves = 0;        // live non-root nodes without children (len(RetentionTrie.leaves))
    std::vector<Slot> index;
    uint64_t mask = 0;
    uint64_t used = 0;
    std::vector<Ent> heap;
    int64_t gen_counter = 0;      // RetentionTrie._gen
    int64_t compactions = 0;      // heap compactions so far (diagnostic)
    std::vector<uint32_t> pinned; // the nodes with pins > 0 (RetentionTrie._pinned_nodes; only ever counted)
    int64_t pinned_cnt[MAX_SHARDS] = {0};
};

inline const uint32_t* tok(const Trie* t, uint32_t id) { return t->nodes.tok(id); }

inline bool alive(const Trie* t, uint32_t id, uint32_t serial) {
    if (id == 0 || id >= t->nodes.size()) return false;
    const Node& n = t->nodes[id];
    return n.serial == serial && n.gen != -1;
}

// ---------------------------------------------------------------------------------------------- child index
void idx_place(Trie* t, uint32_t id, uint64_t h) {
    uint64_t i = h & t->mask;
    while (t->index[i].node != NIL) i = (i + 1) & t->mask;
    t->index[i].node = id;
    t->index[i].tag = (uint32_t)h;
    t->used++;
}

void idx_rebuild(Trie* t, uint64_t cap) {  // by node id (never by iterating the old table)
    std::vector<Slot> fresh(cap, Slot{NIL, 0});
    t->index.swap(fresh);
    t->mask = cap - 1;
    t->used = 0;
    for (uint32_t id = 1; id < t->nodes.size(); id++) {
        const Node& n = t->nodes[id];
        if (n.gen != -1) idx_place(t, id, key_hash(n.parent, tok(t, id)));
    }
}

void idx_reserve(Trie* t, uint64_t entries) {  // keep the load factor <= 0.7
    uint64_t cap = t->mask + 1;
    if (entries * 10 <= cap * 7) return;
    while (entries * 10 > cap * 7) cap *= 2;
    idx_rebuild(t, cap);
}

uint32_t idx_find(const Trie* t, uint32_t parent, const uint32_t* key, uint64_t h) {
    const uint32_t tag = (uint32_t)h;
    uint64_t i = h & t->mask;
    for (;;) {
        const Slot& s = t->index[i];
        if (s.node == NIL) return NIL;
        if (s.tag == tag && t->nodes[s.node].parent == parent &&
            std::memcmp(tok(t, s.node), key, BLK * sizeof(uint32_t)) == 0)
            return s.node;
        i = (i + 1) & t->mask;
    }
}

void idx_erase(Trie* t, uint32_t id) {  // linear probing, backward-shift deletion (no tombstones)
    const Node& n = t->nodes[id];
    uint64_t i = key_hash(n.parent, tok(t, id)) & t->mask;
    while (t->index[i].node != id) i = (i + 1) & t->mask;
    uint64_t j = i;
    for (;;) {
        j = (j + 1) & t->mask;
        const Slot s = t->index[j];
        if (s.node == NIL) break;
        uint64_t k = s.tag & t->mask;  // the entry's home slot
        bool stays = (i <= j) ? (i < k && k <= j) : (i < k || k <= j);
        if (stays) continue;
        t->index[i] = s;
        i = j;
    }
    t->index[i] = Slot{NIL, 0};
    t->used--;
}

// ---------------------------------------------------------------------------------------------- nodes
uint32_t node_alloc(Trie* t) {  // LIFO free list, else a new slot
    if (t->free_head != NIL) {
        uint32_t id = t->free_head;
        t->free_head = t->nodes[id].next;
        t->n_free--;
        return id;
    }
    if (t->nodes.size() >= (size_t)NIL - 1) throw std::bad_alloc();
    const uint32_t id = t->nodes.grow();
    Node& fresh = t->nodes[id];
    fresh = Node{};
    fresh.parent = NIL;
    fresh.head = NIL;
    fresh.prev = NIL;
    fresh.next = NIL;
    fresh.pin_pos = NIL;
    fresh.gen = -1;
    return id;
}

void node_free(Trie* t, uint32_t id) {
    Node& n = t->nodes[id];
    n.serial++;
    n.gen = -1;
    n.parent = NIL;
    n.head = NIL;
    n.prev = NIL;
    n.pins = 0;
    n.hints = 0;
    n.pin_pos = NIL;
    n.next = t->free_head;
    t->free_head = id;
    t->n_free++;
}

inline bool entry_valid(const Trie* t, const Ent& e) {  // RetentionTrie.victim's test
    const Node& n = t->nodes[e.node];
    return n.gen == e.gen && n.pins == 0 && n.head == NIL && n.parent != NIL;
}

void heap_compact(Trie* t) {
    size_t w = 0;
    for (size_t r = 0; r < t->heap.size(); r++)
        if (entry_valid(t, t->heap[r])) t->heap[w++] = t->heap[r];
    t->heap.resize(w);
    std::make_heap(t->heap.begin(), t->heap.end(), EntAfter());
    t->compactions++;
}

void push_leaf(Trie* t, uint32_t id) {  // RetentionTrie._push_leaf
    Node& n = t->nodes[id];
    if (n.parent == NIL || n.head != NIL || n.pins != 0) return;
    int64_t g = ++t->gen_counter;
    n.gen = g;
    t->heap.push_back(Ent{n.last, g, n.depth, n.block, id, n.hints > 0 ? 1u : 0u});
    std::push_heap(t->heap.begin(), t->heap.end(), EntAfter());
    if (t->heap.size() > 4 * t->n_leaves + 1024) heap_compact(t);
}

uint32_t victim(Trie* t) {  // RetentionTrie.victim: pops stale entries off the top
    while (!t->heap.empty()) {
        const Ent& e = t->heap.front();
        if (entry_valid(t, e)) return e.node;
        std::pop_heap(t->heap.begin(), t->heap.end(), EntAfter());
        t->heap.pop_back();
    }
    return NIL;
}

int64_t evict_node(Trie* t, uint32_t id, uint32_t* block, uint32_t* hinted) {  // RetentionTrie.evict (trie part)
    Node& n = t->nodes[id];
    if (n.head != NIL || n.pins != 0 || n.parent == NIL) return E_ASSERT;
    const uint32_t p = n.parent;
    *block = n.block;
    *hinted = n.hints > 0 ? 1u : 0u;
    idx_erase(t, id);
    Node& pn = t->nodes[p];  // unlink from the parent's children
    if (n.prev != NIL) t->nodes[n.prev].next = n.next;
    else pn.head = n.next;
    if (n.next != NIL) t->nodes[n.next].prev = n.prev;
    n.parent = NIL;  // dead before the parent's push (a compaction there must drop this node's entries)
    n.gen = -1;
    t->n_leaves--;
    if (p != 0 && pn.head == NIL) {
        t->n_leaves++;
        push_leaf(t, p);
    }
    node_free(t, id);
    t->n_nodes--;
    return 0;
}

int64_t check_path(const Trie* t, const uint32_t* ids, const uint32_t* ser, int64_t n) {
    for (int64_t i = 0; i < n; i++)
        if (!alive(t, ids[i], ser[i])) return E_STALE;
    return 0;
}

void copy_pinned(const Trie* t, int64_t* out) {
    for (int s = 0; s < t->shards; s++) out[s] = t->pinned_cnt[s];
}

void pinned_remove(Trie* t, uint32_t id) {
    uint32_t pos = t->nodes[id].pin_pos;
    uint32_t moved = t->pinned.back();
    t->pinned[pos] = moved;
    t->nodes[moved].pin_pos = pos;
    t->pinned.pop_back();
    t->nodes[id].pin_pos = NIL;
}

}  // namespace

// ================================================================================================= C ABI
extern "C" {

int64_t rt_abi_version() { return 2; }

void* rt_new(int64_t shards) {
    if (shards < 1 || shards > MAX_SHARDS) return nullptr;
    try {
        std::unique_ptr<Trie> t(new Trie());
        t->shards = (int)shards;
        Node root{};
        root.parent = NIL;
        root.head = NIL;
        root.prev = NIL;
        root.next = NIL;
        root.pin_pos = NIL;
        root.gen = 0;
        const uint32_t r = t->nodes.grow();
        t->nodes[r] = root;
        std::memset(t->nodes.tok(r), 0, BLK * sizeof(uint32_t));
        t->index.assign(1024, Slot{NIL, 0});
        t->mask = 1023;
        return t.release();
    } catch (...) {
        return nullptr;
    }
}

void rt_free(void* h) { delete static_cast<Trie*>(h); }

// The deepest path of tokens[0 : 32 nb) (RetentionTrie._walk with limit 32 nb): ids / serials of its nodes.
int64_t rt_match(void* h, const uint32_t* toks, int64_t nb, uint32_t* ids, uint32_t* ser) {
    const Trie* t = static_cast<const Trie*>(h);
    uint32_t node = 0;
    int64_t j = 0;
    for (; j < nb; j++) {
        if (t->nodes[node].head == NIL) break;
        const uint32_t* key = toks + j * BLK;
        uint32_t c = idx_find(t, node, key, key_hash(node, key));
        if (c == NIL) break;
        ids[j] = c;
        ser[j] = t->nodes[c].serial;
        node = c;
    }
    return j;
}

// RetentionTrie.insert's trie part: retain tokens[0 : 32 nb) held in blocks[0 : nb); returns the new nodes' count and
// writes their blocks (in path order) to out_new. The caller takes the allocator references.
int64_t rt_insert(void* h, const uint32_t* toks, const uint32_t* blocks, int64_t nb, int64_t step, uint32_t* out_new) {
    Trie* t = static_cast<Trie*>(h);
    try {
        idx_reserve(t, t->used + (uint64_t)nb);
        uint32_t node = 0;
        int64_t n_new = 0;
        for (int64_t j = 0; j < nb; j++) {
            const uint32_t* key = toks + j * BLK;
            const uint64_t kh = key_hash(node, key);
            uint32_t c = idx_find(t, node, key, kh);
            if (c == NIL) {
                c = node_alloc(t);
                Node& cn = t->nodes[c];
                cn.parent = node;
                cn.head = NIL;
                cn.block = blocks[j];
                cn.depth = (uint32_t)((j + 1) * BLK);
                cn.pins = 0;
                cn.hints = 0;
                cn.pin_pos = NIL;
                cn.last = 0;
                cn.gen = 0;
                std::memcpy(t->nodes.tok(c), key, BLK * sizeof(uint32_t));
                Node& pn = t->nodes[node];
                if (node != 0 && pn.head == NIL) t->n_leaves--;  // leaves.discard(parent)
                cn.prev = NIL;  // the newest child
                cn.next = pn.head;
                if (pn.head != NIL) t->nodes[pn.head].prev = c;
                pn.head = c;
                t->n_leaves++;  // leaves.add(child)
                idx_place(t, c, kh);
                out_new[n_new++] = blocks[j];
                t->n_nodes++;
            }
            t->nodes[c].last = step;
            node = c;
        }
        push_leaf(t, node);
        return n_new;
    } catch (...) {
        return E_NOMEM;
    }
}

// RetentionTrie.pin: returns the pins' 0 -> 1 transitions (the Python twin's _pin_version steps); pinned_out: the
// pinned nodes per shard; depth_out: the last node's depth.
int64_t rt_pin(void* h, const uint32_t* ids, const uint32_t* ser, int64_t n, int64_t step, int64_t* pinned_out,
               int64_t* depth_out) {
    Trie* t = static_cast<Trie*>(h);
    if (check_path(t, ids, ser, n)) return E_STALE;
    try {
        int64_t trans = 0;
        for (int64_t i = 0; i < n; i++) {
            Node& nd = t->nodes[ids[i]];
            if (nd.pins == 0) {
                t->pinned_cnt[nd.block % (uint32_t)t->shards]++;
                nd.pin_pos = (uint32_t)t->pinned.size();
                t->pinned.push_back(ids[i]);
                trans++;
            }
            nd.pins++;
            nd.last = step;
        }
        copy_pinned(t, pinned_out);
        *depth_out = n ? t->nodes[ids[n - 1]].depth : 0;
        return trans;
    } catch (...) {
        return E_NOMEM;
    }
}

// RetentionTrie.unpin: trans_out = the 1 -> 0 transitions (the Python twin's _pin_version steps); returns 0, or
// E_ASSERT where the Python twin's assertion fails (the nodes before it are unpinned and counted, as there).
int64_t rt_unpin(void* h, const uint32_t* ids, const uint32_t* ser, int64_t n, int64_t* pinned_out,
                 int64_t* trans_out) {
    Trie* t = static_cast<Trie*>(h);
    *trans_out = 0;
    if (check_path(t, ids, ser, n)) return E_STALE;
    try {
        for (int64_t i = 0; i < n; i++) {
            Node& nd = t->nodes[ids[i]];
            if (nd.pins == 0) {
                copy_pinned(t, pinned_out);
                return E_ASSERT;
            }
            nd.pins--;
            if (nd.pins == 0) {
                t->pinned_cnt[nd.block % (uint32_t)t->shards]--;
                pinned_remove(t, ids[i]);
                ++*trans_out;
            }
        }
        if (n) push_leaf(t, ids[n - 1]);
        copy_pinned(t, pinned_out);
        return 0;
    } catch (...) {
        return E_NOMEM;
    }
}

int64_t rt_hint(void* h, const uint32_t* ids, const uint32_t* ser, int64_t n) {
    Trie* t = static_cast<Trie*>(h);
    if (check_path(t, ids, ser, n)) return E_STALE;
    try {
        for (int64_t i = 0; i < n; i++) t->nodes[ids[i]].hints++;
        if (n && t->nodes[ids[n - 1]].hints == 1) push_leaf(t, ids[n - 1]);
        return 0;
    } catch (...) {
        return E_NOMEM;
    }
}

// RetentionTrie.unhint: every node of a hinted path, evicted or not. An evicted node (stale serial) is skipped: in the
// Python twin it is garbage whose count no decision reads, and its push is a no-op.
int64_t rt_unhint(void* h, const uint32_t* ids, const uint32_t* ser, int64_t n) {
    Trie* t = static_cast<Trie*>(h);
    try {
        for (int64_t i = 0; i < n; i++) {
            if (!alive(t, ids[i], ser[i])) continue;
            Node& nd = t->nodes[ids[i]];
            if (nd.hints == 0) return E_ASSERT;
            nd.hints--;
        }
        if (n && alive(t, ids[n - 1], ser[n - 1]) && t->nodes[ids[n - 1]].hints == 0) push_leaf(t, ids[n - 1]);
        return 0;
    } catch (...) {
        return E_NOMEM;
    }
}

// RetentionTrie.affordable: the length of the longest affordable prefix of the path.
int64_t rt_affordable(void* h, const uint32_t* ids, const uint32_t* ser, int64_t n, const int64_t* budget) {
    const Trie* t = static_cast<const Trie*>(h);
    if (check_path(t, ids, ser, n)) return E_STALE;
    int64_t extra[MAX_SHARDS] = {0};
    for (int64_t j = 0; j < n; j++) {
        const Node& nd = t->nodes[ids[j]];
        if (nd.pins == 0) {
            const uint32_t sh = nd.block % (uint32_t)t->shards;
            if (t->pinned_cnt[sh] + extra[sh] >= budget[sh]) return j;
            extra[sh]++;
        }
    }
    return n;
}

// RetentionTrie.victim: the node id (and its serial) or -1.
int64_t rt_victim(void* h, uint32_t* ser) {
    Trie* t = static_cast<Trie*>(h);
    uint32_t v = victim(t);
    if (v == NIL) return -1;
    *ser = t->nodes[v].serial;
    return v;
}

// RetentionTrie.evict's trie part for one node: out[0] = its block, out[1] = hinted (hints > 0).
int64_t rt_evict(void* h, uint32_t id, uint32_t serial, int64_t* out) {
    Trie* t = static_cast<Trie*>(h);
    if (!alive(t, id, serial)) return E_STALE;
    try {
        uint32_t b, hi;
        int64_t rc = evict_node(t, id, &b, &hi);
        if (rc) return rc;
        out[0] = b;
        out[1] = hi;
        return 0;
    } catch (...) {
        return E_NOMEM;
    }
}

// k rounds of victim() + evict() (the admission loop, batched): the evicted blocks in order; hinted_out: how many of
// them had hints. Returns the number evicted (< k only when no victim is left).
int64_t rt_evict_lru(void* h, int64_t k, uint32_t* out_blocks, int64_t* hinted_out) {
    Trie* t = static_cast<Trie*>(h);
    int64_t n = 0, hinted = 0;
    try {
        while (n < k) {
            uint32_t v = victim(t);
            if (v == NIL) break;
            uint32_t b, hi;
            if (evict_node(t, v, &b, &hi)) return E_ASSERT;
            out_blocks[n++] = b;
            hinted += hi;
        }
    } catch (...) {
        return E_NOMEM;
    }
    *hinted_out = hinted;
    return n;
}

// Node blocks: which 0 = every live node (node id order), 1 = the unpinned live nodes (the slow reclaimable() path;
// node id order), 2 = the pinned nodes (RetentionTrie._pinned_nodes; no particular order: callers only count them).
int64_t rt_blocks(void* h, int64_t which, uint32_t* out, int64_t cap) {
    const Trie* t = static_cast<const Trie*>(h);
    int64_t n = 0;
    if (which == 2) {
        n = (int64_t)t->pinned.size();
        if (n > cap) return E_ARG;
        for (int64_t i = 0; i < n; i++) out[i] = t->nodes[t->pinned[i]].block;
        return n;
    }
    if (which != 0 && which != 1) return E_ARG;
    for (uint32_t id = 1; id < t->nodes.size(); id++) {
        const Node& nd = t->nodes[id];
        if (nd.gen == -1 || (which == 1 && nd.pins != 0)) continue;
        if (n >= cap) return E_ARG;
        out[n++] = nd.block;
    }
    return n;
}

// ------------------------------------------------------------------------------------- views, dumps, statistics
// One node: returns 1 (alive; out = parent id, parent serial, block, depth, pins, hints, last, gen, children) or 0.
int64_t rt_node(void* h, uint32_t id, uint32_t serial, int64_t* out) {
    const Trie* t = static_cast<const Trie*>(h);
    const bool root = id == 0 && serial == 0;
    if (!root && !alive(t, id, serial)) return 0;
    const Node& n = t->nodes[id];
    int64_t nc = 0;
    for (uint32_t c = n.head; c != NIL; c = t->nodes[c].next) nc++;
    out[0] = n.parent == NIL ? -1 : (int64_t)n.parent;
    out[1] = n.parent == NIL ? 0 : (int64_t)t->nodes[n.parent].serial;
    out[2] = root ? -1 : (int64_t)n.block;
    out[3] = n.depth;
    out[4] = n.pins;
    out[5] = n.hints;
    out[6] = n.last;
    out[7] = n.gen;
    out[8] = nc;
    return 1;
}

// A node's children in insertion order (oldest first): ids / serials; returns their number, or E_STALE.
int64_t rt_children(void* h, uint32_t id, uint32_t serial, uint32_t* ids, uint32_t* ser, int64_t cap) {
    const Trie* t = static_cast<const Trie*>(h);
    if (!(id == 0 && serial == 0) && !alive(t, id, serial)) return E_STALE;
    int64_t n = 0;
    for (uint32_t c = t->nodes[id].head; c != NIL; c = t->nodes[c].next) {
        if (n >= cap) return E_ARG;
        ids[n] = c;
        ser[n] = t->nodes[c].serial;
        n++;
    }
    std::reverse(ids, ids + n);
    std::reverse(ser, ser + n);
    return n;
}

int64_t rt_key(void* h, uint32_t id, uint32_t serial, uint32_t* out) {
    const Trie* t = static_cast<const Trie*>(h);
    if (!alive(t, id, serial)) return E_STALE;
    std::memcpy(out, tok(t, id), BLK * sizeof(uint32_t));
    return BLK;
}

// The live leaves (RetentionTrie.leaves) in node id order.
int64_t rt_leaves(void* h, uint32_t* ids, uint32_t* ser, int64_t cap) {
    const Trie* t = static_cast<const Trie*>(h);
    int64_t n = 0;
    for (uint32_t id = 1; id < t->nodes.size(); id++) {
        const Node& nd = t->nodes[id];
        if (nd.gen == -1 || nd.head != NIL) continue;
        if (n >= cap) return E_ARG;
        ids[n] = id;
        ser[n] = nd.serial;
        n++;
    }
    return n;
}

// The blocks of a path's nodes (the decode import's shared prefix), in path order.
int64_t rt_path_blocks(void* h, const uint32_t* ids, const uint32_t* ser, int64_t n, uint32_t* out) {
    const Trie* t = static_cast<const Trie*>(h);
    if (check_path(t, ids, ser, n)) return E_STALE;
    for (int64_t i = 0; i < n; i++) out[i] = t->nodes[ids[i]].block;
    return n;
}

// Every live node in preorder, children in insertion order (the Python twin's dict order): meta 7 per node (depth,
// block, pins, hints, last, gen, children) and its 32 tokens.
int64_t rt_dump(void* h, int64_t* meta, uint32_t* keys, int64_t cap) {
    const Trie* t = static_cast<const Trie*>(h);
    try {
        std::vector<uint32_t> st;
        for (uint32_t c = t->nodes[0].head; c != NIL; c = t->nodes[c].next) st.push_back(c);  // oldest on top
        int64_t n = 0;
        while (!st.empty()) {
            const uint32_t id = st.back();
            st.pop_back();
            if (n >= cap) return E_ARG;
            const Node& nd = t->nodes[id];
            int64_t nc = 0;
            for (uint32_t c = nd.head; c != NIL; c = t->nodes[c].next) {
                st.push_back(c);
                nc++;
            }
            int64_t* m = meta + 7 * n;
            m[0] = nd.depth;
            m[1] = nd.block;
            m[2] = nd.pins;
            m[3] = nd.hints;
            m[4] = nd.last;
            m[5] = nd.gen;
            m[6] = nc;
            std::memcpy(keys + (size_t)n * BLK, tok(t, id), BLK * sizeof(uint32_t));
            n++;
        }
        return n;
    } catch (...) {
        return E_NOMEM;
    }
}

// The heap's entries (hinted, last, depth, block, gen) in storage order (the differential test sorts them).
int64_t rt_heap(void* h, int64_t* out, int64_t cap) {
    const Trie* t = static_cast<const Trie*>(h);
    int64_t n = (int64_t)t->heap.size();
    if (n > cap) return E_ARG;
    for (int64_t i = 0; i < n; i++) {
        const Ent& e = t->heap[i];
        out[5 * i] = e.hinted;
        out[5 * i + 1] = e.last;
        out[5 * i + 2] = e.depth;
        out[5 * i + 3] = e.block;
        out[5 * i + 4] = e.gen;
    }
    return n;
}

// Counters and memory: n_nodes, n_leaves, heap entries, gen counter, node slots, free slots, index slots, index
// entries, pinned nodes, bytes (capacities of every buffer), bytes per node slot, heap compactions.
void rt_info(void* h, int64_t* out) {
    const Trie* t = static_cast<const Trie*>(h);
    out[0] = (int64_t)t->n_nodes;
    out[1] = (int64_t)t->n_leaves;
    out[2] = (int64_t)t->heap.size();
    out[3] = t->gen_counter;
    out[4] = (int64_t)t->nodes.size();
    out[5] = (int64_t)t->n_free;
    out[6] = (int64_t)t->index.size();
    out[7] = (int64_t)t->used;
    out[8] = (int64_t)t->pinned.size();
    out[9] = (int64_t)(t->nodes.bytes() + t->index.capacity() * sizeof(Slot) + t->heap.capacity() * sizeof(Ent) +
                       t->pinned.capacity() * sizeof(uint32_t) + sizeof(Trie));
    out[10] = (int64_t)(sizeof(Node) + BLK * sizeof(uint32_t));
    out[11] = t->compactions;
}

}  // extern "C"
