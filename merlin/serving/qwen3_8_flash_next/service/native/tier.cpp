// Plan 114 stage 3: one exact native tier for a prefill DP group's prefix caches (FLASHNEXT_NATIVE_TRIE=...,tier):
// the device trie of service/prefix_cache.py's PrefixCache, its HostTier's host trie, the twin links between them and
// plan 99's census bookkeeping (HostCensus newest / extra / dup_units / eph / dup_entries).
//
// service/native_tier.py compiles this file (g++ -O3 -shared -fPIC -std=c++17) into a build directory at start-up and
// loads it with ctypes.PyDLL: the scheduler thread keeps the GIL through every call (as through the Python tiers'
// code), so ~150 short calls a step never hand the GIL to another thread and wait to take it back. No call blocks.
// Only a C ABI crosses the boundary: integers and raw buffers (uint32 tokens, int64 blocks / host block ids, node ids
// and serials), never a Python object. The Python side keeps the entries (prefix_cache.Entry / HostEntry twins) and
// every entry-level policy (victims, the prune and no-drop candidates' rules, the counters, the change logs, the
// census counters and rows); this file keeps every node.
//
// Exactness (operator rule: never iterate hash tables or compare pointer addresses in matching or eviction):
// - Node and entry ids come from LIFO free lists, so the same operation sequence gives the same ids on every rank.
//   Every node slot carries a serial drawn from a per-trie counter (never reused): a (node id, serial) pair names one
//   node for ever, so a twin link or a host path that outlived its node reads as dead (HostNode.dead) and never
//   aliases a reused slot.
// - The child index is an open-addressing table keyed by (parent id, hash of the 32 tokens) that names a key group's
//   first sibling. It is only probed, never iterated (it is rebuilt by walking node ids in order), and every hit is
//   verified on the parent id and all 32 tokens: a hash collision can cost a probe, never change a result.
// - A node's children are the Python dict key -> [siblings]: key groups in a doubly linked list in dict order (a new
//   key goes last; an emptied key leaves; its first sibling's removal hands the group's place to the next sibling) and
//   siblings in insertion order. Every enumeration (matching frontiers, export_hold_of, dumps) follows these links.
// - Matching takes the lowest seq among the frontier's entries (seqs are unique), as min(found, key=_seq).
// - The census maps (path hash -> int) are only probed by key; their content never depends on the table's layout.
// - Path hashes (Node.ph, HostNode.ph) are CPython's hash((parent.ph, key)) bit for bit (pyhash.h).

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <vector>

#include "pyhash.h"

namespace {

constexpr uint32_t NIL = 0xFFFFFFFFu;
constexpr int BLK = 32;           // tokens per node (prefix_cache.BLOCK)
constexpr int MAX_SHARDS = 64;    // KV shards per group (HostTier.shards, state.Alloc.shards)
constexpr uint32_t CH_BITS = 12;  // node slots per storage chunk: 4096
constexpr uint32_t CH = 1u << CH_BITS;

// error codes (native_tier.py raises on every one of them)
constexpr int64_t E_STALE = -1;     // a node, path or entry that is no longer in the trie
constexpr int64_t E_ASSERT = -2;    // a Python twin's assertion would fail (generic)
constexpr int64_t E_ARG = -3;       // a bad argument (a buffer too small, an unknown selector)
constexpr int64_t E_NOMEM = -4;     // allocation failure
constexpr int64_t E_TWINS = -5;     // HostTier._plan: "host twins are not a prefix of the lineage"
constexpr int64_t E_HPATH = -6;     // PrefixCache.insert: "the host path is not this lineage"
constexpr int64_t E_ENTRY = -7;     // PrefixCache.insert: "an entry at this depth of the lineage has the same tokens"
constexpr int64_t E_CHILDREN = -8;  // evict / drop: "a node without entries below has no children"
constexpr int64_t E_NEXT = -9;      // HostTier.export_hold_of: no child with an entry below (StopIteration)

enum : int { DEV = 0, HOST = 1 };

struct Node {
    uint32_t parent;     // NIL: the root, or a free slot
    uint32_t entry;      // the entry id at this node (NIL: none)
    uint32_t kfirst;     // the first child key group's first sibling (dict order); NIL: no children
    uint32_t klast;      // the last child key group's first sibling
    uint32_t knext;      // (a group's first sibling) the next key group; the free list's link while the slot is free
    uint32_t kprev;      // (a group's first sibling) the previous key group
    uint32_t snext;      // the next sibling of the same key (insertion order)
    uint32_t sprev;      // the previous sibling (NIL: the group's first)
    uint32_t stail;      // (a group's first sibling) the group's last sibling
    uint32_t n_children;
    uint32_t n_below;    // entries in the subtree, itself included
    uint32_t depth;      // tokens from the root to the end of this node
    uint32_t twin;       // device: the host twin's id (NIL: none)
    uint32_t mark;       // scratch: the epoch of the operation that last marked it
    uint32_t aux;        // scratch: a per-operation counter (the no-drop simulation's drops below)
    uint32_t alive;      // 1: in the trie (the root included); 0: a free slot
    uint64_t twin_ser;   // device: the host twin's serial
    uint64_t serial;     // this incarnation of the slot (a per-trie counter, never reused)
    int64_t val;         // device: the physical KV block (global id); host: hb
    int64_t ph;          // path hash: host always, device with the change log on (else 0, as Node.ph)
    uint64_t kh;         // the key's index hash (cached for the index's erase and rebuild)
};

struct Slot {
    uint32_t node;  // NIL: empty; else a key group's first sibling
    uint32_t tag;   // the low 32 bits of the probe hash (its home slot is tag & mask)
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

inline uint64_t probe_hash(uint32_t parent, uint64_t kh) {
    return mix64(kh ^ ((uint64_t)parent * 0x9E3779B97F4A7C15ULL + 0x632BE59BD9B4E019ULL));
}

// One trie (device or host): node slots in fixed chunks (growing never moves a node nor copies the store) and its
// child index.
struct Side {
    std::vector<std::unique_ptr<Node[]>> nodes;
    std::vector<std::unique_ptr<uint32_t[]>> toks;
    uint32_t n = 0;          // slots in use: the high-water mark (freed slots go to the free list)
    uint32_t free_head = NIL;
    uint64_t n_free = 0;
    uint64_t n_nodes = 0;    // live nodes, the root excluded
    uint64_t serials = 0;    // the last serial handed out
    std::vector<Slot> index;
    uint64_t mask = 0;
    uint64_t used = 0;       // index slots in use (key groups)

    Node& operator[](uint32_t id) { return nodes[id >> CH_BITS][id & (CH - 1)]; }
    const Node& operator[](uint32_t id) const { return nodes[id >> CH_BITS][id & (CH - 1)]; }
    uint32_t* tok(uint32_t id) { return toks[id >> CH_BITS].get() + (size_t)(id & (CH - 1)) * BLK; }
    const uint32_t* tok(uint32_t id) const { return toks[id >> CH_BITS].get() + (size_t)(id & (CH - 1)) * BLK; }
    uint32_t grow() {
        if ((n & (CH - 1)) == 0) {
            nodes.emplace_back(new Node[CH]);
            toks.emplace_back(new uint32_t[(size_t)CH * BLK]);
        }
        return n++;
    }
    bool live(uint32_t id, uint64_t ser) const {
        if (id >= n) return false;
        const Node& x = (*this)[id];
        return x.alive && x.serial == ser;
    }
    size_t bytes() const {
        return nodes.size() * (CH * sizeof(Node) + (size_t)CH * BLK * sizeof(uint32_t)) +
               (nodes.capacity() + toks.capacity()) * sizeof(void*) + index.capacity() * sizeof(Slot);
    }
};

// int64 -> int64 map for the census (path hash keyed): open addressing, linear probing, backward-shift deletion.
// Only probed by key (no result depends on the table's layout); a rehash moves every pair to its new home.
struct I64Map {
    std::vector<int64_t> keys, vals;
    std::vector<uint8_t> full;
    uint64_t mask = 0, count = 0;

    void init(uint64_t cap) {
        keys.assign(cap, 0);
        vals.assign(cap, 0);
        full.assign(cap, 0);
        mask = cap - 1;
        count = 0;
    }
    uint64_t home(int64_t k) const { return mix64((uint64_t)k) & mask; }
    int64_t* find(int64_t k) {
        uint64_t i = home(k);
        while (full[i]) {
            if (keys[i] == k) return &vals[i];
            i = (i + 1) & mask;
        }
        return nullptr;
    }
    void put_new(int64_t k, int64_t v) {  // k is absent
        if ((count + 1) * 2 > mask + 1) rehash((mask + 1) * 2);
        uint64_t i = home(k);
        while (full[i]) i = (i + 1) & mask;
        full[i] = 1;
        keys[i] = k;
        vals[i] = v;
        count++;
    }
    void set(int64_t k, int64_t v) {
        int64_t* p = find(k);
        if (p) *p = v;
        else put_new(k, v);
    }
    bool erase(int64_t k) {
        uint64_t i = home(k);
        while (full[i] && keys[i] != k) i = (i + 1) & mask;
        if (!full[i]) return false;
        uint64_t j = i;
        for (;;) {
            j = (j + 1) & mask;
            if (!full[j]) break;
            uint64_t h = home(keys[j]);
            bool stays = (i <= j) ? (i < h && h <= j) : (i < h || h <= j);
            if (stays) continue;
            keys[i] = keys[j];
            vals[i] = vals[j];
            i = j;
        }
        full[i] = 0;
        count--;
        return true;
    }
    void rehash(uint64_t cap) {
        std::vector<int64_t> ok, ov;
        std::vector<uint8_t> of;
        ok.swap(keys);
        ov.swap(vals);
        of.swap(full);
        init(cap);
        for (size_t i = 0; i < of.size(); i++)
            if (of[i]) {
                uint64_t s = home(ok[i]);
                while (full[s]) s = (s + 1) & mask;
                full[s] = 1;
                keys[s] = ok[i];
                vals[s] = ov[i];
                count++;
            }
    }
    size_t bytes() const { return keys.capacity() * 16 + full.capacity(); }
};

struct DEnt {  // a device entry (prefix_cache.Entry): its node; seq (the match tie-break)
    uint32_t node = NIL;
    uint32_t live = 0;
    int64_t seq = 0;
};

struct HEnt {  // a host entry (HostEntry): its node, seq, the MTP hook nxt (has_nxt 0: None)
    uint32_t node = NIL;
    uint32_t live = 0;
    int64_t seq = 0;
    int64_t nxt = 0;
    int64_t has_nxt = 0;
};

struct Tier {
    int shards = 1;
    bool has_host = false;
    bool dev_log = false;  // PrefixCache.enable_log: device nodes carry their path hash
    Side side[2];
    int64_t n_branches = 0;  // device: nodes (the root included) with two or more children
    int64_t n_siblings = 0;  // device: nodes beyond the first under one parent and key
    std::vector<DEnt> dents;
    std::vector<uint32_t> dfree;
    std::vector<HEnt> hents;
    std::vector<uint32_t> hfree;
    int64_t hb_next = 0;  // HostTier._hb
    // plan 99's census (HostCensus): per live path hash the hb of its newest live copy (-1: gone while older copies
    // stay), per duplicated path hash its copies beyond the first, duplicate units per shard, live entries per path
    // hash and duplicate entries
    bool census = false;
    I64Map newest, extra, eph;
    int64_t dup_units[MAX_SHARDS] = {0};
    int64_t dup_entries = 0;
    uint32_t epoch = 0;
    std::vector<uint32_t> fa, fb, path;  // scratch
};

// ---------------------------------------------------------------------------------------------- child index
inline uint32_t idx_find(const Side& s, uint32_t parent, const uint32_t* key, uint64_t kh) {
    const uint64_t h = probe_hash(parent, kh);
    const uint32_t tag = (uint32_t)h;
    uint64_t i = h & s.mask;
    for (;;) {
        const Slot& sl = s.index[i];
        if (sl.node == NIL) return NIL;
        if (sl.tag == tag) {
            const Node& c = s[sl.node];
            if (c.parent == parent && c.kh == kh && std::memcmp(s.tok(sl.node), key, BLK * sizeof(uint32_t)) == 0)
                return sl.node;
        }
        i = (i + 1) & s.mask;
    }
}

void idx_place(Side& s, uint32_t id) {
    const Node& c = s[id];
    const uint64_t h = probe_hash(c.parent, c.kh);
    uint64_t i = h & s.mask;
    while (s.index[i].node != NIL) i = (i + 1) & s.mask;
    s.index[i].node = id;
    s.index[i].tag = (uint32_t)h;
    s.used++;
}

void idx_rebuild(Side& s, uint64_t cap) {  // by node id order (never by iterating the old table)
    std::vector<Slot> fresh(cap, Slot{NIL, 0});
    s.index.swap(fresh);
    s.mask = cap - 1;
    s.used = 0;
    for (uint32_t id = 1; id < s.n; id++) {
        const Node& c = s[id];
        if (c.alive && c.sprev == NIL) idx_place(s, id);
    }
}

void idx_reserve(Side& s, uint64_t more) {  // keep the load factor <= 0.5
    uint64_t cap = s.mask + 1;
    const uint64_t want = s.used + more;
    if (want * 2 <= cap) return;
    while (want * 2 > cap) cap *= 2;
    idx_rebuild(s, cap);
}

uint64_t idx_slot_of(const Side& s, uint32_t id) {
    const Node& c = s[id];
    uint64_t i = probe_hash(c.parent, c.kh) & s.mask;
    while (s.index[i].node != id) i = (i + 1) & s.mask;
    return i;
}

void idx_erase(Side& s, uint32_t id) {  // backward-shift deletion (no tombstones)
    uint64_t i = idx_slot_of(s, id);
    uint64_t j = i;
    for (;;) {
        j = (j + 1) & s.mask;
        const Slot sl = s.index[j];
        if (sl.node == NIL) break;
        const uint64_t k = sl.tag & s.mask;  // the entry's home slot
        const bool stays = (i <= j) ? (i < k && k <= j) : (i < k || k <= j);
        if (stays) continue;
        s.index[i] = sl;
        i = j;
    }
    s.index[i] = Slot{NIL, 0};
    s.used--;
}

// ---------------------------------------------------------------------------------------------- nodes
uint32_t node_alloc(Side& s) {  // LIFO free list, else a new slot
    uint32_t id;
    if (s.free_head != NIL) {
        id = s.free_head;
        s.free_head = s[id].knext;
        s.n_free--;
    } else {
        if (s.n >= NIL - 1) throw std::bad_alloc();
        id = s.grow();
    }
    Node& x = s[id];
    x = Node{};
    x.parent = x.entry = x.kfirst = x.klast = x.knext = x.kprev = x.snext = x.sprev = x.stail = x.twin = NIL;
    x.alive = 1;
    x.serial = ++s.serials;
    return id;
}

void node_free(Side& s, uint32_t id) {
    Node& x = s[id];
    x.alive = 0;
    x.parent = NIL;
    x.entry = NIL;
    x.twin = NIL;
    x.knext = s.free_head;
    s.free_head = id;
    s.n_free++;
}

// link child c (key, kh, parent set) under p: _link / HostTier.spill's children update
void link_child(Tier* t, int sd, uint32_t c) {
    Side& s = t->side[sd];
    Node& cn = s[c];
    const uint32_t p = cn.parent;
    const uint32_t head = idx_find(s, p, s.tok(c), cn.kh);
    cn.snext = NIL;
    if (head == NIL) {  // a new key: the last of p's dict order
        cn.sprev = NIL;
        cn.stail = c;
        Node& pn = s[p];
        cn.kprev = pn.klast;
        cn.knext = NIL;
        if (pn.klast != NIL) s[pn.klast].knext = c;
        else pn.kfirst = c;
        pn.klast = c;
        idx_place(s, c);
    } else {  // kids.append(child)
        Node& h = s[head];
        s[h.stail].snext = c;
        cn.sprev = h.stail;
        h.stail = c;
        cn.kprev = cn.knext = cn.stail = NIL;
        if (sd == DEV) t->n_siblings++;
    }
    Node& pn = s[p];
    pn.n_children++;
    if (sd == DEV && pn.n_children == 2) t->n_branches++;
}

// unlink c from its parent: _unlink / HostTier.drop's kids.remove (the remaining siblings keep their order)
void unlink_child(Tier* t, int sd, uint32_t c) {
    Side& s = t->side[sd];
    Node& cn = s[c];
    const uint32_t p = cn.parent;
    if (cn.sprev != NIL) {  // not the group's first: out of the sibling list
        const uint32_t head = idx_find(s, p, s.tok(c), cn.kh);
        s[cn.sprev].snext = cn.snext;
        if (cn.snext != NIL) s[cn.snext].sprev = cn.sprev;
        else s[head].stail = cn.sprev;
        if (sd == DEV) t->n_siblings--;
    } else if (cn.snext != NIL) {  // the group's first: its next sibling takes its place in the dict order
        const uint32_t nh = cn.snext;
        const uint64_t slot = idx_slot_of(s, c);
        Node& h = s[nh];
        h.sprev = NIL;
        h.stail = cn.stail;
        h.kprev = cn.kprev;
        h.knext = cn.knext;
        Node& pn = s[p];
        if (cn.kprev != NIL) s[cn.kprev].knext = nh;
        else pn.kfirst = nh;
        if (cn.knext != NIL) s[cn.knext].kprev = nh;
        else pn.klast = nh;
        s.index[slot].node = nh;  // the same parent and key: the same probe hash and slot
        if (sd == DEV) t->n_siblings--;
    } else {  // the group empties: del parent.children[key]
        Node& pn = s[p];
        if (cn.kprev != NIL) s[cn.kprev].knext = cn.knext;
        else pn.kfirst = cn.knext;
        if (cn.knext != NIL) s[cn.knext].kprev = cn.kprev;
        else pn.klast = cn.kprev;
        idx_erase(s, c);
    }
    cn.snext = cn.sprev = cn.stail = cn.knext = cn.kprev = NIL;
    Node& pn = s[p];
    pn.n_children--;
    if (sd == DEV && pn.n_children == 1) t->n_branches--;
}

// _level: the nodes one block below `cur` whose key is `key`, over every lineage, in _level's order
inline void level(const Side& s, const std::vector<uint32_t>& cur, const uint32_t* key, uint64_t kh,
                  std::vector<uint32_t>& next) {
    next.clear();
    for (uint32_t p : cur) {
        if (s[p].n_children == 0) continue;
        for (uint32_t c = idx_find(s, p, key, kh); c != NIL; c = s[c].snext) next.push_back(c);
    }
}

inline bool twin_live(const Tier* t, uint32_t dn) {  // Node.twin() is not None
    const Node& d = t->side[DEV][dn];
    return d.twin != NIL && t->side[HOST].live(d.twin, d.twin_ser);
}

// the device path of node id (root excluded, root to node) into t->path
void dev_path(Tier* t, uint32_t node) {
    Side& s = t->side[DEV];
    t->path.clear();
    for (uint32_t x = node; x != 0; x = s[x].parent) t->path.push_back(x);
    std::reverse(t->path.begin(), t->path.end());
}

uint32_t next_epoch(Tier* t) {
    if (++t->epoch == 0) {  // wrapped: clear every mark (by slot, not by any table)
        for (int sd = 0; sd < 2; sd++) {
            Side& s = t->side[sd];
            for (uint32_t id = 0; id < s.n; id++) s[id].mark = 0;
        }
        t->epoch = 1;
    }
    return t->epoch;
}

uint32_t ent_alloc_dev(Tier* t) {
    if (!t->dfree.empty()) {
        uint32_t e = t->dfree.back();
        t->dfree.pop_back();
        return e;
    }
    t->dents.emplace_back();
    return (uint32_t)(t->dents.size() - 1);
}

uint32_t ent_alloc_host(Tier* t) {
    if (!t->hfree.empty()) {
        uint32_t e = t->hfree.back();
        t->hfree.pop_back();
        return e;
    }
    t->hents.emplace_back();
    return (uint32_t)(t->hents.size() - 1);
}

inline bool dent_ok(const Tier* t, int64_t e) {
    return e >= 0 && (size_t)e < t->dents.size() && t->dents[(size_t)e].live;
}
inline bool hent_ok(const Tier* t, int64_t e) {
    return t->has_host && e >= 0 && (size_t)e < t->hents.size() && t->hents[(size_t)e].live;
}

// ---------------------------------------------------------------------------------------------- census
void census_added(Tier* t, uint32_t hn, int64_t j, int64_t* dups, int64_t* nd) {  // HostCensus.added, one node
    const Node& x = t->side[HOST][hn];
    int64_t* prev = t->newest.find(x.ph);
    if (prev == nullptr) {
        t->newest.put_new(x.ph, x.val);
        return;
    }
    const int64_t pv = *prev;
    *prev = x.val;
    int64_t* ex = t->extra.find(x.ph);
    if (ex) ++*ex;
    else t->extra.put_new(x.ph, 1);
    t->dup_units[j % t->shards]++;
    dups[2 * *nd] = x.val;
    dups[2 * *nd + 1] = pv;
    ++*nd;
}

void census_removed(Tier* t, uint32_t hn) {  // HostCensus.removed, one node
    const Node& x = t->side[HOST][hn];
    int64_t* ex = t->extra.find(x.ph);
    if (ex == nullptr) {
        t->newest.erase(x.ph);
        return;
    }
    if (*ex > 1) --*ex;
    else t->extra.erase(x.ph);
    t->dup_units[(x.depth / BLK - 1) % (uint32_t)t->shards]--;
    int64_t* nw = t->newest.find(x.ph);
    if (nw && *nw == x.val) *nw = -1;
}

void census_entry_added(Tier* t, int64_t ph) {
    int64_t* c = t->eph.find(ph);
    if (c == nullptr) {
        t->eph.put_new(ph, 1);
        return;
    }
    t->dup_entries += *c > 0;
    ++*c;
}

void census_entry_removed(Tier* t, int64_t ph) {
    int64_t* c = t->eph.find(ph);
    if (c != nullptr && *c > 1) {
        --*c;
        t->dup_entries--;
    } else {
        t->eph.erase(ph);
    }
}

}  // namespace

// ================================================================================================= C ABI
extern "C" {

int64_t tier_abi_version() { return 1; }

void* tier_new(int64_t shards, int64_t has_host) {
    if (shards < 1 || shards > MAX_SHARDS) return nullptr;
    try {
        std::unique_ptr<Tier> t(new Tier());
        t->shards = (int)shards;
        t->has_host = has_host != 0;
        for (int sd = 0; sd < 2; sd++) {
            Side& s = t->side[sd];
            const uint32_t r = node_alloc(s);  // the root: id 0, serial 1
            std::memset(s.tok(r), 0, BLK * sizeof(uint32_t));
            s.index.assign(1024, Slot{NIL, 0});
            s.mask = 1023;
        }
        if (t->has_host) {  // PrefixCache.__init__: root.host = host.root
            t->side[DEV][0].twin = 0;
            t->side[DEV][0].twin_ser = t->side[HOST][0].serial;
        }
        t->newest.init(1024);
        t->extra.init(1024);
        t->eph.init(1024);
        return t.release();
    } catch (...) {
        return nullptr;
    }
}

void tier_free(void* h) { delete static_cast<Tier*>(h); }

// PrefixCache.enable_log (the device trie must be empty)
int64_t tier_enable_log(void* h) {
    Tier* t = static_cast<Tier*>(h);
    if (t->side[DEV].n_nodes != 0 || t->side[DEV][0].n_below != 0) return E_ASSERT;
    t->dev_log = true;
    return 0;
}

// HostTier.census_on (the host trie must be empty)
int64_t tier_census_on(void* h) {
    Tier* t = static_cast<Tier*>(h);
    if (!t->has_host || t->side[HOST].n_nodes != 0 || t->side[HOST][0].n_below != 0) return E_ASSERT;
    t->census = true;
    return 0;
}

// prefix_hashes over nb whole blocks of toks (hash((h, key)) chained from 0)
void tier_phashes(const uint32_t* toks, int64_t nb, int64_t* out) {
    int64_t h = 0;
    for (int64_t j = 0; j < nb; j++) {
        h = pyhash::chain(h, pyhash::key_hash(toks + j * BLK, BLK));
        out[j] = h;
    }
}

// hash(tuple(toks[0:32])) of each of nb blocks
void tier_key_hashes(const uint32_t* toks, int64_t nb, int64_t* out) {
    for (int64_t j = 0; j < nb; j++) out[j] = pyhash::key_hash(toks + j * BLK, BLK);
}

// ---------------------------------------------------------------------------------------------- device lookups
// PrefixCache.match_path_keys over n tokens (toks: at least the whole blocks below n): out[0] = the deepest entry
// (lowest seq among ties) with depth < n, or -1; out[1] = the deepest block depth < n on any lineage. match(tokens)
// is out[0] (match's last iteration, at depth >= n, takes no entry).
int64_t dv_walk(void* h, const uint32_t* toks, int64_t n, int64_t* out) {
    Tier* t = static_cast<Tier*>(h);
    const Side& s = t->side[DEV];
    t->fa.assign(1, 0);
    uint32_t best = NIL;
    int64_t depth = 0;
    for (int64_t j = 0; j < n / BLK; j++) {
        const int64_t d = (j + 1) * BLK;
        if (d >= n) break;
        const uint32_t* key = toks + j * BLK;
        level(s, t->fa, key, hash_block(key), t->fb);
        if (t->fb.empty()) break;
        depth = d;
        uint32_t lvl = NIL;  // this level's entries: the lowest seq (a deeper level's entry replaces any shallower)
        int64_t lseq = 0;
        for (uint32_t c : t->fb) {
            const uint32_t e = s[c].entry;
            if (e != NIL && (lvl == NIL || t->dents[e].seq < lseq)) {
                lvl = e;
                lseq = t->dents[e].seq;
            }
        }
        if (lvl != NIL) best = lvl;
        t->fa.swap(t->fb);
    }
    out[0] = best == NIL ? -1 : (int64_t)best;
    out[1] = depth;
    return 0;
}

// PrefixCache.find: the entry (lowest seq) of any lineage whose prefix is exactly toks[:depth], else -1
int64_t dv_find(void* h, const uint32_t* toks, int64_t depth) {
    Tier* t = static_cast<Tier*>(h);
    const Side& s = t->side[DEV];
    t->fa.assign(1, 0);
    for (int64_t j = 0; j < depth / BLK; j++) {
        const uint32_t* key = toks + j * BLK;
        level(s, t->fa, key, hash_block(key), t->fb);
        if (t->fb.empty()) return -1;
        t->fa.swap(t->fb);
    }
    uint32_t best = NIL;
    int64_t bseq = 0;
    for (uint32_t c : t->fa) {
        const uint32_t e = s[c].entry;
        if (e != NIL && (best == NIL || t->dents[e].seq < bseq)) {
            best = e;
            bseq = t->dents[e].seq;
        }
    }
    return best == NIL ? -1 : (int64_t)best;
}

// best_path_depth_keys: max(device path depth, host path depth) of the prompt of n tokens
int64_t tier_best_path(void* h, const uint32_t* toks, int64_t n) {
    Tier* t = static_cast<Tier*>(h);
    int64_t best = 0;
    for (int sd = 0; sd < (t->has_host ? 2 : 1); sd++) {
        const Side& s = t->side[sd];
        t->fa.assign(1, 0);
        int64_t depth = 0;
        for (int64_t j = 0; j < n / BLK; j++) {
            const int64_t d = (j + 1) * BLK;
            if (d >= n) break;
            const uint32_t* key = toks + j * BLK;
            level(s, t->fa, key, hash_block(key), t->fb);
            if (t->fb.empty()) break;
            depth = d;
            t->fa.swap(t->fb);
        }
        best = std::max(best, depth);
    }
    return best;
}

// ---------------------------------------------------------------------------------------------- device insert
// PrefixCache.insert's trie part (the caller checked `find` for a duplicate): follow the lineage of blocks from the
// root (_walk), add nodes for blocks [j, depth / 32) linking them to the host path where it is alive, then the entry
// (seq) and the subtree counts. out: [entry id, j (the first new block), node id, node serial, node ph].
// The host path (hp_ids / hp_ser, n_hp nodes from the root) is checked before anything changes.
int64_t dv_insert(void* h, const uint32_t* toks, const int64_t* blocks, int64_t depth, int64_t seq,
                  const uint32_t* hp_ids, const uint64_t* hp_ser, int64_t n_hp, int64_t* out) {
    Tier* t = static_cast<Tier*>(h);
    Side& s = t->side[DEV];
    Side& hs = t->side[HOST];
    const int64_t nb = depth / BLK;
    try {
        // _walk
        uint32_t node = 0;
        int64_t j = 0;
        for (; j < nb; j++) {
            const uint32_t* key = toks + j * BLK;
            uint32_t found = NIL;
            if (s[node].n_children)
                for (uint32_t c = idx_find(s, node, key, hash_block(key)); c != NIL; c = s[c].snext)
                    if (s[c].val == blocks[j]) {
                        found = c;
                        break;
                    }
            if (found == NIL) break;
            node = found;
        }
        // the host links the new nodes take: host_path[jj] when alive, asserted to continue the parent's twin
        if (n_hp > 0 && !t->has_host) return E_ARG;
        uint32_t ptwin = NIL;  // the twin of the new node's parent (NIL: None)
        uint64_t ptwin_ser = 0;
        if (j < nb && n_hp > j) {
            if (twin_live(t, node)) {
                ptwin = s[node].twin;
                ptwin_ser = s[node].twin_ser;
            }
            for (int64_t jj = j; jj < nb; jj++) {
                if (jj < n_hp && hs.live(hp_ids[jj], hp_ser[jj])) {
                    const Node& hn = hs[hp_ids[jj]];
                    if (std::memcmp(hs.tok(hp_ids[jj]), toks + jj * BLK, BLK * sizeof(uint32_t)) != 0 ||
                        ptwin == NIL || hn.parent != ptwin || !hs.live(ptwin, ptwin_ser))
                        return E_HPATH;
                    ptwin = hp_ids[jj];
                    ptwin_ser = hp_ser[jj];
                } else {
                    ptwin = NIL;
                }
            }
        }
        idx_reserve(s, (uint64_t)(nb - j));
        for (int64_t jj = j; jj < nb; jj++) {
            const uint32_t c = node_alloc(s);
            Node& cn = s[c];
            const uint32_t* key = toks + jj * BLK;
            std::memcpy(s.tok(c), key, BLK * sizeof(uint32_t));
            cn.parent = node;
            cn.depth = (uint32_t)((jj + 1) * BLK);
            cn.val = blocks[jj];
            cn.kh = hash_block(key);
            cn.ph = t->dev_log ? pyhash::chain(s[node].ph, pyhash::key_hash(key, BLK)) : 0;
            if (jj < n_hp && hs.live(hp_ids[jj], hp_ser[jj])) {
                cn.twin = hp_ids[jj];
                cn.twin_ser = hp_ser[jj];
            }
            link_child(t, DEV, c);
            s.n_nodes++;
            node = c;
        }
        if (s[node].entry != NIL) return E_ENTRY;
        const uint32_t e = ent_alloc_dev(t);
        t->dents[e].node = node;
        t->dents[e].live = 1;
        t->dents[e].seq = seq;
        s[node].entry = e;
        for (uint32_t x = node; x != NIL; x = s[x].parent) s[x].n_below++;
        out[0] = e;
        out[1] = j;
        out[2] = node;
        out[3] = (int64_t)s[node].serial;
        out[4] = s[node].ph;
        return 0;
    } catch (...) {
        return E_NOMEM;
    }
}

// PrefixCache.evict's trie part: clear the entry, decrement the subtree counts to the root, prune the nodes left with
// no entry below (deepest first); their blocks go to out (cap >= the entry's depth / 32). Returns their count.
int64_t dv_evict(void* h, int64_t eid, int64_t* out, int64_t cap) {
    Tier* t = static_cast<Tier*>(h);
    if (!dent_ok(t, eid)) return E_STALE;
    Side& s = t->side[DEV];
    uint32_t node = t->dents[(size_t)eid].node;
    if ((int64_t)(s[node].depth / BLK) > cap) return E_ARG;
    s[node].entry = NIL;
    for (uint32_t x = node; x != NIL; x = s[x].parent) s[x].n_below--;
    int64_t k = 0;
    while (node != 0 && s[node].n_below == 0) {
        if (s[node].n_children) return E_CHILDREN;
        const uint32_t parent = s[node].parent;
        unlink_child(t, DEV, node);
        out[k++] = s[node].val;
        node_free(s, node);
        s.n_nodes--;
        node = parent;
    }
    t->dents[(size_t)eid].live = 0;
    t->dents[(size_t)eid].node = NIL;
    t->dfree.push_back((uint32_t)eid);
    return k;
}

// n_below of each entry's node (Entry.leaf / superseded / eviction_class); -1 for a dead id
void dv_nbelow(void* h, const int64_t* eids, int64_t n, int64_t* out) {
    Tier* t = static_cast<Tier*>(h);
    for (int64_t i = 0; i < n; i++)
        out[i] = dent_ok(t, eids[i]) ? (int64_t)t->side[DEV][t->dents[(size_t)eids[i]].node].n_below : -1;
}

// the device entry's node: [id, serial, depth, twin state]; twin state -2: no live twin, -1: a live twin without an
// entry, >= 0: the twin's host entry id
int64_t dv_entry_node(void* h, int64_t eid, int64_t* out) {
    Tier* t = static_cast<Tier*>(h);
    if (!dent_ok(t, eid)) return E_STALE;
    const uint32_t node = t->dents[(size_t)eid].node;
    const Node& d = t->side[DEV][node];
    out[0] = node;
    out[1] = (int64_t)d.serial;
    out[2] = d.depth;
    if (!twin_live(t, node)) out[3] = -2;
    else {
        const uint32_t he = t->side[HOST][d.twin].entry;
        out[3] = he == NIL ? -1 : (int64_t)he;
    }
    return 0;
}

// pd_prefill_sched._proactive_spill's candidate test of each entry: n_below == 1 and its node has no live twin
void dv_untwinned_leaves(void* h, const int64_t* eids, int64_t n, int64_t* out) {
    Tier* t = static_cast<Tier*>(h);
    for (int64_t i = 0; i < n; i++) {
        if (!dent_ok(t, eids[i])) {
            out[i] = -1;
            continue;
        }
        const uint32_t node = t->dents[(size_t)eids[i]].node;
        out[i] = t->side[DEV][node].n_below == 1 && !twin_live(t, node);
    }
}

// _proactive_spill's upward walk from an entry's node: while not the root and without a live twin, count the steps and
// keep the shallowest entry at least host_min deep. Returns its entry id (-1: none); out: [steps, anc_steps,
// the entry node has a live twin (the loop's condition)]
int64_t dv_untwinned_walk(void* h, int64_t eid, int64_t host_min, int64_t* out) {
    Tier* t = static_cast<Tier*>(h);
    if (!dent_ok(t, eid)) return E_STALE;
    const Side& s = t->side[DEV];
    uint32_t n = t->dents[(size_t)eid].node;
    out[2] = twin_live(t, n);
    int64_t steps = 0, anc_steps = 0;
    uint32_t anc = NIL;
    while (n != 0 && !twin_live(t, n)) {
        steps++;
        const uint32_t ae = s[n].entry;
        if (ae != NIL && (int64_t)s[n].depth >= host_min) {
            anc = ae;
            anc_steps = steps;
        }
        n = s[n].parent;
    }
    out[0] = steps;
    out[1] = anc_steps;
    return anc == NIL ? -1 : (int64_t)anc;
}

// reclaimable(): the blocks of the pinned entries' paths, each node once, in the walk order (an entry's node up to the
// root, stopping at a node already walked)
int64_t dv_pinned_blocks(void* h, const int64_t* eids, int64_t n, int64_t* out, int64_t cap) {
    Tier* t = static_cast<Tier*>(h);
    Side& s = t->side[DEV];
    for (int64_t i = 0; i < n; i++)
        if (!dent_ok(t, eids[i])) return E_STALE;
    const uint32_t ep = next_epoch(t);
    int64_t k = 0;
    for (int64_t i = 0; i < n; i++) {
        for (uint32_t x = t->dents[(size_t)eids[i]].node; x != 0 && s[x].mark != ep; x = s[x].parent) {
            if (k >= cap) return E_ARG;
            s[x].mark = ep;
            out[k++] = s[x].val;
        }
    }
    return k;
}

// reclaimable_scan(): the blocks of every node off the pinned entries' paths (node id order)
int64_t dv_unpinned_blocks(void* h, const int64_t* eids, int64_t n, int64_t* out, int64_t cap) {
    Tier* t = static_cast<Tier*>(h);
    Side& s = t->side[DEV];
    for (int64_t i = 0; i < n; i++)
        if (!dent_ok(t, eids[i])) return E_STALE;
    const uint32_t ep = next_epoch(t);
    for (int64_t i = 0; i < n; i++)
        for (uint32_t x = t->dents[(size_t)eids[i]].node; x != 0 && s[x].mark != ep; x = s[x].parent) s[x].mark = ep;
    int64_t k = 0;
    for (uint32_t id = 1; id < s.n; id++) {
        if (!s[id].alive || s[id].mark == ep) continue;
        if (k >= cap) return E_ARG;
        out[k++] = s[id].val;
    }
    return k;
}

// counts: [device nodes, branches, siblings, the root's children, host nodes, hb_next, dup_entries, slots in use
// (device, host), free slots (device, host)]
void tier_counts(void* h, int64_t* out) {
    Tier* t = static_cast<Tier*>(h);
    out[0] = (int64_t)t->side[DEV].n_nodes;
    out[1] = t->n_branches;
    out[2] = t->n_siblings;
    out[3] = t->side[DEV][0].n_children;
    out[4] = (int64_t)t->side[HOST].n_nodes;
    out[5] = t->hb_next;
    out[6] = t->dup_entries;
    out[7] = t->side[DEV].n;
    out[8] = t->side[HOST].n;
    out[9] = (int64_t)t->side[DEV].n_free;
    out[10] = (int64_t)t->side[HOST].n_free;
}

// ---------------------------------------------------------------------------------------------- host lookups
// HostTier.match_path_keys over n tokens: out[0] = the deepest host entry (lowest seq among ties) with depth < n whose
// MTP hook allows it (nxt None, or nxt == nt[depth]; nt: the prompt's tokens, may be null when no entry has one),
// or -1; out[1] = the deepest block depth < n on any host lineage.
int64_t hs_walk(void* h, const uint32_t* toks, int64_t n, const uint32_t* nt, int64_t* out) {
    Tier* t = static_cast<Tier*>(h);
    if (!t->has_host) return E_ARG;
    const Side& s = t->side[HOST];
    t->fa.assign(1, 0);
    uint32_t best = NIL;
    int64_t depth = 0;
    for (int64_t j = 0; j < n / BLK; j++) {
        const int64_t d = (j + 1) * BLK;
        if (d >= n) break;
        const uint32_t* key = toks + j * BLK;
        level(s, t->fa, key, hash_block(key), t->fb);
        if (t->fb.empty()) break;
        depth = d;
        uint32_t lvl = NIL;  // as dv_walk: this level's lowest seq replaces any shallower level's
        int64_t lseq = 0;
        for (uint32_t c : t->fb) {
            const uint32_t e = s[c].entry;
            if (e == NIL) continue;
            const HEnt& he = t->hents[e];
            if (he.has_nxt && (nt == nullptr || (int64_t)nt[s[c].depth] != he.nxt)) continue;
            if (lvl == NIL || he.seq < lseq) {
                lvl = e;
                lseq = he.seq;
            }
        }
        if (lvl != NIL) best = lvl;
        t->fa.swap(t->fb);
    }
    out[0] = best == NIL ? -1 : (int64_t)best;
    out[1] = depth;
    return 0;
}

// HostTier._plan of the device entry's path: out[0] = j0 (leading nodes with a live twin), out[1] = a new host entry
// is needed, out[2] = the path's length
int64_t hs_plan(void* h, int64_t eid, int64_t* out) {
    Tier* t = static_cast<Tier*>(h);
    if (!t->has_host) return E_ARG;
    if (!dent_ok(t, eid)) return E_STALE;
    dev_path(t, t->dents[(size_t)eid].node);
    const int64_t n = (int64_t)t->path.size();
    int64_t j0 = 0;
    while (j0 < n && twin_live(t, t->path[(size_t)j0])) j0++;
    for (int64_t j = j0; j < n; j++)
        if (twin_live(t, t->path[(size_t)j])) return E_TWINS;
    bool new_entry = true;
    if (j0 == n && n > 0) new_entry = t->side[HOST][t->side[DEV][t->path[(size_t)(n - 1)]].twin].entry == NIL;
    out[0] = j0;
    out[1] = new_entry;
    out[2] = n;
    return 0;
}

// HostTier.spill's trie part, after its room is made (the caller's _plan gave j0 and new_entry): host nodes for the
// device path's blocks [j0, n) under the deepest twin (or the root), each linked as its device node's twin; with
// new_entry a host entry (seq, MTP hook) at the path's end and its subtree counts, else the existing entry there.
// pairs: (device block, hb) of the new nodes; dups (census on): (hb, the hb of the path's newest live copy before it
// or -1) of the new nodes whose token path a live node held already. out: [new nodes, dups, host entry id, its
// node's ph, its node id, its node serial].
int64_t hs_spill(void* h, int64_t eid, int64_t j0, int64_t new_entry, int64_t seq, int64_t has_nxt, int64_t nxt,
                 int64_t* pairs, int64_t* dups, int64_t* out) {
    Tier* t = static_cast<Tier*>(h);
    if (!t->has_host) return E_ARG;
    if (!dent_ok(t, eid)) return E_STALE;
    Side& ds = t->side[DEV];
    Side& hs = t->side[HOST];
    try {
        dev_path(t, t->dents[(size_t)eid].node);
        const int64_t n = (int64_t)t->path.size();
        if (j0 < 0 || j0 > n) return E_ARG;
        uint32_t hp = j0 ? ds[t->path[(size_t)(j0 - 1)]].twin : 0;
        if (j0 && !twin_live(t, t->path[(size_t)(j0 - 1)])) return E_TWINS;
        idx_reserve(hs, (uint64_t)(n - j0));
        int64_t nd = 0;
        for (int64_t j = j0; j < n; j++) {
            const uint32_t dn = t->path[(size_t)j];
            const uint32_t c = node_alloc(hs);
            Node& hn = hs[c];
            std::memcpy(hs.tok(c), ds.tok(dn), BLK * sizeof(uint32_t));
            hn.parent = hp;
            hn.depth = (uint32_t)((j + 1) * BLK);
            hn.val = t->hb_next++;
            hn.kh = ds[dn].kh;
            hn.ph = pyhash::chain(hs[hp].ph, pyhash::key_hash(hs.tok(c), BLK));
            link_child(t, HOST, c);
            Node& d = ds[dn];
            d.twin = c;
            d.twin_ser = hn.serial;
            pairs[2 * (j - j0)] = d.val;
            pairs[2 * (j - j0) + 1] = hn.val;
            hs.n_nodes++;
            if (t->census) census_added(t, c, j, dups, &nd);
            hp = c;
        }
        if (j0 == n && n > 0) hp = ds[t->path[(size_t)(n - 1)]].twin;
        uint32_t he;
        if (new_entry) {
            if (hs[hp].entry != NIL) return E_ASSERT;
            he = ent_alloc_host(t);
            HEnt& x = t->hents[he];
            x.node = hp;
            x.live = 1;
            x.seq = seq;
            x.has_nxt = has_nxt != 0;
            x.nxt = nxt;
            hs[hp].entry = he;
            for (uint32_t y = hp; y != NIL; y = hs[y].parent) hs[y].n_below++;
            if (t->census) census_entry_added(t, hs[hp].ph);
        } else {
            he = hs[hp].entry;
            if (he == NIL) return E_ASSERT;
        }
        out[0] = n - j0;
        out[1] = nd;
        out[2] = he;
        out[3] = hs[hp].ph;
        out[4] = hp;
        out[5] = (int64_t)hs[hp].serial;
        return 0;
    } catch (...) {
        return E_NOMEM;
    }
}

// HostTier.drop's trie part: clear the entry, decrement the subtree counts to the root, prune the nodes left with no
// entry below (deepest first; their hbs to pruned, the census's removal of each), the census's entry removal. Before
// anything changes, the entry's whole path (root excluded, root first) goes to path_ids / path_ser / path_hbs (the
// dropped entry's frozen HostEntry.path / hbs). Returns the pruned count.
int64_t hs_drop(void* h, int64_t hid, int64_t* pruned, uint32_t* path_ids, uint64_t* path_ser, int64_t* path_hbs,
                int64_t cap) {
    Tier* t = static_cast<Tier*>(h);
    if (!hent_ok(t, hid)) return E_STALE;
    Side& s = t->side[HOST];
    uint32_t node = t->hents[(size_t)hid].node;
    const int64_t m = s[node].depth / BLK;
    if (m > cap) return E_ARG;
    {
        int64_t i = m;
        for (uint32_t x = node; x != 0; x = s[x].parent) {
            --i;
            path_ids[i] = x;
            path_ser[i] = s[x].serial;
            path_hbs[i] = s[x].val;
        }
    }
    if (t->census) census_entry_removed(t, s[node].ph);
    s[node].entry = NIL;
    for (uint32_t x = node; x != NIL; x = s[x].parent) s[x].n_below--;
    int64_t k = 0;
    while (node != 0 && s[node].n_below == 0) {
        if (s[node].n_children) return E_CHILDREN;
        const uint32_t parent = s[node].parent;
        unlink_child(t, HOST, node);
        pruned[k++] = s[node].val;
        if (t->census) census_removed(t, node);
        node_free(s, node);
        s.n_nodes--;
        node = parent;
    }
    t->hents[(size_t)hid].live = 0;
    t->hents[(size_t)hid].node = NIL;
    t->hfree.push_back((uint32_t)hid);
    return k;
}

// HostTier._prune_ancestors' candidates: the host entries above the entry on its path, nearest first
int64_t hs_ancestors(void* h, int64_t hid, int64_t* out, int64_t cap) {
    Tier* t = static_cast<Tier*>(h);
    if (!hent_ok(t, hid)) return E_STALE;
    const Side& s = t->side[HOST];
    int64_t k = 0;
    for (uint32_t x = s[t->hents[(size_t)hid].node].parent; x != NIL && x != 0; x = s[x].parent)
        if (s[x].entry != NIL) {
            if (k >= cap) return E_ARG;
            out[k++] = s[x].entry;
        }
    return k;
}

// HostEntry.path / hbs of a live entry: its nodes (root excluded, root first): ids, serials, hbs. Returns the count.
int64_t hs_path(void* h, int64_t hid, uint32_t* ids, uint64_t* ser, int64_t* hbs, int64_t cap) {
    Tier* t = static_cast<Tier*>(h);
    if (!hent_ok(t, hid)) return E_STALE;
    const Side& s = t->side[HOST];
    const uint32_t node = t->hents[(size_t)hid].node;
    const int64_t m = s[node].depth / BLK;
    if (m > cap) return E_ARG;
    int64_t i = m;
    for (uint32_t x = node; x != 0; x = s[x].parent) {
        --i;
        if (ids) ids[i] = x;
        if (ser) ser[i] = s[x].serial;
        if (hbs) hbs[i] = s[x].val;
    }
    return m;
}

// HostTier.alive_prefix: the leading nodes of a host path still in the trie
int64_t hs_alive_prefix(void* h, const uint32_t* ids, const uint64_t* ser, int64_t n) {
    Tier* t = static_cast<Tier*>(h);
    const Side& s = t->side[HOST];
    int64_t k = 0;
    while (k < n && s.live(ids[k], ser[k])) k++;
    return k;
}

// HostTier.export_hold_of(path, k) from path[k - 1] (alive): its entry, else the first entry below it down the first
// child (dict order, then sibling order) with an entry below it
int64_t hs_export_hold(void* h, uint32_t id, uint64_t ser) {
    Tier* t = static_cast<Tier*>(h);
    const Side& s = t->side[HOST];
    if (!s.live(id, ser) || id == 0) return E_STALE;
    uint32_t n = id;
    while (s[n].entry == NIL) {
        uint32_t nx = NIL;
        for (uint32_t g = s[n].kfirst; g != NIL && nx == NIL; g = s[g].knext)
            for (uint32_t c = g; c != NIL; c = s[c].snext)
                if (s[c].n_below > 0) {
                    nx = c;
                    break;
                }
        if (nx == NIL) return E_NEXT;
        n = nx;
    }
    return s[n].entry;
}

// HostTier._no_drop_room's simulation: the candidates (redundant copies, in their drop order) are dropped one by one
// as `drop` would (each one's state; the nodes no other entry's path holds: walked up while every entry below a node
// is a dropped candidate, never past a node with more entries below than candidates), the device path's host twins it
// frees shortening its host prefix (j, from j0); after each, whether the path fits (blocks [j, n) and one state per
// shard within cap). Returns the number of candidates taken (0: none fits).
int64_t hs_nodrop_sim(void* h, int64_t eid, const int64_t* cand, int64_t ncand, const int64_t* used0, int64_t cap,
                      int64_t st, int64_t j0, int64_t n) {
    Tier* t = static_cast<Tier*>(h);
    if (!t->has_host || !dent_ok(t, eid)) return E_STALE;
    for (int64_t i = 0; i < ncand; i++)
        if (!hent_ok(t, cand[i])) return E_STALE;
    Side& hs = t->side[HOST];
    const Side& ds = t->side[DEV];
    dev_path(t, t->dents[(size_t)eid].node);
    if ((int64_t)t->path.size() != n || j0 < 0 || j0 > n) return E_ARG;
    const int S = t->shards;
    int64_t used[MAX_SHARDS];
    for (int sh = 0; sh < S; sh++) used[sh] = used0[sh];
    const uint32_t ep = next_epoch(t);
    int64_t j = j0;
    for (int64_t k = 0; k < ncand; k++) {
        for (int sh = 0; sh < S; sh++) used[sh] -= st;
        uint32_t x = t->hents[(size_t)cand[k]].node;
        bool freeing = true;
        while (hs[x].parent != NIL && (int64_t)hs[x].n_below <= ncand) {
            Node& xn = hs[x];
            if (xn.mark != ep) {
                xn.mark = ep;
                xn.aux = 0;
            }
            const uint32_t d = ++xn.aux;
            if (freeing && xn.n_below == d) {
                const int64_t i = (int64_t)xn.depth / BLK - 1;
                used[i % S] -= 1;
                if (i < j) {
                    const Node& dn = ds[t->path[(size_t)i]];
                    if (dn.twin == x && hs.live(x, dn.twin_ser)) j = i;
                }
            } else {
                freeing = false;
            }
            x = xn.parent;
        }
        bool fits = true;
        for (int sh = 0; sh < S && fits; sh++) {
            const int64_t blocks = (n - sh + S - 1) / S - (j - sh + S - 1) / S;
            fits = used[sh] + st + blocks <= cap;
        }
        if (fits) return k + 1;
    }
    return 0;
}

// the host entry's node: [id, serial, depth, ph]
int64_t hs_entry_node(void* h, int64_t hid, int64_t* out) {
    Tier* t = static_cast<Tier*>(h);
    if (!hent_ok(t, hid)) return E_STALE;
    const uint32_t node = t->hents[(size_t)hid].node;
    const Node& x = t->side[HOST][node];
    out[0] = node;
    out[1] = (int64_t)x.serial;
    out[2] = x.depth;
    out[3] = x.ph;
    return 0;
}

// the census's duplicate units per shard
void cs_dup_units(void* h, int64_t* out) {
    Tier* t = static_cast<Tier*>(h);
    for (int sh = 0; sh < t->shards; sh++) out[sh] = t->dup_units[sh];
}

// a census map's pairs sorted by key (which: 0 newest, 1 extra, 2 eph): diagnostics and the self-test's dumps only
int64_t cs_dump(void* h, int64_t which, int64_t* out, int64_t cap) {
    Tier* t = static_cast<Tier*>(h);
    const I64Map* m = which == 0 ? &t->newest : which == 1 ? &t->extra : which == 2 ? &t->eph : nullptr;
    if (m == nullptr) return E_ARG;
    if ((int64_t)m->count * 2 > cap) return -(int64_t)m->count * 2 - 16;  // the size needed (as a code below -16)
    std::vector<std::pair<int64_t, int64_t>> v;
    v.reserve(m->count);
    for (size_t i = 0; i < m->full.size(); i++)
        if (m->full[i]) v.emplace_back(m->keys[i], m->vals[i]);
    std::sort(v.begin(), v.end());
    for (size_t i = 0; i < v.size(); i++) {
        out[2 * i] = v[i].first;
        out[2 * i + 1] = v[i].second;
    }
    return (int64_t)v.size();
}

// ---------------------------------------------------------------------------------------------- views and dumps
// a node (side 0 device, 1 host): [parent id, parent serial, entry, n_below, n_children, depth, val, ph, twin id,
// twin serial, twin live, alive]; returns 1 when alive, else 0 (out untouched)
int64_t nd_info(void* h, int64_t sd, uint32_t id, uint64_t ser, int64_t* out) {
    Tier* t = static_cast<Tier*>(h);
    if (sd != DEV && sd != HOST) return E_ARG;
    const Side& s = t->side[sd];
    if (!s.live(id, ser)) return 0;
    const Node& x = s[id];
    out[0] = x.parent == NIL ? -1 : (int64_t)x.parent;
    out[1] = x.parent == NIL ? 0 : (int64_t)s[x.parent].serial;
    out[2] = x.entry == NIL ? -1 : (int64_t)x.entry;
    out[3] = x.n_below;
    out[4] = x.n_children;
    out[5] = x.depth;
    out[6] = x.val;
    out[7] = x.ph;
    out[8] = x.twin == NIL ? -1 : (int64_t)x.twin;
    out[9] = (int64_t)x.twin_ser;
    out[10] = sd == DEV && twin_live(t, id);
    out[11] = 1;
    return 1;
}

// the root's [id, serial]
void nd_root(void* h, int64_t sd, int64_t* out) {
    Tier* t = static_cast<Tier*>(h);
    out[0] = 0;
    out[1] = (int64_t)t->side[sd == HOST ? HOST : DEV][0].serial;
}

// a node's children in dict order (key groups, then siblings): ids and serials; returns the count
int64_t nd_children(void* h, int64_t sd, uint32_t id, uint64_t ser, uint32_t* ids, uint64_t* sers, int64_t cap) {
    Tier* t = static_cast<Tier*>(h);
    if (sd != DEV && sd != HOST) return E_ARG;
    const Side& s = t->side[sd];
    if (!s.live(id, ser)) return E_STALE;
    int64_t k = 0;
    for (uint32_t g = s[id].kfirst; g != NIL; g = s[g].knext)
        for (uint32_t c = g; c != NIL; c = s[c].snext) {
            if (k >= cap) return E_ARG;
            ids[k] = c;
            sers[k] = s[c].serial;
            k++;
        }
    return k;
}

// a node's 32 tokens
int64_t nd_key(void* h, int64_t sd, uint32_t id, uint64_t ser, uint32_t* out) {
    Tier* t = static_cast<Tier*>(h);
    if (sd != DEV && sd != HOST) return E_ARG;
    const Side& s = t->side[sd];
    if (!s.live(id, ser) || id == 0) return E_STALE;
    std::memcpy(out, s.tok(id), BLK * sizeof(uint32_t));
    return 0;
}

// The whole trie in preorder (the root first; children in dict order), 9 values per node: depth, hash(key) (0 for
// the root), val, n_below, n_children, ph, entry id (-1), the live twin's hb (-1: none, dead, or the root's) and
// whether the twin link is live (-1: no link; device), or the number of key groups and 0 (host). Returns the values
// written.
int64_t tier_dump(void* h, int64_t sd, int64_t* out, int64_t cap) {
    Tier* t = static_cast<Tier*>(h);
    if (sd != DEV && sd != HOST) return E_ARG;
    const Side& s = t->side[sd];
    const Side& hs = t->side[HOST];
    std::vector<uint32_t> stack(1, 0), kids;
    int64_t k = 0;
    while (!stack.empty()) {
        const uint32_t id = stack.back();
        stack.pop_back();
        if (k + 9 > cap) return E_ARG;
        const Node& x = s[id];
        out[k++] = x.depth;
        out[k++] = id == 0 ? 0 : pyhash::key_hash(s.tok(id), BLK);
        out[k++] = id == 0 ? -1 : x.val;
        out[k++] = x.n_below;
        out[k++] = x.n_children;
        out[k++] = x.ph;
        out[k++] = x.entry == NIL ? -1 : (int64_t)x.entry;
        if (sd == DEV) {  // a dead twin's slot may hold another node now: its hb only while it lives
            out[k++] = (x.twin == NIL || id == 0 || !twin_live(t, id)) ? -1 : hs[x.twin].val;
            out[k++] = x.twin == NIL ? -1 : (int64_t)twin_live(t, id);
        } else {
            int64_t groups = 0;
            for (uint32_t g = x.kfirst; g != NIL; g = s[g].knext) groups++;
            out[k++] = groups;
            out[k++] = 0;
        }
        kids.clear();
        for (uint32_t g = x.kfirst; g != NIL; g = s[g].knext)
            for (uint32_t c = g; c != NIL; c = s[c].snext) kids.push_back(c);
        for (size_t i = kids.size(); i-- > 0;) stack.push_back(kids[i]);
    }
    return k;
}

// memory: [device slab bytes, host slab bytes, census map bytes, entry table bytes, device nodes, host nodes]
void tier_bytes(void* h, int64_t* out) {
    Tier* t = static_cast<Tier*>(h);
    out[0] = (int64_t)t->side[DEV].bytes();
    out[1] = (int64_t)t->side[HOST].bytes();
    out[2] = (int64_t)(t->newest.bytes() + t->extra.bytes() + t->eph.bytes());
    out[3] = (int64_t)(t->dents.capacity() * sizeof(DEnt) + t->hents.capacity() * sizeof(HEnt) +
                       (t->dfree.capacity() + t->hfree.capacity()) * 4);
    out[4] = (int64_t)t->side[DEV].n_nodes;
    out[5] = (int64_t)t->side[HOST].n_nodes;
}

}  // extern "C"
