// Plan 121 step 1: a P/D pool's shared-memory control ring (FLASHNEXT_SHM_RING=exchange,agree; service/shm_ring.py).
//
// One ring per pool: a memfd the supervisor creates, sizes and stamps (shm_ring.create), mapped read-write by every
// rank of the pool. It carries what the pool's Gloo collectives carry today, with the same bytes and results:
// - exchange (replica.RecordExchange): the leader (rank 0) appends each exchange's payload as one message: the exact
//   bytes it would broadcast, with their length and crc32, in an index slot and a byte ring. Every follower reads every
//   message in seq order (a slot that does not hold the awaited seq is fatal: E_SEQ), copies it out and marks it
//   consumed. The writer reuses an index slot or ring bytes only once every follower consumed them (back-pressure:
//   E_FULL; the caller reads sr_space_token, retries, and sleeps in sr_space_sleep until a follower consumes). A
//   message is never split at the ring's end (the writer skips to the start).
//   A payload larger than half the ring goes through Gloo (F_BIG: the message carries only its length and crc32).
// - agree (pd_rank.agree_flags): each rank writes its k flags into its slot of the generation and arrives; the last
//   arriver checks every rank sent k flags, computes the element-wise MIN in rank order and publishes the generation.
//   Two generations alternate: a slot is rewritten only once every rank has read the result that used it.
// Waits: a spin of at most spin_ns (the caller binds sr_publish, sr_read, sr_consume, sr_agree and sr_agree_wait with
// ctypes.PyDLL, so the GIL stays held, or, binding "cdll", with ctypes.CDLL, so each call releases it), then futex
// sleeps of at most slice_ns each (sr_sleep, sr_space_sleep and sr_agree_sleep are bound with ctypes.CDLL: the GIL is
// released while asleep). A writer wakes sleepers only when one registered, so the fast path makes no system call.
// Any rank can abort the ring (sr_abort): every wait then returns E_ABORT at once. Memory order: every shared word is
// accessed with __atomic builtins, sequentially consistent.

#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace {

constexpr uint64_t MAGIC = 0x31474e4952534e46ull;  // "FNSRING1", little-endian
constexpr uint32_t VERSION = 1;
constexpr int64_t ABI = 1;

// header (byte offsets, mirrored in shm_ring.py); every word another process writes sits on its own 64-byte line
constexpr size_t O_MAGIC = 0;     // u64
constexpr size_t O_VERSION = 8;   // u32
constexpr size_t O_WORLD = 12;    // u32: ranks of the pool (rank 0 writes the exchange)
constexpr size_t O_CAP = 16;      // u64: ring bytes
constexpr size_t O_NIDX = 24;     // u32: index slots
constexpr size_t O_KMAX = 28;     // u32: flags per agree, at most
constexpr size_t O_IDX = 32;      // u64: offset of the index
constexpr size_t O_AGREE = 40;    // u64: offset of the agree slots
constexpr size_t O_DATA = 48;     // u64: offset of the ring bytes
constexpr size_t O_TOTAL = 56;    // u64: bytes of the whole mapping
constexpr size_t O_WSEQ = 64;     // u64: the last message published
constexpr size_t O_WHEAD = 72;    // u64: the writer's byte head (monotonic; only the writer writes it)
constexpr size_t O_WFUTEX = 128;  // u32: bumped on every publish; u32 sleepers at +4
constexpr size_t O_ABORT = 192;   // u32: abort flag; i32 aborting rank at +4 (-1: none); i64 code at +8
constexpr size_t O_SFUTEX = 256;  // u32: bumped on every consume; u32 "the writer sleeps" at +4
constexpr size_t O_ARRIVE = 320;  // u64 arrivals of generation parity 0 at +0, parity 1 at +64
constexpr size_t O_DONE = 448;    // u64: the last completed agree generation (0: none; generations count from 1)
constexpr size_t O_AFUTEX = 512;  // u32: bumped on every completed agree; u32 sleepers at +4
constexpr size_t O_RSEQ = 576;    // u64 per rank, one line each: the last message the rank consumed
constexpr size_t LINE = 64;
constexpr size_t ENTRY = 32;  // index slot: u64 seq, u64 start (monotonic byte position), u64 len, u32 crc, u32 flags

constexpr int64_t E_FULL = -1;    // writer: an index slot or ring bytes are still held by a follower
constexpr int64_t E_ABORT = -2;   // a rank aborted the ring
constexpr int64_t E_SEQ = -3;     // the index slot does not hold the awaited message, or an agree saw more arrivals
constexpr int64_t E_ARG = -4;     // a bad argument (a message too large, too many flags, a rank out of range)
constexpr int64_t E_HDR = -5;     // the mapping's header does not match this ABI or its size
constexpr int64_t E_FLAGS = -6;   // an agree whose ranks sent different flag counts
constexpr uint32_t F_BIG = 1;

inline char* P(void* b, size_t off) { return static_cast<char*>(b) + off; }
inline uint64_t* U64(void* b, size_t off) { return reinterpret_cast<uint64_t*>(P(b, off)); }
inline uint32_t* U32(void* b, size_t off) { return reinterpret_cast<uint32_t*>(P(b, off)); }
inline uint64_t ld(const uint64_t* p) { return __atomic_load_n(p, __ATOMIC_SEQ_CST); }
inline uint32_t ld(const uint32_t* p) { return __atomic_load_n(p, __ATOMIC_SEQ_CST); }
inline void st(uint64_t* p, uint64_t v) { __atomic_store_n(p, v, __ATOMIC_SEQ_CST); }
inline void st(uint32_t* p, uint32_t v) { __atomic_store_n(p, v, __ATOMIC_SEQ_CST); }

inline void relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  asm volatile("yield" ::: "memory");
#endif
}

inline uint64_t now_ns() {
  timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return uint64_t(t.tv_sec) * 1000000000ull + uint64_t(t.tv_nsec);
}

// FUTEX_WAIT / FUTEX_WAKE without FUTEX_PRIVATE_FLAG: the words are shared between processes
inline void futex_wait(uint32_t* w, uint32_t v, int64_t ns) {
  if (ns <= 0) return;
  timespec t{time_t(ns / 1000000000), long(ns % 1000000000)};
  syscall(SYS_futex, w, FUTEX_WAIT, v, &t, nullptr, 0);  // EAGAIN (the word moved), EINTR or ETIMEDOUT: re-checked
}

inline void futex_wake(uint32_t* w, int n) { syscall(SYS_futex, w, FUTEX_WAKE, n, nullptr, nullptr, 0); }

struct Geo {
  uint32_t world, nidx, kmax;
  uint64_t cap, idx, agree, data;
};

inline Geo geo(void* b) {
  return Geo{*U32(b, O_WORLD), *U32(b, O_NIDX), *U32(b, O_KMAX), *U64(b, O_CAP), *U64(b, O_IDX), *U64(b, O_AGREE),
             *U64(b, O_DATA)};
}

inline bool aborted(void* b) { return ld(U32(b, O_ABORT)) != 0; }
inline uint64_t* rseq(void* b, uint32_t r) { return U64(b, O_RSEQ + LINE * r); }
inline char* entry(void* b, const Geo& g, uint64_t s) { return P(b, g.idx + ENTRY * (s % g.nidx)); }
inline uint64_t* eu64(char* e, int i) { return reinterpret_cast<uint64_t*>(e + 8 * i); }
inline uint32_t* eu32(char* e, int i) { return reinterpret_cast<uint32_t*>(e + 24 + 4 * i); }
// agree slot of (parity, rank): [k, flags...]; results of parity p after every slot
inline int64_t* aslot(void* b, const Geo& g, int p, uint32_t r) {
  return reinterpret_cast<int64_t*>(P(b, g.agree)) + (uint64_t(p) * g.world + r) * (g.kmax + 1);
}
inline int64_t* ares(void* b, const Geo& g, int p) {
  return reinterpret_cast<int64_t*>(P(b, g.agree)) + uint64_t(2) * g.world * (g.kmax + 1) + uint64_t(p) * g.kmax;
}

// a bounded spin until ready() (at most spin_ns): true when ready
template <class F>
inline bool spin(void* b, int64_t spin_ns, F ready) {
  if (ready()) return true;
  if (spin_ns <= 0) return false;
  const uint64_t t0 = now_ns();
  for (uint32_t i = 1;; ++i) {
    relax();
    if (ready()) return true;
    if ((i & 31) == 0 && (aborted(b) || now_ns() - t0 >= uint64_t(spin_ns))) return ready();
  }
}

// one futex sleep on word w (bumped by the waker) unless ready(), registered in sleepers: at most slice_ns
template <class F>
inline void sleep_on(void* b, uint32_t* w, uint32_t* sleepers, int64_t slice_ns, F ready) {
  const uint32_t v = ld(w);
  if (ready() || aborted(b)) return;
  __atomic_fetch_add(sleepers, 1, __ATOMIC_SEQ_CST);
  if (!ready() && !aborted(b)) futex_wait(w, v, slice_ns);
  __atomic_fetch_sub(sleepers, 1, __ATOMIC_SEQ_CST);
}

inline void bump_wake(uint32_t* w, uint32_t* sleepers, int n) {
  __atomic_fetch_add(w, 1, __ATOMIC_SEQ_CST);
  if (ld(sleepers)) futex_wake(w, n);
}

}  // namespace

extern "C" {

int64_t sr_abi_version() { return ABI; }

// 0 when the mapping of `nbytes` bytes at b holds a ring of this ABI for `world` ranks, else E_HDR
int64_t sr_check(void* b, int64_t nbytes, int64_t world) {
  if (*U64(b, O_MAGIC) != MAGIC || *U32(b, O_VERSION) != VERSION || *U64(b, O_TOTAL) != uint64_t(nbytes) ||
      *U32(b, O_WORLD) != uint64_t(world))
    return E_HDR;
  const Geo g = geo(b);
  if (g.world < 1 || g.nidx < 2 || g.cap < 2 * LINE || g.cap % LINE || g.idx < O_RSEQ + LINE * g.world ||
      g.agree < g.idx + ENTRY * g.nidx ||
      g.data < g.agree + 8 * (uint64_t(2) * g.world * (g.kmax + 1) + uint64_t(2) * g.kmax) ||
      g.data % LINE || g.data + g.cap > uint64_t(nbytes))
    return E_HDR;
  return 0;
}

// writer: publish message wseq + 1 (its bytes, or with F_BIG only its length and crc). The seq, or E_FULL (an index
// slot or bytes a follower still holds: sr_space_sleep, then retry), E_ARG (longer than half the ring), E_ABORT.
int64_t sr_publish(void* b, const void* data, int64_t len, uint32_t crc, uint32_t flags) {
  if (aborted(b)) return E_ABORT;
  const Geo g = geo(b);
  const uint64_t n = (flags & F_BIG) ? 0 : uint64_t(len);
  if (len < 0 || n > g.cap / 2) return E_ARG;
  const uint64_t s = ld(U64(b, O_WSEQ)) + 1;
  const uint64_t head = *U64(b, O_WHEAD);
  const uint64_t pos = head % g.cap;
  const uint64_t start = (n && pos + n > g.cap) ? head + (g.cap - pos) : head;  // never split at the ring's end
  const uint64_t end = start + (n + LINE - 1) / LINE * LINE;
  uint64_t minr = s - 1;  // the oldest message a follower has not consumed is minr + 1
  for (uint32_t r = 1; r < g.world; ++r) {
    const uint64_t v = ld(rseq(b, r));
    if (v < minr) minr = v;
  }
  if (s - minr > g.nidx) return E_FULL;  // slot s % nidx still holds message s - nidx
  if (minr + 1 < s) {
    const uint64_t tail = ld(eu64(entry(b, g, minr + 1), 1));
    if (end - tail > g.cap) return E_FULL;
  }
  char* e = entry(b, g, s);
  st(eu64(e, 1), start);
  st(eu64(e, 2), uint64_t(len));
  st(eu32(e, 0), crc);
  st(eu32(e, 1), flags);
  st(eu64(e, 0), s);
  if (n) std::memcpy(P(b, g.data + start % g.cap), data, n);
  st(U64(b, O_WHEAD), end);
  st(U64(b, O_WSEQ), s);
  bump_wake(U32(b, O_WFUTEX), U32(b, O_WFUTEX + 4), INT_MAX);
  return int64_t(s);
}

// writer: the consume counter, read before a publish attempt that may find no space (sr_space_sleep's token)
int64_t sr_space_token(void* b) { return int64_t(ld(U32(b, O_SFUTEX))); }

// writer: sleep (at most slice_ns) unless a follower consumed something since `token` was read. 1, or E_ABORT
int64_t sr_space_sleep(void* b, int64_t token, int64_t slice_ns) {
  uint32_t* w = U32(b, O_SFUTEX);
  st(U32(b, O_SFUTEX + 4), 1u);
  if (!aborted(b) && ld(w) == uint32_t(token)) futex_wait(w, uint32_t(token), slice_ns);
  st(U32(b, O_SFUTEX + 4), 0u);
  return aborted(b) ? E_ABORT : 1;
}

// follower: message `want` when published (spinning at most spin_ns): 1 with out = {offset of its bytes in the
// mapping, length, crc32, flags}; 0 not yet; E_SEQ (its index slot holds another message); E_ABORT
int64_t sr_read(void* b, int64_t want, int64_t spin_ns, int64_t* out) {
  uint64_t* wseq = U64(b, O_WSEQ);
  if (!spin(b, spin_ns, [&] { return ld(wseq) >= uint64_t(want); })) return aborted(b) ? E_ABORT : 0;
  const Geo g = geo(b);
  char* e = entry(b, g, uint64_t(want));
  if (ld(eu64(e, 0)) != uint64_t(want)) return E_SEQ;
  out[0] = int64_t(g.data + ld(eu64(e, 1)) % g.cap);
  out[1] = int64_t(ld(eu64(e, 2)));
  out[2] = int64_t(ld(eu32(e, 0)));
  out[3] = int64_t(ld(eu32(e, 1)));
  return 1;
}

// follower: sleep (at most slice_ns) until message `want` is published. 1 published, 0 not yet, E_ABORT
int64_t sr_sleep(void* b, int64_t want, int64_t slice_ns) {
  uint64_t* wseq = U64(b, O_WSEQ);
  auto ready = [&] { return ld(wseq) >= uint64_t(want); };
  sleep_on(b, U32(b, O_WFUTEX), U32(b, O_WFUTEX + 4), slice_ns, ready);
  if (ready()) return 1;
  return aborted(b) ? E_ABORT : 0;
}

// follower `rank`: messages up to `seq` consumed (the writer may reuse their slots and bytes)
int64_t sr_consume(void* b, int64_t rank, int64_t seq) {
  const Geo g = geo(b);
  if (rank < 1 || rank >= int64_t(g.world)) return E_ARG;
  st(rseq(b, uint32_t(rank)), uint64_t(seq));
  bump_wake(U32(b, O_SFUTEX), U32(b, O_SFUTEX + 4), 1);
  return 0;
}

// agree generation `gen` (1, 2, ... on every rank): this rank's k flags in, arrive; the last arriver computes the MIN
// in rank order and publishes. Then as sr_agree_wait.
int64_t sr_agree(void* b, int64_t rank, int64_t gen, const int64_t* flags, int64_t k, int64_t spin_ns, int64_t* out) {
  if (aborted(b)) return E_ABORT;
  const Geo g = geo(b);
  if (rank < 0 || rank >= int64_t(g.world) || k < 0 || k > int64_t(g.kmax) || gen < 1) return E_ARG;
  const int p = int(gen & 1);
  int64_t* slot = aslot(b, g, p, uint32_t(rank));
  slot[0] = k;
  if (k) std::memcpy(slot + 1, flags, size_t(k) * 8);
  const uint64_t n = __atomic_add_fetch(U64(b, O_ARRIVE + LINE * p), 1, __ATOMIC_SEQ_CST);
  if (n > g.world) return E_SEQ;
  if (n == g.world) {
    int64_t* res = ares(b, g, p);
    for (uint32_t r = 0; r < g.world; ++r)
      if (aslot(b, g, p, r)[0] != k) return E_FLAGS;  // the caller aborts the ring: no rank gets a result
    for (int64_t i = 0; i < k; ++i) {
      int64_t m = aslot(b, g, p, 0)[1 + i];
      for (uint32_t r = 1; r < g.world; ++r) {
        const int64_t v = aslot(b, g, p, r)[1 + i];
        if (v < m) m = v;
      }
      res[i] = m;
    }
    st(U64(b, O_ARRIVE + LINE * p), 0);  // for generation gen + 2: every rank arrives there after reading this result
    st(U64(b, O_DONE), uint64_t(gen));
    bump_wake(U32(b, O_AFUTEX), U32(b, O_AFUTEX + 4), INT_MAX);
  }
  uint64_t* done = U64(b, O_DONE);
  if (!spin(b, spin_ns, [&] { return ld(done) >= uint64_t(gen); })) return aborted(b) ? E_ABORT : 0;
  if (k) std::memcpy(out, ares(b, g, p), size_t(k) * 8);
  return 1;
}

// agree generation `gen` complete (spinning at most spin_ns): 1 with out = its k results; 0 not yet; E_ABORT
int64_t sr_agree_wait(void* b, int64_t gen, int64_t k, int64_t spin_ns, int64_t* out) {
  uint64_t* done = U64(b, O_DONE);
  if (!spin(b, spin_ns, [&] { return ld(done) >= uint64_t(gen); })) return aborted(b) ? E_ABORT : 0;
  const Geo g = geo(b);
  if (k < 0 || k > int64_t(g.kmax)) return E_ARG;
  if (k) std::memcpy(out, ares(b, g, int(gen & 1)), size_t(k) * 8);
  return 1;
}

// sleep (at most slice_ns) until agree generation `gen` completes. 1 complete, 0 not yet, E_ABORT
int64_t sr_agree_sleep(void* b, int64_t gen, int64_t slice_ns) {
  uint64_t* done = U64(b, O_DONE);
  auto ready = [&] { return ld(done) >= uint64_t(gen); };
  sleep_on(b, U32(b, O_AFUTEX), U32(b, O_AFUTEX + 4), slice_ns, ready);
  if (ready()) return 1;
  return aborted(b) ? E_ABORT : 0;
}

// abort the ring (the first abort's rank and code stay) and wake every sleeper
int64_t sr_abort(void* b, int64_t rank, int64_t code) {
  int32_t none = -1;
  int32_t* who = reinterpret_cast<int32_t*>(P(b, O_ABORT + 4));
  if (__atomic_compare_exchange_n(who, &none, int32_t(rank), false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST))
    __atomic_store_n(reinterpret_cast<int64_t*>(P(b, O_ABORT + 8)), code, __ATOMIC_SEQ_CST);
  st(U32(b, O_ABORT), 1u);
  const size_t words[] = {O_WFUTEX, O_SFUTEX, O_AFUTEX};
  for (size_t off : words) {
    __atomic_fetch_add(U32(b, off), 1, __ATOMIC_SEQ_CST);
    futex_wake(U32(b, off), INT_MAX);
  }
  return 0;
}

// out = {aborted, aborting rank, its code}
int64_t sr_abort_state(void* b, int64_t* out) {
  out[0] = ld(U32(b, O_ABORT));
  out[1] = __atomic_load_n(reinterpret_cast<int32_t*>(P(b, O_ABORT + 4)), __ATOMIC_SEQ_CST);
  out[2] = __atomic_load_n(reinterpret_cast<int64_t*>(P(b, O_ABORT + 8)), __ATOMIC_SEQ_CST);
  return out[0];
}

}  // extern "C"
