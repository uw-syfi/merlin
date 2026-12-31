"""Startup self-test of every new device path (rounds 3, 4, 8 and later), run by every engine rank after `Engine`
construction and before warm-up: standalone regions without collectives on the rank's own shard, using the rank's Engine
weights on device (no second Engine); the CPU fp32 references load the same shard from the checkpoint.

Tests (each once per rank; rel err vs the CPU fp32 torch reference <= TOL = 2e-2):
  moe_m32, moe_m64  the decode-MoE NKI kernel (round 4: `moe.routed_fp8_active` = `row_items` work items + the
                    routed-row kernel `moe_fp8_rows_tkg`) at M = 32 / 64 gathered rows on layer 3's local experts (this
                    rank's EP shard: round 13, its 9 experts of the placement table `moe_placement.experts(3, rank)`),
                    with (a) the layer's real router routing (fp32 router + bias, x2.5) of synthetic normed rows, (b)
                    every local expert active and (c) a hot expert routed from all M rows (several work items of one
                    expert). Round 13: case (a) runs the production slot mapping on device in the same region as the
                    kernel (`_moe_router_region`: `moe.local_affinities_dense(wts, ids, slot_ids)` + the kernel, from
                    the CPU router's (wts, ids)); the device's affinities must equal the independent plain-Python
                    mapping from the table (`moe_placement.python_affinities`) bit for bit, else the case scores inf;
                    (b) and (c) give the affinities directly (unchanged). Reference: exact FP8 x block-scale dequant in
                    fp32 of this rank's 9 table experts, fp32 matmuls, clamped SwiGLU x routing weight rounded once to
                    bf16 (the kernel's one rounding), fp32 down + sum. The reference shard is built in the engine's
                    expert encoding (`EngineConfig.expert_scales`): on a per-channel engine (C128) the reference is
                    the re-encoded bytes x channel scales (`moe_pc.emul_decode`); a reference shard whose encoding
                    differs from the device shard's (`moe.is_pc`) is a setup error (38).
                    i15 plan 21: moe_m64_router also runs the decode routing kernel (`moe.route_tables`, debug outputs)
                    on its rows with rows 14-15 of every 16 padded (`route_case_check`): the exact top-8 of its own fp32
                    choice values (lower id on ties), padded rows 0, the tables bit for bit `row_items` /
                    `first_item_expert` of its own aff, a set differing from the fp64 reference only at a near tie, and
                    its weights against the CPU torch router's (the case's score is the larger rel err; inf on a failed
                    exact check).
                    glm-8k1k-i15-gpu plan 4 (a shard with the decode copies, `moe.owner_on`): the route kernel's
                    owner-stage form over the 12 decode slots runs in moe_m32_router AND moe_m64_router: the checks
                    above on its 12 slots x its owner mask, its moved flags and owner mask bit for bit the plain-Python
                    rule (`moe.owner_audit`: `moe_placement.owner_reference` on the kernel's own marks, exact cover of
                    every selected (row, expert) over the 32 ranks), and the production routed path
                    (`moe.routed_fp8_active_fused`: the 13-row stack, item_e = weight rows) against the fp32 reference
                    of the kernel's owned affinities (rel err <= TOL; inf on a failed exact check).
                    glm-agentx-uc-c32 plan 34 (a profile whose verify gathers 64 < M < 128 rows: the decode-only
                    replica's M 96), under moe_m64's codes after the moe_m<M>_<routing> cases: moe_m<M>_native runs
                    the served routed path at M rows natively (the M <= 128 body's ceil PSUM splits) and on plan 11's
                    padded control (the same rows padded to 128 with validity 0); every row's partial must be bit
                    for bit the control's (else inf), and the native partial within TOL of the fp32 reference
                    (`moe_native_check`).
                    glm-agentx-uc-c32 plan 38 (a profile with an item-local decode MoE, Profile.moe_local: the decode
                    pool AGENTX_UC_C32_PD_D, form "a"), under moe_m64's codes after the native cases: moe_m<M>_local at
                    each such verify width and at M 128 runs the served routed path (the item-local kernel; the
                    served `moe.DECODE_LOCAL` must be the config's form, else inf) against the M <= 128 body on the
                    same rows and routing: form "a" every element bit for bit (else inf; form "b" the frozen lines
                    1e-6 and the fp32 reference x 1.01 + 1e-7), and within TOL of the fp32 reference
                    (`moe_local_check`). A group with these cases gets LOCAL_TIMEOUT_SCALE x its watchdog (their
                    cold regions).
  dsa_b8, dsa_b16   DSA decode with the pooled-key cache at B = 8 (7 rows + 1 padded row) / 16 rows (layer 3, this
                    rank's TP head shard) at C = cmax over contexts of 2100-9100 tokens (exact top-512 live), half the
                    rows at pool-completing positions (pos % 4 == 3) whose cached pool holds garbage before the step.
                    Round 8: the production decode path (`dsa.dsa_forward` default: the sparse NKI attention kernel over
                    each row's gathered selected pools + the open pool's tail, after the nkilib compaction) runs here;
                    each test adds a case `<test>_edge` at C = cmax with a fresh-slot row (pos 0-2: the tail only), a
                    first-pool row (pos 3), rows with < 512 visible pools (pos 1200, 2045), exactly 512 (pos 2047) and
                    513 (pos 2051), pool-completing rows at long contexts, the last position (pos cmax - 1) and a
                    padded row (`dsa_edge_inputs`).
                    Reference (fp32): the step's projections, pooled keys recomputed from the caches, scores; the
                    device's selection must equal the exact top-512 rule on the device's own scores; today's dense
                    attention (`dsa.mla_attention` over cache[:C], fp32) over the device's selection. rel err =
                    max(scores over visible pools, completed-pool scores, outputs); inf if any row's output (padded rows
                    included) is not finite.
  mhc_b8, mhc_b16   (round 4) the fused decode mHC kernels (`mhc.hc_pre` + `mhc.hc_post` for N <= 16 rows: `mhc_nki`)
                    at decode bucket 8 / 16: the served per-rank rows N = B / tp (1 / 2) and N = 8 / 16, each with
                    layer 3's attention and FFN mHC weights; round 13: hc_post takes the production fp32 block output y
                    (the engine's fp32 reduce-scatter sum). Reference: `glmflash.reference.ops` hc_weights /
                    hc_collapse / hc_expand in fp32. rel err = max(collapsed, post, comb, hc_post output).
  kda_prefill       (round 9, appended) the KDA prefill NKI kernel: the production `kda.kda_prefill` (default impl
                    "nki": torch in-projection / conv / one-hot conv state / o_proj around
                    `kda_prefill_nki.kda_prefill_tkg` on grid 2) at T = 2048 (round 9's served bucket; the KDA cases
                    keep it since the served chunk became 4096 in round 13: one token block at tp 8) on layer 4 (KDA +
                    MoE), this rank's TP head shard, with a non-zero incoming conv and ssm: case kda_prefill_t2048
                    (n_valid 2048) and kda_prefill_pad1500 (n_valid 1500: the padding starts inside a 64-token chunk).
                    Reference: today's torch prefill math (`kda.kda_prefill_reference`: impl "torch" with every weight,
                    input and state in fp32, CPU) on the same shard. rel err = max(partial over the valid rows, new ssm,
                    new conv); inf if any output (padded rows included) is not finite.
                    Plan 5: the default kernel is `kda_prefill_nki.kda_prefill_tkg2` (round 10's math, pipelined
                    across chunks); this test and kda_vs_torch are its startup self-test (T 2048 = its largest launch:
                    one token block at tp 8; the engine's T 4096 chunk is two launches).
  kda_vs_torch      (round 10, appended) the production NKI block against the compiled torch block ON DEVICE: the
                    kda_prefill region (default impl "nki") and a region of `kda.kda_prefill(..., impl="torch")` (the
                    engine's path before round 9; neuronx-cc keeps its gate products f_b(f_a) and g_b(g_a) fp32, which
                    makes it the kernel's numerical reference, Tick 10) on the same rank shard, layer 4, and the same
                    inputs: T 2048 with a non-zero incoming conv and ssm, the in-projection input rows x
                    KDA_VS_TORCH_SCALE (5: a kernel that rounds the gate products to bf16 then misses the state limit
                    by > 6x on every shard, glmflash/neuron/tests/test_kda_vs_torch.py), cases kda_vs_torch_t2048
                    (n_valid 2048) and kda_vs_torch_pad1500 (n_valid 1500). Limits (KDA_VS_TORCH_LIMITS): new ssm rel
                    <= 1e-4, partial rel over the valid rows <= 1.5e-3, new conv bitwise equal (both blocks share the
                    torch front). The case logs both rel errs and scores max(ssm rel / 1e-4, partial rel / 1.5e-3),
                    inf if the conv states differ or any output of either block (padded rows included) is not finite;
                    it passes iff the score <= 1 (`tol_of`: every other test passes iff its rel err <= TOL).
  kda_decode_vs_torch (round 11, appended) the KDA decode NKI kernel against the compiled torch decode block ON DEVICE:
                    a region of the production decode (`kda.kda_decode` default impl "nki": torch in-projection +
                    barrier, `kda_decode_nki.kda_decode_tkg` reading each row's conv / ssm slot from the pools by
                    scalar-offset DMAs, torch o_proj; then the engine's pool writes `pool[slots] = new`) and the same
                    region with impl "torch" (the round-10 decode block: gathers `pool[slots]`; compiled, it keeps the
                    gate products fp32), on this rank's layer-4 shard, FRESH test pools (not the engine's; every slot
                    non-zero conv and ssm) and distinct slots (a seeded permutation of 1..S-1), the in-projection input
                    rows x KDA_DEC_SCALE (10: a bf16-rounded gate product then misses the state limit by >= 5.3x on
                    every tp-8 shard at both B, glmflash/neuron/tests/test_kda_decode_vs_torch.py); cases
                    kda_decode_vs_torch_b8 (B 8) and kda_decode_vs_torch_b16 (B 16). Limits (KDA_DEC_LIMITS, = round
                    10's): new ssm rel <= 1e-4, partial rel <= 1.5e-3, new conv bitwise equal (both blocks share the
                    torch in-projection + barrier, so `yin` is identical); score max(ssm rel / 1e-4, partial rel /
                    1.5e-3), inf if the conv states differ or any output of either region is not finite; passes iff the
                    score <= 1.
  dsa_front_vs_torch (round 14, appended after kda_decode_vs_torch; DSA_FRONT_TESTS) the NKI DSA decode front against
                    the compiled torch DSA decode block ON DEVICE: the production region `_dsa_region` (dsa_forward
                    default: front "nki", one kernel reads pk[slots, :C/4], scores in fp32 (plan 6: from bf16
                    operands, the bf16 pk cache and the bf16-rounded q_idx, as the torch block), selects the exact
                    top 512 and builds round 8's gather list) and `_dsa_torch_region` (front "torch": torch scores,
                    select_pools, compact_pools, decode_kernel_args), both with round 8's attention kernel, on layer
                    3, this rank's shard and fresh device copies of the same host caches (seeds rank-independent;
                    `dsa_front_inputs`):
                    cases dsa_front_vs_torch_b8 / _b16 (long contexts at every pool phase, garbage in the open and
                    future pk pools, designed exact ties: DSA_FRONT_TIES copies of one pooled key straddling the
                    512-th score, a padded row), dsa_front_vs_torch_b8_edge / _b16_edge (pos 0-2, pos 3, the first
                    decode after a prefill chunk ending pool-aligned and mid-pool with pk as prefill leaves it, < 512 /
                    = 512 / 513 visible pools, the last position, a padded row) and dsa_front_vs_torch_c2048 (B 8, the
                    C 2048 bucket: the static visible-only path). Near-tie guard: a case re-seeds (at most
                    DSA_FRONT_RESEEDS times) while the torch block's device scores have min |s - kth| over s != kth
                    below DSA_FRONT_TIE_GAP (1e-5) x the row's max |score| (it never reads the NKI outputs; exact ties
                    stay in). Limits: selected pool sets equal on the valid rows, the caches (lat, ik, ig, pk)
                    bitwise equal after the step, every row of both outputs finite, the NKI selection the exact rule
                    (`select_pools`) on its own scores, layer output rel <= 1.5e-3 (DSA_FRONT_Y_LIMIT); score y rel /
                    1.5e-3 (inf on any exact check), passes iff <= 1. Probe diagnostics (logged, no verdict): max
                    |dscore|, the smallest boundary gap, and whether the torch block's scores are closer to CPU fp32
                    scores built with an fp32 or a bf16-rounded q_idx (`dsa_front_qidx_probe`).
                    Round 14 also moves dsa_b8 / dsa_b16 (+ _edge) onto the NKI front (their region is the production
                    path; codes unchanged).
  round 17 changes kda_decode_vs_torch (same cases, limits and codes) to the fused decode kernel: the production region
                    (`kda.kda_decode` default impl "nki": ONE kernel from the layer input rows x to the fp32 o_proj
                    partials, `kda_decode_fused_nki.kda_decode_fused_tkg`, + the engine's pool writes; it also returns
                    the kernel's own in-projection output yin) against the compiled torch decode block run FROM THE
                    KERNEL'S yin (`kda.kda_decode_from_yin`: gathers `pool[slots]`, the round-10 block after its
                    in-projection; compiled, it keeps the gate products fp32) on the same shard, fresh pools, slots
                    and x10 inputs, limits unchanged (new ssm rel <= 1e-4, partial rel <= 1.5e-3, conv bitwise: both
                    conv states derive from the kernel's yin). The partial is compared at the reference's own output
                    precision (if every value of the compiled block's partial is bf16, the kernel's fp32 partial is
                    rounded once to bf16 first; logged). Plus the in-projection check (inf on failure): the kernel's
                    yin against the compiled torch GEMM `F.linear(x, w_in)` (round 11's production form, in the
                    reference region): every element within 1 bf16 ulp of the larger magnitude, beyond it only by the
                    fp32 accumulation-order allowance 2^-16 sum_k |x_k w_k| (cancellations near zero), and rel <= 2e-3
                    (KDA_DEC_INPROJ).
  mhc_norm_vs_torch (round 17, appended after dsa_front_vs_torch; MHC_NORM_TESTS) the fused mHC block-boundary kernels
                    (`mhc.hc_pre_norm` = hc_pre + the block's RMS norm, `mhc.hc_post_pre_norm` = the attention
                    block's hc_post + the FFN block's hc_pre + norm; `mhc_nki.hc_pre_norm_tkg` /
                    `hc_post_pre_norm_tkg`) at N 1 / 2 / 8 / 16 rows, layer 3's weights (case _attn: the engine's
                    boundary, attention weights + input_layernorm then FFN weights + post_attention_layernorm; case
                    _ffn: the weight sets swapped), with the fp32 block output y, against the compiled torch
                    composition of the round-4 kernels and the torch norm (production before round 17: hc_pre ->
                    common.rms_norm, hc_post -> hc_pre -> common.rms_norm) and the fp32 reference (`reference.ops`
                    hc_weights / hc_collapse / hc_expand, rms_norm in fp32). Exact checks (inf on failure): every
                    coefficient (pre | post | comb of both blocks) and the new streams bitwise equal to the round-4
                    kernels' (the same math, shared helpers), the block inputs h within rel MHC_NORM_H_LIMIT (1e-2) of
                    the compiled torch norm (whose rsqrt precision is the compiler's; the max ulp difference is
                    logged); the case's value is the max rel err against the fp32 reference (h, post, comb, new
                    streams, h of the next block), which passes at <= TOL.
                    Round 19 (plan 1): the region runs the production `mhc.DECODE_IMPL` kernels (fused20:
                    `hc_pre_norm20_tkg`, `hc_post_pre_norm20_tkg`) and + block b's `mhc.hc_post_cf` (`hc_post20_tkg`)
                    with a second fp32 y3; their projection sums in another fp32 order, so the reference is the
                    round-4 kernels ON THE PRODUCTION REGION'S OWN INTERMEDIATE INPUTS (hc_pre on the streams and on
                    the new streams, hc_post on the production coefficients), and the exact checks are: coefficients
                    the same on every partition bit for bit, every new stream element (both hc_posts) bitwise the
                    round-4 hc_post kernel on the same coefficients, the coefficients within MHC_COEF_LIMIT (1e-5,
                    elementwise, floor 1e-2) of round 4's on the same streams, h within MHC_NORM_H_LIMIT; the value is
                    the max rel err against the fp32 reference chain (+ streams3), <= TOL.
  moe_prefill_m4096, moe_prefill_m16384 (round 15's moe_prefill case, round 16: at both shapes; round 18: appended
                    after mhc_norm_vs_torch; MOE_PREFILL_TESTS) the prefill FP8 MoE kernel
                    (`moe_fp8_prefill_nki.moe_fp8_prefill`: each active local expert's FP8 bytes streamed once,
                    on-chip block dequant into a sliced 32 KiB panel, grouped GEMM over 128-row tiles, h exchanged
                    through shared HBM) ON DEVICE at the self-test's M 4096 and the engine's M 16384 (MOE_PREFILL_M:
                    4 groups x the 4096-token chunk; each M compiles its own region, so a region that does not compile
                    at either shape fails here within minutes) on layer 3's local experts (this rank's 9 table
                    experts), as one region from a routing (wts, ids) through the production slot mapping
                    (`moe.local_affinities` on the rank's `slot_ids`) + `moe.routed_fp8_prefill` (the mapping kernels
                    + the kernel) onto a shared partial `sh` (random fp32): cases <test>_router (the layer's real
                    router routing, fp32, of synthetic normed rows) and <test>_hot (one local expert routed from every
                    row: M / 128 tiles of one expert, + random other experts; ids built as top-8 lists). The device's
                    affinities must equal the plain-Python table mapping (`moe_placement.python_affinities`) bit for
                    bit and every unrouted row must equal sh bit for bit, else the case scores inf. Reference (sparse,
                    fp32, few threads: 64 ranks share the host CPU): the compiled torch routed-expert math (weights
                    bf16(fp8 x s), fp32 GEMM outputs, clamped SwiGLU x routing weight rounded once to bf16, fp32 down +
                    sum onto sh) on a sample of routed rows that holds the first row of every 128-row tile of every
                    active expert (a dropped or misplaced tile is caught) and each expert's last row, + evenly spread
                    rows.
                    i15 plan 2: + case moe_prefill_m16384_pad (test moe_prefill_m16384, after its hot case): padded
                    rows leave the MoE. Four 4096-row groups with MOE_PREFILL_PAD_NS valid rows (a full chunk, two
                    tails, an idle group), the layer's real router routing, the weights masked ON DEVICE by the
                    production `moe.keep_routing` with the rows' validity, then the same mapping + kernel region. Exact
                    checks (inf on failure): the device mapping equals the plain-Python table mapping of the masked
                    routing bit for bit (every padded row's affinities 0), every padded row's output equals sh bit for
                    bit (no routed work), every valid row's output equals the unmasked call's (keep all ones) bit for
                    bit; the value is the routed rel err on sampled routed rows, <= TOL.
                    i15 plan 30: + case moe_prefill_m16384_bf16 (test moe_prefill_m16384, after the pad case): the
                    BF16-partial kernel (`moe.PREFILL_BF16`; i15 plan 35: `moe_fp8_prefill_iprbh`, bitwise plan 30's
                    `moe_fp8_prefill_iprb`) (the engine's bf16 prefill MoE partial: the routed sum added in
                    place onto a bf16 shared partial, one rounding per touch) on the layer's real router routing. Exact
                    checks (inf on failure): the output is bf16, the device mapping equals the table's, every unrouted
                    row equals bf16(sh) bit for bit, finite; the whole output's rel vs the fp32 kernel on the same
                    inputs (sh = bf16(sh) in fp32) <= MOE_PREFILL_BF16_LIMIT 1e-2; the value is the rel err against
                    the sparse fp32 reference on the sampled rows, <= TOL.
                    i15 plan 36: + case moe_prefill_m16384_map (test moe_prefill_m16384, after the bf16 case): the
                    prefill routing map kernel `moe.prefill_map` (one NKI launch: routing -> aff, tok, trips) ON DEVICE
                    at M 16384 on the layer's real router routing and the hot routing, against the torch mapping
                    (`moe.prefill_tiles(moe.prefill_affinities(...))`, its nkilib kernels) in the same region and the
                    plain-Python table mapping: aff, tok and trips bit for bit (value 0, inf on any difference; a shard
                    without the prefill copy slot or an M the kernel does not take: 0, logged as not applicable).
  dsa_prefill       (plan 6, appended after moe_prefill_m16384; DSA_PREFILL_TESTS) the production DSA prefill path ON
                    DEVICE: `dsa_forward` at the served chunk T (attn "auto": the NKI prefill attention
                    `dsa_prefill_nki.dsa_prefill_attn` over cache[slot, :C] with the exact selection as a bias, the
                    largest shapes the engine runs) on layer 3, this rank's shard, random host caches: cases
                    (`dsa_prefill_cases`) dsa_prefill_c8192 (the last full chunk: start 0 at T 8192, 4096 at T 4096;
                    C 8192 < cmax: the kernel's key-tile skipping) and dsa_prefill_c9216_pad (start 8192, C = cmax,
                    1000 valid rows + padded rows past C: no skipping).
                    The device's pool selection must be the exact top-512 rule on its own scores (inf otherwise), y
                    finite on every row; the value is the max rel err of the scores and y against the CPU fp32
                    reference (the retained dense masked attention, `dsa.mla_attention`, over the device's
                    selection) on DSA_PREFILL_ROWS sampled valid rows, which passes at <= TOL.
Every case logs `SELFTEST PASS|FAIL <name> <rel_err>` (kda_vs_torch, kda_decode_vs_torch, dsa_front_vs_torch: its
score).

Round 13, the determinism test (`run_determinism`, DET_TESTS: one case each), run by every rank of a replica AFTER
warm-up and before the cap probe, through the production `Engine.prefill_launch` / `decode_launch` only (no extra
region): the outputs of a step are this rank's final residual streams of its rows (`StepHandle.streams`, read back
as bits) plus the step's ids (`collect`).
  determinism_prefill     a fixed synthetic chunk of the served prefill bucket (8192 tokens since i15 plan 41, `det_chunk`) at start 0
                          into slots 1..16 of every DP group (16 prefill steps): every output equals the first, bitwise.
  determinism_decode_b16  B 16 (slots 1..16) at pos T (8192), distinct tokens (`det_token`), run twice from identical
                          non-zero states: the slots are restored by re-prefilling them (the DSA caches below pos T
                          and the KDA states equal the prefill's; position T is rewritten by the step itself); the
                          two outputs and every re-prefill's output (against the prefill reference) are bitwise equal.
  determinism_decode_b8   the same with B 8 (slots 1..8).
  Plan 7: with the decode block regions on (engine.DECODE_BLOCKS), each decode case also runs the step once more with
  the per-layer decode regions (DECODE_BLOCKS False, the parent revision's decode) from the same re-prefilled states;
  its outputs must equal the block regions' bitwise (one per-layer compile per B at the case's shape).
The local verdicts are summed over the replica's gloo world (`combine`): a case scores the number of ranks whose bits
differ and passes iff 0 (`tol_of`: 0), logged as `SELFTEST PASS|FAIL determinism_<case> <score>` on every rank; on a
failure every rank exits with the case's code. The prefill case also logs (no verdict) whether the DP groups' outputs
agree bit for bit (the same chunk in every group). About 48 prefill + 4 decode steps (~1.5 min on device); one progress
message per case keeps the warm-up stall watchdog fed; each case's watchdog is DET_TIMEOUT_S (300 s: warmed shapes
only, no compile). The CPU stub engine runs the same test (TEST-ONLY:
GLM_SELFTEST_INJECT=<case>:fail makes its last rank's outputs of that case differ on repeats; :error / :timeout raise /
hang inside the case).

Exit codes (the rank exits with the code; the frontend exits with the same one, so "service exited N" names the path):
  code = 20 + 3 * test_index + kind, tests (moe_m32, moe_m64, dsa_b8, dsa_b16, mhc_b8, mhc_b16), kinds (fail: rel err >
  TOL or not finite or a non-exact selection, error: an exception, including an NRT fault, timeout: the test's watchdog
  fired):
    moe_m32 20 / 21 / 22, moe_m64 23 / 24 / 25, dsa_b8 26 / 27 / 28, dsa_b16 29 / 30 / 31, mhc_b8 32 / 33 / 34,
    mhc_b16 35 / 36 / 37;
  38: the CPU-side setup (reference shard, inputs) failed before any device path ran;
  round 9 (KDA_TESTS, appended after the setup code: every earlier code unchanged): kda_prefill 39 / 40 / 41;
  round 10 (appended to KDA_TESTS: every earlier code unchanged): kda_vs_torch 42 / 43 / 44;
  round 11 (appended to KDA_TESTS: every earlier code unchanged): kda_decode_vs_torch 45 / 46 / 47;
  round 13 (DET_TESTS, appended after them: every earlier code unchanged): determinism_prefill 48 / 49 / 50,
    determinism_decode_b16 51 / 52 / 53, determinism_decode_b8 54 / 55 / 56;
  round 14 (DSA_FRONT_TESTS, appended after the determinism codes; the test runs before warm-up, after the KDA tests):
    dsa_front_vs_torch 57 / 58 / 59;
  round 17 (MHC_NORM_TESTS, appended after them; the test runs before warm-up, after dsa_front_vs_torch):
    mhc_norm_vs_torch 60 / 61 / 62;
  round 16 (MOE_PREFILL_TESTS; round 18 merges rounds 16 and 17: appended after round 17's codes, every earlier
  code unchanged; the tests run before warm-up, after mhc_norm_vs_torch):
    moe_prefill_m4096 63 / 64 / 65, moe_prefill_m16384 66 / 67 / 68;
  plan 6 (DSA_PREFILL_TESTS, appended after them, every earlier code unchanged; the test runs last before warm-up):
    dsa_prefill 69 / 70 / 71;
  plan 4 of i15 (PIPE_DET_TESTS, appended after them; the case runs after the round-13 determinism cases, only with the
  worker's pipelined decode loop): determinism_pipeline 72 / 73 / 74.
  Later tests (device only) take the codes their constants name: kda_pair 75-77, determinism_spec 78-80, dsa_arena
  81-83, determinism_reuse 84-86, dsa_t512_union 87-89 (glm-agentx-uc-c32 plan 1), mhc_prefill_vs_torch 90-92,
  the latency layout's l64_moe, l64_kda, l64_rows, l64_ar, l64_mhc 93-107 (`L64_TESTS`), dsa_union_t 108-110
  (glm-agentx-uc-c32 integration plan 7: the TP-split row-packed union route of the served T >= 1024 chunks,
  `UNION_T_TESTS`), the latency layout's l64_dsa 111-113 (`L64_DSA_TESTS`, glm-8k1k-c1 j5), the latency layout's
  MTP verify KDA chain mtp_kda 114-116 (`MTP_KDA_TESTS`), the latency layout's cross-half wavefront prefill
  xhalf_prefill 117-119 (`XHALF_TESTS`, a determinism-stage case), dsa_union_seg 120-122 (glm-agentx-uc-c32 plan 10:
  dsa_union_t's route on the segmented path, fused and torch fronts, `UNION_SEG_TESTS`).
The watchdog (TIMEOUT_S per test, sized for a cold compile of the test's region with every rank waiting on the shared
compile cache; kda_vs_torch compiles one new region, the torch block, and reuses kda_prefill's; kda_decode_vs_torch
compiles four small decode regions (NKI and torch at B 8 and 16), well inside 900 s: round 10's cold T 2048 torch
region compiled and ran in 26 s; dsa_front_vs_torch compiles the torch block at B 8 / 16 (C = cmax) and both blocks at
B 8, C 2048, and reuses dsa_b8 / dsa_b16's NKI regions; round 17: kda_decode_vs_torch compiles the fused region and
the torch-from-yin region at B 8 and 16, mhc_norm_vs_torch two small mHC regions per N; round 16: moe_prefill_m4096 /
_m16384 each compile one region, the mapping kernels and the prefill kernel at their M: the device-free
region-compile gate (scripts/region_compile_gate.py) compiles each in ~1 min on a 4-vCPU host, and the cases run in
seconds, well inside TIMEOUT_S) runs in a thread: device waits release the GIL. A test whose cold compiles need more
takes a multiple of TIMEOUT_S (`TEST_TIMEOUT_SCALE`, at least twice its expected cold time): integration plan 7's
dsa_t512_union (two debug regions per bucket, j12: ~130 s at 262,144 and ~350 s at 1,048,576 cold) 2 x; dsa_union_t
(a debug and a served region per case, ~190-300 s cold for both cases) keeps TIMEOUT_S; dsa_union_seg (three regions
at 2048 x 1M: the fused front's debug and served, the torch front's debug) 3 x. Plan 30 (every profile: the served
region and the front-only selection region per case, `UNION_STRICT_TESTS`): within both.
"""

from __future__ import annotations

import functools
import math
import os
import threading
import time
from typing import Callable, NamedTuple

TOL = 2e-2
TESTS = ("moe_m32", "moe_m64", "dsa_b8", "dsa_b16", "mhc_b8", "mhc_b16")
KINDS = ("fail", "error", "timeout")
CODE_BASE = 20
SETUP_CODE = CODE_BASE + len(TESTS) * len(KINDS)  # 38
KDA_TESTS = ("kda_prefill", "kda_vs_torch", "kda_decode_vs_torch")  # codes from KDA_CODE_BASE, after the setup code
#   (round 9: kda_prefill; round 10: kda_vs_torch appended; round 11: kda_decode_vs_torch appended; earlier codes
#   unchanged)
KDA_CODE_BASE = SETUP_CODE + 1  # 39
# round 13: the determinism test after warm-up (`run_determinism`), codes appended after the KDA tests (48-56)
DET_TESTS = ("determinism_prefill", "determinism_decode_b16", "determinism_decode_b8")
DET_CODE_BASE = KDA_CODE_BASE + len(KDA_TESTS) * len(KINDS)  # 48
DET_DECODE_ROWS = {"determinism_decode_b16": 16, "determinism_decode_b8": 8}  # case -> decode rows B (slots 1..B)
DET_SLOTS = 16  # the prefill case fills slots 1..16 of every DP group
DET_TIMEOUT_S = min(float(os.environ.get("GLM_SELFTEST_TIMEOUT_S", "900")), 300.0)  # per determinism case: warmed
#   shapes only (no compile), ~30 s per case on device, so a hang exits within 5 minutes
TIMEOUT_S = float(os.environ.get("GLM_SELFTEST_TIMEOUT_S", "900"))
LAYER = 3  # first MoE layer; also a DSA layer (and its mHC weights)
MOE_ROUTINGS = ("router", "all9", "hot")
MHC_ROWS = {"mhc_b8": (1, 8), "mhc_b16": (2, 16)}  # per-rank rows: the served B / tp and B itself
KDA_LAYER = 4  # round 9: a KDA (+ MoE) layer
KDA_T = 2048  # the KDA cases' calibrated T (rounds 9-11; the served prefill chunk is 4096 since round 13)
KDA_CASES = {"kda_prefill_t2048": 2048, "kda_prefill_pad1500": 1500}  # case -> n_valid (1500: inside a 64-token chunk)
KDA_VS_TORCH_CASES = {"kda_vs_torch_t2048": 2048, "kda_vs_torch_pad1500": 1500}  # round 10: case -> n_valid
KDA_VS_TORCH_SCALE = 5.0  # round 10: in-projection input rows x5 (the weakest integer scale with >= 5x separation)
KDA_VS_TORCH_LIMITS = {"ssm": 1e-4, "out": 1.5e-3}  # round 10: NKI vs compiled torch block (conv: bitwise equal)
KDA_DEC_CASES = {"kda_decode_vs_torch_b8": 8, "kda_decode_vs_torch_b16": 16}  # round 11: case -> decode rows B
KDA_DEC_SCALE = 10.0  # round 11: in-projection input rows x10 (the weakest integer scale with >= 5x state separation)
KDA_DEC_LIMITS = {"ssm": 1e-4, "out": 1.5e-3}  # round 11: NKI vs compiled torch decode block (conv: bitwise equal)
# round 17: the fused kernel's yin vs the compiled torch in-projection GEMM: <= 1 bf16 ulp per element (of the larger
# magnitude) + the fp32 accumulation-order allowance at cancellations (x sum_k |x_k w_k|), rel <= 2e-3
KDA_DEC_INPROJ = {"ulps": 1, "cancel": 2.0 ** -16, "rel": 2e-3}
# round 14: the NKI DSA decode front against the compiled torch DSA decode block, codes appended after the determinism
# tests (57-59); it runs before warm-up, after the KDA tests
DSA_FRONT_TESTS = ("dsa_front_vs_torch",)
DSA_FRONT_CODE_BASE = DET_CODE_BASE + len(DET_TESTS) * len(KINDS)  # 57
# round 17: the fused mHC block-boundary kernels against the compiled torch composition, codes appended after the DSA
# front test (60-62); it runs before warm-up, after dsa_front_vs_torch
MHC_NORM_TESTS = ("mhc_norm_vs_torch",)
MHC_NORM_CODE_BASE = DSA_FRONT_CODE_BASE + len(DSA_FRONT_TESTS) * len(KINDS)  # 60
MHC_NORM_ROWS = (1, 2, 8, 16)  # per-rank rows: the served B / tp (1, 2) and B 8 / 16
MHC_NORM_EPS = 1e-5  # cfg.rms_norm_eps: the block norms (the fused kernels are built for it)
MHC_NORM_H_LIMIT = 1e-2  # block input h vs the compiled torch norm (its rsqrt may be the ScalarE table, ~5e-3)
# round 19: the short-chain kernels (fused20) sum the mix projection in another fp32 order than round 4's kernel: their
# coefficients are checked against round 4's on the same streams elementwise, |d| <= MHC_COEF_LIMIT x max(|c|, 1e-2)
# (CPU simulator: <= 1.4e-6 on layers 3 / 10 / 44, N 1-16), instead of bit for bit
MHC_COEF_LIMIT = 1e-5
# the latency layout's boundary kernel (`mhc_l64_nki`, l64_mhc) projects the unrounded normed streams: its coefficients
# are ~1e-3 from round 4's by design and closer to the fp32 ones; they are checked against the fp32 coefficients of the
# same streams instead (`mhc_norm_check(coef2_fp32=True)`), within this and no farther than round 4's
MHC_COEF_FP32_LIMIT = 1e-4
# round 16: the prefill FP8 MoE kernel on device at the self-test's M 4096 and the engine's M 16384 (round 15's case at
# both shapes); round 18 (rounds 16 + 17 merged): codes appended after mhc_norm_vs_torch (63-65, 66-68), run last
MOE_PREFILL_TESTS = ("moe_prefill_m4096", "moe_prefill_m16384")
MOE_PREFILL_CODE_BASE = MHC_NORM_CODE_BASE + len(MHC_NORM_TESTS) * len(KINDS)  # 63
# plan 6: the NKI DSA prefill attention on device at the served chunk, codes appended after the MoE prefill tests (69-71)
DSA_PREFILL_TESTS = ("dsa_prefill",)
DSA_PREFILL_CODE_BASE = MOE_PREFILL_CODE_BASE + len(MOE_PREFILL_TESTS) * len(KINDS)  # 69
# plan 4 (i15): pipelined decode vs synchronous decode, a determinism case after the three round-13 cases when the worker
# runs the pipelined loop (settings.DECODE_PIPELINE), codes appended after the DSA prefill test (72-74)
PIPE_DET_TESTS = ("determinism_pipeline",)
PIPE_DET_CODE_BASE = DSA_PREFILL_CODE_BASE + len(DSA_PREFILL_TESTS) * len(KINDS)  # 72
PIPE_DET_ROWS = 8  # decode rows (slots 1..8 of every group) of its first two steps; the last row ends after step 2
PIPE_DET_STEPS = 4
# The DSA prefill cases run the served chunk T (the profile's largest prefill bucket, `dsa_prefill_cases`): its last
# full chunk at that chunk's context bucket and, when cmax is not a multiple of T, the tail chunk at C = cmax with
# DSA_PREFILL_PAD_ROWS valid rows. T 8192 (settings.CHUNK, i15 plan 41): c8192 at start 0 and c9216_pad at start 8192
# (DSA_PREFILL_CASES, also the CPU stub's names); T 4096 (the latency layout): c8192 at start 4096, c9216_pad at 8192
DSA_PREFILL_PAD_ROWS = 1000
DSA_PREFILL_CASES = {"dsa_prefill_c8192": (8192, 0, 8192), "dsa_prefill_c9216_pad": (9216, 8192, 1000)}  # case ->
#   (C, start, n_valid) at T 8192, cmax 9216
DSA_PREFILL_ROWS = 48  # sampled valid rows of the fp32 reference (+ the first and the last valid row)
# gpu-mtp plan 4 stage 3: the KDA pair kernel of the MTP k = 1 verify (`kda.kda_decode_in_place_pair`) on device
# against two sequential served in-place steps on copies of the same pools (layer 4, this rank's shard, B 16 / 32):
# partials and post-row states (snapshot of row 2 i, state after row 2 i + 1) within PAIR_LIMIT rel, conv snapshots
# bitwise, the input slots and every slot outside the outputs unchanged (exit codes 75-77); and (after warm-up, the
# determinism cases) the spec iteration from identical prefilled states twice: info and every rank's verify streams
# bitwise, the real acceptance consistent with the verify's greedy ids (exit codes 78-80)
PAIR_TESTS = ("kda_pair",)
PAIR_CODE_BASE = PIPE_DET_CODE_BASE + len(PIPE_DET_TESTS) * len(KINDS)  # 75
PAIR_CASES = {"kda_pair_b16": 16, "kda_pair_b32": 32, "kda_pair_b8": 8}  # c32-mtp plan 1: + B 8 (C32)
PAIR_LIMIT = 1e-4
SPEC_DET_TESTS = ("determinism_spec",)
SPEC_DET_ITERS = 3
SPEC_DET_CODE_BASE = PAIR_CODE_BASE + len(PAIR_TESTS) * len(KINDS)  # 78
# AgentX stage 0 (EngineConfig.arena_tokens): the DSA token arena path (`dsa.arena_forward`) on device against the CPU
# fp32 reference: a prefill chunk deep in a 32k context (the loop-form prefill kernel over 16 superblocks, the torch
# front over 8192 pools, padded rows) and a 16-row verify-shaped decode step at the 64k bucket (two live requests of 4
# rows + two dead blocks, 4 compaction chunks), each: the selection exact on the device's own scores, those scores and
# the output against the CPU (with the device's selection), the cache writes. Device only (after kda_pair); with an
# arena the retained per-slot DSA cases (dsa_b8 / dsa_b16, dsa_front_vs_torch, dsa_prefill) and the M 32768 prefill MoE
# cases (an 8192-row chunk, not served) are skipped.
ARENA_TESTS = ("dsa_arena",)
ARENA_CODE_BASE = SPEC_DET_CODE_BASE + len(SPEC_DET_TESTS) * len(KINDS)  # 81
ARENA_CASES = {"dsa_arena_prefill_c32768": ("prefill", 32768), "dsa_arena_verify_c65536": ("decode", 65536)}
ARENA_ROWS = 24  # sampled reference rows of a case (+ the first and last valid row)
# AgentX stage 1 (prefix reuse, engines with kda_snaps): determinism_reuse runs a two-chunk prompt into one request slot,
# then its first chunk into a second slot, the snapshot / page-copy / restore ops into a third slot and the second chunk
# there: the second chunk's streams and ids must equal the one-slot run bit for bit (same chunk boundaries).
REUSE_TESTS = ("determinism_reuse",)
HOST_RT_CHUNKS = 8  # plan 2: chunks of the host-tier round trip in determinism_reuse (16 pages per rank at HOST_PAGES 2)
REUSE_CODE_BASE = ARENA_CODE_BASE + len(ARENA_TESTS) * len(KINDS)  # 84
# glm-agentx-uc-c32 plan 1 (device only, on a CP-striped arena at TP = CP, with the row-packed union form: the served
# path since plan 7, `dsa.union_t_on`): dsa_t512_union runs a 512-row prefill chunk in the whole-block layout
# (`dsa.block_dup_rows`: the fused rows_t front on one 128-row block per rank, the row-packed union attention at T 512)
# and in the strided row split it replaces (PR #67's union form), on every rank of the TP group with the real
# collectives, at the deepest chunk of the flat path's largest bucket (262,144) and of the largest (1,048,576,
# segmented). Each layout is checked as `dsa_arena`'s prefill case is (`arena_case_run`): its selection the exact
# top-512 of its own scores (two own rows per rank), y (this rank's o_proj partial) on T512_UNION_ROWS, those rows'
# scores and latent writes against the CPU fp32 reference over the device's selection and the post-write context of
# every rank (the TP group's gloo collectives); value max(y rel, 2 x scores rel, latent rel), inf on a non-exact
# selection or a non-finite row, <= TOL. The two layouts are not bitwise on device (j12: other kernels and front row
# layouts, equally accurate): new vs old is reported only (exit codes 87-89; its own watchdog, 2 x TIMEOUT_S
# (TEST_TIMEOUT_SCALE): four single-layer NEFFs per bucket)
T512_TESTS = ("dsa_t512_union",)
T512_CODE_BASE = REUSE_CODE_BASE + len(REUSE_TESTS) * len(KINDS)  # 87
T512_UNION_CASES = (262144, 1048576)
T512_UNION_NV = 498  # valid rows of the chunk: 14 padding rows, the last valid row's pool open (2 keys)
T512_UNION_ROWS = (0, 127, 128, 255, 256, 383, 384, 497)  # y reference rows: the first / last valid row of each block
T512_UNION_OWN_IDX = {"blocks": (0, 113), "rowsplit": (0, 61)}  # own-row indices of the exact-selection / scores check:
#   the rank's first own row and its last valid one at n_valid 498 (block b: rows 128 b, 128 b + 113; strided: r, r + 488)
# glm-agentx-uc-c32 integration plan 7 (device only, on a CP-striped arena at TP = CP): dsa_union_t runs the served
# TP-split route of the row-packed union form, issue #117's: a chunk of T >= 1024 rows the row split takes (`split_ok`)
# with the engine's own rows (`Engine._own_rows(T, C)`: nr = T / tp, whole blocks), the fused front with rows_t, the
# TP all-gather of the row-packed mask, `arena_union_prep_t` and the row-packed union attention at row_tp = tp, on every
# rank of the TP group with the real collectives, at the deepest chunk (UNION_T_PAD padding rows, the last valid row's
# pool open) of the largest flat bucket each such T is warmed at (`union_t_cases`; the AgentX profiles: 2048 x 196,608,
# nr 256, one block per LNC2 program, and 1024 x 262,144, nr 128, a block shared by the two programs). The region is
# `_t512_union_region` (the engine's prefill DSA call, `dsa.arena_forward` with own_rows and the TP gather), twice: with
# debug outputs (the front's debug instantiation also writes its scores), checked as `dsa_arena`'s prefill case is
# (`t512_union_check`: the exact top-512 of its own scores on the rank's first and last valid own rows, their scores, y
# on the first and last valid row of every block and the latent writes against the CPU fp32 reference over the
# device's selection; max(y rel, 2 x scores rel, latent rel), inf on a non-exact selection or a non-finite row), and in
# the served instantiation (no debug outputs: the NKI kernels the warm-up's steps run), whose y on the same rows meets
# the same bound against that reference (bitwise vs the debug run reported). Value: the worse of the two, <= TOL.
# Exit codes 108-110 (93-107 are the latency layout's); its own watchdog (TIMEOUT_S): two single-layer NEFFs
# per case (not the warm-up's: its regions are `_t512_union_region` on a one-stripe + C arena, warm-up's
# `dsa_attn_mhc2` on the engine's).
UNION_T_TESTS = ("dsa_union_t",)
UNION_T_CODE_BASE = 108  # 108-110
UNION_T_PAD = 14  # padding rows of the case's chunk (n_valid = T - 14: the last valid row's pool open, 2 keys)
# glm-agentx-uc-c32 plan 10 (device only, on a CP-striped arena at TP = CP): dsa_union_seg is dsa_union_t on the
# SEGMENTED path (`dsa._cp_prefill_segmented`: contexts past CP_SEG_FROM_TOKENS), for every chunk T >= 1024 the row
# split takes that the engine warms past 262,144 (the prefill-only layout's 2048-row chunks to 1M; no other profile
# warms one), at the deepest chunk (UNION_T_PAD padding rows) of the largest such bucket (`union_seg_cases`). With the
# engine's own rows (nr = T / tp) `_t512_union_region` runs three times: with debug outputs (the fused rows_t front on
# the gathered pooled keys, the TP all-gather of the row-packed mask, `arena_union_prep_t_seg` and the union LSE kernel
# per context segment, their log-sum-exp combine), in the served instantiation (no debug outputs: the NKI kernels the
# warm-up runs) and with the torch front (dsa.PREFILL_FRONT_LONG False: `arena_scores` + `select_pools(tie="lift")` +
# `pack_rows_t`, the reference front; the same segmented attention). Each run is checked against the CPU fp32
# reference as dsa_union_t's (`t512_union_check`: the exact top-512 of its own scores on UNION_SEG_OWN_FRAC own rows per
# rank, their scores, y on the first and last valid row of every 128-row block, the latent writes; max(y rel, 2 x scores
# rel, latent rel), inf on a non-exact selection or a non-finite row), and the fused front against the torch front on
# those own rows: equal selections, or pools that differ only at a near tie of the torch front's scores (|s - kth| <=
# UNION_SEG_TIE x the row's max |s|: the two fronts' fp32 score sums round differently); y fused vs torch and served
# vs debug (bitwise) reported. Value: the worst run's, inf on a front mismatch; <= TOL. Exit codes 120-122; its own
# watchdog, 3 x TIMEOUT_S (TEST_TIMEOUT_SCALE: three cold single-layer NEFFs at 2048 x 1M).
UNION_SEG_TESTS = ("dsa_union_seg",)
UNION_SEG_CODE_BASE = 120  # 120-122
UNION_SEG_TIE = 1e-5
UNION_SEG_OWN_FRAC = (0.0, 0.25, 0.5, 0.75)  # own-row indices (x nr) of the selection / scores checks, + the last valid
# glm-agentx-uc-c32 plan 30 (every profile: Profile.union_debug off), `UNION_STRICT_TESTS`: dsa_union_t and dsa_union_seg
# run the SERVED region (`_t512_union_region`, the NKI kernels the warm-up runs) and, on fresh copies of the same inputs,
# the FRONT-ONLY selection region (`_union_front_region`: `dsa.arena_forward(front_only=True)`, the served step's ops up
# to the TP all-gather of the row-packed pool mask, with the fused front's debug scores; no union prep, no union
# attention, no o_proj: none of the debug graphs' faulting gathers, j47 / j57), and main's strict check
# (`t512_union_check`, `union_strict_check`) on the served y with the device's own selection: the own rows' masks the
# exact top-512 of the device's own scores, those scores and the latent writes against the CPU fp32 reference, y on the
# first and last valid row of every block against the fp32 reference over the device's selection (the masks unpacked on
# the host, `union_seg_rows`); max(y rel, 2 x scores rel, latent rel) <= TOL, inf on a non-exact selection or a
# non-finite row. Also inf: the served y and the gathered mask not bitwise equal across the DP groups at a TP position
# (`cross_group_agree`, plan 15's digest). The two runs' post-write caches are compared bitwise as INFORMATION only (the
# lead's ruling after j81, every profile): separately compiled graphs may round the chunk's writes differently (j81:
# 1024 x 262,144 on every rank, with the check itself passing: exact selection, y rel <= 4.45e-3), and the front-only
# run writes only fresh copies, so the served state is untouched; which cache and how many elements differ is logged and
# recorded. A front-only selection that is not the served one still fails loudly: its rows' y misses TOL. j40 (strict
# debug route, these inputs): y rel 3.7e-3 .. 6.1e-3, values <= 1.03e-2 against TOL 2e-2; over the REFERENCE's own
# selection the same rows sit at 0.03 .. 0.095 (j75), which is why plan 15's gate below could not bound them.
# Profile.union_debug True: the debug sub-runs, unchanged (diagnostics).
UNION_STRICT_TESTS = ("dsa_union_t", "dsa_union_seg")
UNION_STRICT_LOG: list = []  # plan 30: one record per strict union case run in this process (the device probe reads it)
# glm-agentx-uc-c32 plan 15 (plan 19's j57), RETIRED as the gate by plan 30 and no longer run at startup (the function
# stays: B's served-only check, the plan-30 probe's control and its tests): with Profile.union_debug off dsa_union_t and
# dsa_union_seg ran the SERVED region only (no debug-output or torch-front instantiation), checked by
# `union_served_check`. The failure class the gate is for (j46, j57's G4) is a chip-local whole-chunk y error (j46: y
# rel 0.25-0.43 on every row of ranks 28-31; G4: groups 2 and 3 wrong alike). PRIMARY: cross-group bitwise equality:
# the case's inputs are a function of the TP position (t512_union_case_inputs takes the TP rank), so every DP group's
# rank at position t computes the same y; each rank's y digest is exchanged over the replica's gloo world and all the
# groups must agree at every position (`cross_group_agree`: j57 found the served outputs bitwise equal across groups),
# whatever the error's size and immune to near-tie noise. BACKSTOP: against the CPU fp32 reference over the
# REFERENCE's own selection (the served region exposes none), at most UNION_SERVED_ROW_FRAC of the checked valid rows
# may be off by more than UNION_SERVED_ROW_GROSS; and finite y and the latent writes (<= TOL) as before. The device's
# index scores sit 3.4e-3 .. 5.0e-3 (rel) off the fp32 reference (j55's debug runs, every rank), so its top-512
# differs from the reference's on most rows at these depths: bench/union_select_emulation.py (the self-test's inputs,
# rows and buckets, layer 3's checkpoint shard; the device's bf16-input scores as a +-eps relative noise on q_idx and
# the head weights, eps 0.004 matching that error; union_emul2.json sha256 88bd2e24...) flips the selection on 109 of
# 112 rows (97.3%; 80 of 112 at eps 0.002, all 112 at 0.008) and moves such a row's y by up to 0.102 (0.134 at eps
# 0.008), past TOL but never past 0.2. So a row is "off" only past 0.2 (above every emulated swap, below j46's
# failure), and F = max(5%, 3 x the emulated mismatch fraction) capped at 20% (the lead's rule): 20%.
UNION_SERVED_EMULATED_FRAC = 109 / 112  # rows whose emulated device selection differs from the reference's (eps 0.004)
UNION_SERVED_SWAP_Y_MAX = (0.1023, 0.1339)  # the emulated swaps' largest y rel at eps 0.004 / 0.008
UNION_SERVED_ROW_GROSS = 0.2
UNION_SERVED_ROW_FRAC = min(0.20, max(0.05, 3.0 * (UNION_SERVED_EMULATED_FRAC or 0.0)))  # (= union_row_frac())
# The latency decode layout (decode_layout "l64": C1; glm5-trn2 47f5cc73 / 4940ef4c / 791dd779, codes 75-89
# there): codes from 93, after selftest_mhc_prefill's 90-92. Every rank of the launch runs them in the same order.
#   l64_moe, l64_kda, l64_mhc  device cases after `device_cases` (`l64_cases`): the latency layout's MoE, KDA and (1 row:
#                              the in-kernel-sum mHC kernels, a 64-rank collective) kernels on the rank's latency shard
#   l64_ar, l64_rows           determinism stage (`determinism_cases_l64`, R > 1 rows): the all_reduce cross-rank sum and
#                              the multi-row decode's row isolation
L64_TESTS = ("l64_moe", "l64_kda", "l64_rows", "l64_ar", "l64_mhc")
L64_CODE_BASE = 93  # 93-107
#   l64_dsa                    device case after l64_kda (glm-8k1k-c1 j5): the latency DSA decode (1, 2 and 4 rows) on
#                              the rank's TP32 shard (Hl 2), which the engine's dsa_b8 / dsa_b16 (TP8, Hl 8) do not run;
#                              codes 111-113, after dsa_union_t's 108-110
L64_DSA_TESTS = ("l64_dsa",)
L64_DSA_CODE_BASE = 111  # 111-113
#   mtp_kda                    device case after l64_dsa, with the latency layout's MTP (`mtp_k`): the verify's KDA
#                              chain kernel (`kda_hl2.chain_kernel`, k + 1 rows of one request) bitwise k + 1
#                              sequential one-row in-place calls (partials and every row's state snapshot); codes
#                              114-116 (glm5-trn2 00974375: 93-95 there)
MTP_KDA_TESTS = ("mtp_kda",)
MTP_KDA_CODE_BASE = 114  # 114-116
#   xhalf_prefill              determinism-stage case with the cross-half wavefront prefill (`EngineConfig.prefill_xhalf`,
#                              C1): the wavefront step equals the sequential two-step prefill bitwise (`xhalf_check`);
#                              codes 117-119 (glm5-trn2 00974375: 96-98 there)
XHALF_TESTS = ("xhalf_prefill",)
XHALF_CODE_BASE = 117  # 117-119
ALL_TESTS = TESTS + KDA_TESTS + DSA_FRONT_TESTS + MHC_NORM_TESTS + MOE_PREFILL_TESTS + DSA_PREFILL_TESTS  # every
#   device test before warm-up, in run order, but PAIR_TESTS (device only: `device_cases` appends them last)
DSA_FRONT_CASES = {  # case -> (rows B, kind): see `dsa_front_inputs`
    "dsa_front_vs_torch_b8": (8, "long"), "dsa_front_vs_torch_b16": (16, "long"),
    "dsa_front_vs_torch_b8_edge": (8, "edge"), "dsa_front_vs_torch_b16_edge": (16, "edge"),
    "dsa_front_vs_torch_c2048": (8, "c2048"),
}
DSA_FRONT_Y_LIMIT = 1.5e-3  # layer output rel (NKI vs torch); selected sets equal, caches bitwise equal
DSA_FRONT_TIE_GAP = 1e-5  # near-tie guard: min |s - kth| over s != kth below this x the row's max |score| -> re-seed
DSA_FRONT_RESEEDS = 10  # re-seeds per case at most (the guard reads only the torch block's device scores)
DSA_FRONT_TIES = 9  # designed exact ties: copies of one pooled key around the 512-th score (ranks ~508-516)
MOE_PREFILL_M = {"moe_prefill_m4096": 4096, "moe_prefill_m16384": 16384}  # test -> gathered rows M (the engine
#   routes 1024 < M <= 16384 to the kernel; its prefill step is 4 groups x 4096 = 16384)
MOE_PREFILL_ROUTINGS = ("router", "hot")  # case <test>_<routing>
MOE_PREFILL_SAMPLE = 64  # + evenly spread reference rows (besides every tile's first row and each expert's last)
MOE_PREFILL_THREADS = 2  # torch threads for the prefill references (64 ranks share the host CPU)
MOE_PREFILL_PAD_CASE = "moe_prefill_m16384_pad"  # i15 plan 2: padded rows leave the MoE (case of moe_prefill_m16384)
MOE_PREFILL_PAD_NS = (4096, 2500, 3900, 0)  # valid rows of the case's four 4096-row groups (full, tails, idle)
# i15 plan 30: the BF16-partial prefill kernel (`moe.PREFILL_BF16`, the engine's bf16 MoE partial; i15 plan 35:
# `moe_fp8_prefill_iprbh`, bitwise plan 30's `moe_fp8_prefill_iprb`) at the engine's
# M 16384, a case of moe_prefill_m16384 (its codes), after its pad case
MOE_PREFILL_BF16_CASE = "moe_prefill_m16384_bf16"
MOE_PREFILL_BF16_LIMIT = 1e-2  # whole-output rel of the bf16 kernel vs the fp32 kernel on the same inputs
# i15 plan 36: the prefill routing map kernel vs the torch mapping, bitwise, at the engine's M 16384 (a case of
# moe_prefill_m16384, its codes), after its bf16 case
MOE_PREFILL_MAP_CASE = "moe_prefill_m16384_map"
# i15 plan 41: the served prefill chunk is 8192 rows per DP group, so the prefill FFN gathers M 32768 rows: the map
# kernel in two pieces and ONE routed kernel call (`moe.PREFILL_LARGE_M` "native"). Cases of moe_prefill_m16384 (its
# codes), after its map case: _router / _hot run the native path on device against the split path (two M 16384 map +
# kernel calls, bitwise per row), the plain-Python table mapping (bitwise) and the sparse fp32 reference (rel err);
# _map the map kernel against the torch mapping per piece merged (`moe.merge_piece_tiles`), bit for bit.
MOE_PREFILL_SERVED_M = 32768
MOE_PREFILL_M32_CASES = ("moe_prefill_m32768_router", "moe_prefill_m32768_hot", "moe_prefill_m32768_map")
TEST_TOL = {"kda_vs_torch": 1.0, "kda_decode_vs_torch": 1.0}  # a test's pass bound when it is not TOL (their scores)
TEST_TOL.update({t: 0.0 for t in DET_TESTS + PIPE_DET_TESTS + SPEC_DET_TESTS + REUSE_TESTS})  # round 13: the number of ranks whose bits differ must
#   be 0
TEST_TOL.update({"l64_rows": 0.0, "l64_ar": 0.0, "l64_kda": 1.0})  # ranks that differ / kda_decode_vs_torch's score
TEST_TOL["mtp_kda"] = 0.0  # rows whose partial or snapshot differs bitwise (+ 1 if the input slot changed)
TEST_TOL["xhalf_prefill"] = 0.0  # the number of ranks whose state / ids differ
TEST_TOL.update({t: 1.0 for t in DSA_FRONT_TESTS + PAIR_TESTS})  # round 14: score max(y rel / 1.5e-3), inf on any exact check
#   (round 17's mhc_norm_vs_torch passes at rel err <= TOL against the fp32 reference, inf on any exact check)
TEST_TIMEOUT_SCALE = {"dsa_t512_union": 2.0}  # integration plan 7: a test's watchdog in TIMEOUT_S when not 1 (see the
#   module docstring: >= 2 x its cold compile time)
TEST_TIMEOUT_SCALE["dsa_union_seg"] = 3.0  # plan 10: three cold single-layer NEFFs at 2048 x 1M (UNION_SEG_TESTS)
# glm-agentx-uc-c32 plan 9 step 3: dsa_arena's fused-site cases (`cp_decode_fuse_cases`) add AGENTX_UC_C32_PD_D's 14
# (B 16 / 24 at 7 buckets: 28 cold site regions of ~10 s) to the group's (one watchdog per group: TIMEOUT_S x the scale)
TEST_TIMEOUT_SCALE["dsa_arena"] = 2.0
# glm-agentx-uc-c32 plan 40 step 2: at level 3 those 14 cases compile the one-program site cold (their fused side) and
# `cp_site_cases` adds 4 shapes x (level 2 + level 3) regions: headroom for ~20 more cold regions of ~20-40 s
TEST_TIMEOUT_SCALE["dsa_arena"] = 3.0
INJECT_ENV = "GLM_SELFTEST_INJECT"  # TEST-ONLY (honored with the CPU stub engine only): "<test>:<kind>"


def tol_of(test: str) -> float:
    """The largest passing value of a test's cases (TOL = 2e-2 rel err; kda_vs_torch: score 1)."""
    return TEST_TOL.get(test, TOL)


def dsa_prefill_cases(ecfg) -> dict:
    """The DSA prefill cases {name: (C, start, n_valid)} of the served chunk T = max(ecfg.prefill_buckets): the last
    full chunk (start (cmax // T - 1) T, T valid rows) at its step's context bucket, and when cmax is not a multiple
    of T the tail chunk (start (cmax // T) T, min(DSA_PREFILL_PAD_ROWS, cmax - start) valid rows) at its bucket (cmax),
    the padded rows past C. The buckets are `ecfg.prefill_shape`'s, the shapes the scheduler launches."""
    T, cmax = max(ecfg.prefill_buckets), ecfg.cmax
    out, full = {}, cmax // T
    if full:
        start = (full - 1) * T
        C = ecfg.prefill_shape([(start, T)])[1]
        out[f"dsa_prefill_c{C}"] = (C, start, T)
    if cmax % T:
        start = full * T
        nv = min(DSA_PREFILL_PAD_ROWS, cmax - start)
        C = ecfg.prefill_shape([(start, nv)])[1]
        out[f"dsa_prefill_c{C}_pad"] = (C, start, nv)
    return out


def exit_code(test: str, kind: str) -> int:
    if test in T512_TESTS:
        return T512_CODE_BASE + len(KINDS) * T512_TESTS.index(test) + KINDS.index(kind)
    if test in UNION_T_TESTS:
        return UNION_T_CODE_BASE + len(KINDS) * UNION_T_TESTS.index(test) + KINDS.index(kind)
    if test in UNION_SEG_TESTS:
        return UNION_SEG_CODE_BASE + len(KINDS) * UNION_SEG_TESTS.index(test) + KINDS.index(kind)
    if test in L64_TESTS:
        return L64_CODE_BASE + len(KINDS) * L64_TESTS.index(test) + KINDS.index(kind)
    if test in L64_DSA_TESTS:
        return L64_DSA_CODE_BASE + len(KINDS) * L64_DSA_TESTS.index(test) + KINDS.index(kind)
    if test in MTP_KDA_TESTS:
        return MTP_KDA_CODE_BASE + len(KINDS) * MTP_KDA_TESTS.index(test) + KINDS.index(kind)
    if test in XHALF_TESTS:
        return XHALF_CODE_BASE + len(KINDS) * XHALF_TESTS.index(test) + KINDS.index(kind)
    if test in REUSE_TESTS:
        return REUSE_CODE_BASE + len(KINDS) * REUSE_TESTS.index(test) + KINDS.index(kind)
    if test in ARENA_TESTS:
        return ARENA_CODE_BASE + len(KINDS) * ARENA_TESTS.index(test) + KINDS.index(kind)
    if test in PAIR_TESTS:
        return PAIR_CODE_BASE + len(KINDS) * PAIR_TESTS.index(test) + KINDS.index(kind)
    if test in SPEC_DET_TESTS:
        return SPEC_DET_CODE_BASE + len(KINDS) * SPEC_DET_TESTS.index(test) + KINDS.index(kind)
    if test in PIPE_DET_TESTS:
        return PIPE_DET_CODE_BASE + len(KINDS) * PIPE_DET_TESTS.index(test) + KINDS.index(kind)
    if test in DSA_PREFILL_TESTS:
        return DSA_PREFILL_CODE_BASE + len(KINDS) * DSA_PREFILL_TESTS.index(test) + KINDS.index(kind)
    if test in MHC_NORM_TESTS:
        return MHC_NORM_CODE_BASE + len(KINDS) * MHC_NORM_TESTS.index(test) + KINDS.index(kind)
    if test in MOE_PREFILL_TESTS:
        return MOE_PREFILL_CODE_BASE + len(KINDS) * MOE_PREFILL_TESTS.index(test) + KINDS.index(kind)
    if test in DSA_FRONT_TESTS:
        return DSA_FRONT_CODE_BASE + len(KINDS) * DSA_FRONT_TESTS.index(test) + KINDS.index(kind)
    if test in DET_TESTS:
        return DET_CODE_BASE + len(KINDS) * DET_TESTS.index(test) + KINDS.index(kind)
    if test in KDA_TESTS:
        return KDA_CODE_BASE + len(KINDS) * KDA_TESTS.index(test) + KINDS.index(kind)
    return CODE_BASE + len(KINDS) * TESTS.index(test) + KINDS.index(kind)


def describe(code: int) -> str | None:
    """Exit code -> 'selftest <test> <kind>' (None if not a self-test code)."""
    if code == SETUP_CODE:
        return "selftest setup"
    k = code - CODE_BASE
    if 0 <= k < len(TESTS) * len(KINDS):
        return f"selftest {TESTS[k // len(KINDS)]} {KINDS[k % len(KINDS)]}"
    k = code - KDA_CODE_BASE
    if 0 <= k < len(KDA_TESTS) * len(KINDS):
        return f"selftest {KDA_TESTS[k // len(KINDS)]} {KINDS[k % len(KINDS)]}"
    k = code - DET_CODE_BASE
    if 0 <= k < len(DET_TESTS) * len(KINDS):
        return f"selftest {DET_TESTS[k // len(KINDS)]} {KINDS[k % len(KINDS)]}"
    k = code - DSA_FRONT_CODE_BASE
    if 0 <= k < len(DSA_FRONT_TESTS) * len(KINDS):
        return f"selftest {DSA_FRONT_TESTS[k // len(KINDS)]} {KINDS[k % len(KINDS)]}"
    k = code - MHC_NORM_CODE_BASE
    if 0 <= k < len(MHC_NORM_TESTS) * len(KINDS):
        return f"selftest {MHC_NORM_TESTS[k // len(KINDS)]} {KINDS[k % len(KINDS)]}"
    k = code - MOE_PREFILL_CODE_BASE
    if 0 <= k < len(MOE_PREFILL_TESTS) * len(KINDS):
        return f"selftest {MOE_PREFILL_TESTS[k // len(KINDS)]} {KINDS[k % len(KINDS)]}"
    k = code - DSA_PREFILL_CODE_BASE
    if 0 <= k < len(DSA_PREFILL_TESTS) * len(KINDS):
        return f"selftest {DSA_PREFILL_TESTS[k // len(KINDS)]} {KINDS[k % len(KINDS)]}"
    k = code - PIPE_DET_CODE_BASE
    if 0 <= k < len(PIPE_DET_TESTS) * len(KINDS):
        return f"selftest {PIPE_DET_TESTS[k // len(KINDS)]} {KINDS[k % len(KINDS)]}"
    k = code - PAIR_CODE_BASE
    if 0 <= k < len(PAIR_TESTS) * len(KINDS):
        return f"selftest {PAIR_TESTS[k // len(KINDS)]} {KINDS[k % len(KINDS)]}"
    k = code - SPEC_DET_CODE_BASE
    if 0 <= k < len(SPEC_DET_TESTS) * len(KINDS):
        return f"selftest {SPEC_DET_TESTS[k // len(KINDS)]} {KINDS[k % len(KINDS)]}"
    k = code - ARENA_CODE_BASE
    if 0 <= k < len(ARENA_TESTS) * len(KINDS):
        return f"selftest {ARENA_TESTS[k // len(KINDS)]} {KINDS[k % len(KINDS)]}"
    k = code - REUSE_CODE_BASE
    if 0 <= k < len(REUSE_TESTS) * len(KINDS):
        return f"selftest {REUSE_TESTS[k // len(KINDS)]} {KINDS[k % len(KINDS)]}"
    k = code - T512_CODE_BASE
    if 0 <= k < len(T512_TESTS) * len(KINDS):
        return f"selftest {T512_TESTS[k // len(KINDS)]} {KINDS[k % len(KINDS)]}"
    k = code - UNION_T_CODE_BASE
    if 0 <= k < len(UNION_T_TESTS) * len(KINDS):
        return f"selftest {UNION_T_TESTS[k // len(KINDS)]} {KINDS[k % len(KINDS)]}"
    k = code - L64_CODE_BASE
    if 0 <= k < len(L64_TESTS) * len(KINDS):
        return f"selftest {L64_TESTS[k // len(KINDS)]} {KINDS[k % len(KINDS)]}"
    k = code - L64_DSA_CODE_BASE
    if 0 <= k < len(L64_DSA_TESTS) * len(KINDS):
        return f"selftest {L64_DSA_TESTS[k // len(KINDS)]} {KINDS[k % len(KINDS)]}"
    k = code - MTP_KDA_CODE_BASE
    if 0 <= k < len(MTP_KDA_TESTS) * len(KINDS):
        return f"selftest {MTP_KDA_TESTS[k // len(KINDS)]} {KINDS[k % len(KINDS)]}"
    k = code - XHALF_CODE_BASE
    if 0 <= k < len(XHALF_TESTS) * len(KINDS):
        return f"selftest {XHALF_TESTS[k // len(KINDS)]} {KINDS[k % len(KINDS)]}"
    k = code - UNION_SEG_CODE_BASE
    if 0 <= k < len(UNION_SEG_TESTS) * len(KINDS):
        return f"selftest {UNION_SEG_TESTS[k // len(KINDS)]} {KINDS[k % len(KINDS)]}"
    return None


class Case(NamedTuple):
    name: str  # logged name
    test: str  # one of TESTS (selects the exit code)
    fn: Callable[[], float]  # runs the device path and its reference; returns the rel err


class SelfTestExit(SystemExit):
    """Raised instead of exiting when `run(..., exit=False)` (unit tests)."""


class ReplicaCommError(RuntimeError):
    """Round 13: a replica collective of the determinism test (the combine / gather over the gloo world) failed, e.g.
    because a peer rank died: not a determinism failure, so it is not mapped to a case's code; it reaches the worker,
    which exits with its warm-up stage code (the frontend then reports the dead peer's own code or a warm-up
    failure)."""


def _exit(code: int, log, exit: bool):
    log(f"SELFTEST EXIT {code} ({describe(code)})")
    if exit:
        import sys

        sys.stdout.flush()
        os._exit(code)
    raise SelfTestExit(code)


class _Watchdog:
    def __init__(self, log, exit: bool):
        self.log, self.exit, self.timer = log, exit, None
        self.fired = None

    def arm(self, test: str, timeout_s: float):
        self.cancel()
        code = exit_code(test, "timeout")

        def fire():
            self.fired = code
            self.log(f"SELFTEST FAIL {test} timeout (no result after {timeout_s:.0f} s)")
            if self.exit:
                _exit(code, self.log, True)

        self.timer = threading.Timer(timeout_s, fire)
        self.timer.daemon = True
        self.timer.start()

    def cancel(self):
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None


def progress_text(rec: dict) -> str:
    """The leader's progress line for one case record of `run` (worker `st_progress`): its verdict and value. `run`
    reports a failing case too, before the rank exits, so the verdict comes from the record (j6 of glm-8k1k-c128: a
    hard-coded PASS made failing cases read as passing in the service log)."""
    return f"selftest {rec['name']} {'PASS' if rec['ok'] else 'FAIL'} rel_err {rec['rel_err']:.2e}"


def run(cases: list[Case], log, progress=None, timeout_s: float = TIMEOUT_S, exit: bool = True,
        release=None) -> list[dict]:
    """Run the cases in order (grouped by test); log one SELFTEST line per case; on the first failure exit with its
    code (os._exit, or SelfTestExit when exit=False). Returns the per-case records when everything passed.
    release (gpu-mtp plan 4 stage 3d): called before every case (`runtime.release_cached`): the previous case's freed
    tensors go back from the caching allocator to the runtime, whose NEFF loads (scratchpad growth, collectives
    buffers) cannot drain that cache themselves (j18: an M 32768 case's NEFF load refused after the M 16384 cases)."""
    out = []
    dog = _Watchdog(log, exit)
    cur = None
    local_tests = {c.test for c in cases if is_local_case(c.name)}  # plan 38: groups with item-local cases
    try:
        for case in cases:
            if case.test != cur:
                cur = case.test
                dog.arm(cur, timeout_s * TEST_TIMEOUT_SCALE.get(cur, 1.0)
                        * (LOCAL_TIMEOUT_SCALE if cur in local_tests else 1.0))
            if release is not None:
                release()
            t0 = time.monotonic()
            try:
                err = float(case.fn())
            except SelfTestExit:
                raise
            except BaseException as exc:  # noqa: BLE001 - an NRT fault surfaces as a RuntimeError here
                dog.cancel()
                log(f"SELFTEST FAIL {case.name} error {type(exc).__name__}: {str(exc)[:500]}")
                _exit(exit_code(case.test, "error"), log, exit)
            if dog.fired is not None:  # exit=False: the watchdog fired while the case ran
                _exit(dog.fired, log, exit)
            secs = time.monotonic() - t0
            ok = math.isfinite(err) and err <= tol_of(case.test)
            log(f"SELFTEST {'PASS' if ok else 'FAIL'} {case.name} {err:.3e} ({secs:.1f} s)")
            rec = dict(name=case.name, test=case.test, rel_err=err, ok=ok, seconds=round(secs, 1))
            if progress is not None:
                progress(rec)
            if not ok:
                dog.cancel()
                _exit(exit_code(case.test, "fail"), log, exit)
            out.append(rec)
    finally:
        dog.cancel()
    return out


# ---------------------------------------------------------------------------------------------- stub (CPU tests)


def stub_cases(step_s: float = 0.01) -> list[Case]:
    """TEST-ONLY cases for the CPU stub engine: the same names / tests / codes, no device. GLM_SELFTEST_INJECT=
    '<test>:<kind>' makes that test fail (rel err 1.0; kda_vs_torch, kda_decode_vs_torch: score 2.0), raise, or hang
    until its watchdog fires."""
    inject = os.environ.get(INJECT_ENV, "")
    bad_test, _, bad_kind = inject.partition(":")

    def make(test):
        def fn():
            time.sleep(step_s)
            if test == bad_test:
                if bad_kind == "fail":
                    return max(1.0, 2.0 * tol_of(test))
                if bad_kind == "error":
                    raise RuntimeError(f"{INJECT_ENV}={inject}: injected error")
                if bad_kind == "timeout":
                    time.sleep(3600)
            return 0.0

        return fn

    return [Case(n, t, make(t)) for t in ALL_TESTS for n in case_names(t)]


def case_names(test: str) -> tuple:
    """The logged case names of a test (device and stub cases alike)."""
    if test.startswith("moe_m"):
        return tuple(f"{test}_{r}" for r in MOE_ROUTINGS)
    if test in MHC_ROWS:
        return tuple(f"{test}_n{n}_{which}" for n in MHC_ROWS[test] for which in ("attn", "ffn"))
    if test.startswith("dsa_b"):
        return (test, f"{test}_edge")  # round 8: + the sparse decode kernel's edge rows
    if test == "kda_prefill":
        return tuple(KDA_CASES)  # round 9: T 2048 full, padded inside a chunk
    if test == "kda_vs_torch":
        return tuple(KDA_VS_TORCH_CASES)  # round 10: the same shapes, NKI block vs compiled torch block
    if test == "kda_decode_vs_torch":
        return tuple(KDA_DEC_CASES)  # round 11: decode B 8 and 16, NKI kernel vs compiled torch decode block
    if test == "dsa_front_vs_torch":
        return tuple(DSA_FRONT_CASES)  # round 14: B 8 / 16 long contexts and edge rows, the C 2048 bucket
    if test == "mhc_norm_vs_torch":  # round 17: N 1 / 2 / 8 / 16, the engine's boundary and the swapped weight sets
        return tuple(f"{test}_n{n}_{which}" for n in MHC_NORM_ROWS for which in ("attn", "ffn"))
    if test in MOE_PREFILL_TESTS:  # round 16: the real router and a hot expert; i15 plan 2: + the padded-rows case
        return tuple(f"{test}_{r}" for r in MOE_PREFILL_ROUTINGS) + \
            ((MOE_PREFILL_PAD_CASE, MOE_PREFILL_BF16_CASE, MOE_PREFILL_MAP_CASE) + MOE_PREFILL_M32_CASES
             if test == "moe_prefill_m16384" else ())  # i15 plans 2 / 30 / 36 / 41
    if test == "dsa_prefill":
        return tuple(DSA_PREFILL_CASES)  # plan 6: C 8192 (key-tile skipping) and C = cmax with padded rows
    if test == "kda_pair":
        return tuple(PAIR_CASES)  # gpu-mtp plan 4: the KDA pair kernel at B 16 / 32 (c32-mtp plan 1: + 8)
    return (test,)


# ---------------------------------------------------------------------------------------------- device cases


def _rel(a, b) -> float:
    a, b = a.detach().cpu().double(), b.detach().cpu().double()
    if not bool(a.isfinite().all()):
        return float("nan")
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def _normed_rows(M: int, D: int, seed: int, norm_w=None):
    import torch

    g = torch.Generator().manual_seed(seed)
    x = torch.randn(M, D, generator=g)
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)
    if norm_w is not None:
        x = x * norm_w.float()
    return x.to(torch.bfloat16)


def moe_reference(x, w, aff):
    """fp32 reference of the routed partial: exact block dequant, fp32 matmuls, clamped SwiGLU x affinity in fp32
    rounded once to bf16 (the kernel's rounding before the down projection), fp32 down projection and expert sum."""
    import torch

    from merlin.serving.glm5_flash.neuron.ops import moe, moe_pc

    if moe.is_pc(w):  # i15-gpu plan 1: the per-channel shard's numerics (BF16 rows; `moe_pc.emul_decode`, fp64 sums)
        return moe_pc.emul_decode(x, aff, w, gu_natural=moe.gu_natural)
    y = torch.zeros(x.shape[0], x.shape[1])
    w_gu = moe.gu_natural(w)  # plan 19: the shard's gate|up tiles back to the input-major layout
    for e in range(w["w_gu"].shape[0]):
        if not bool((aff[:, e] != 0).any()):
            continue
        gu = moe.dequant_blk(w_gu[e], w["w_gu_s"][e], torch.float32)
        dn = moe.dequant_blk(w["w_dn"][e], w["w_dn_s"][e], torch.float32)
        h = moe.swiglu(x.float() @ gu) * aff[:, e:e + 1]
        y += h.to(torch.bfloat16).float() @ dn
    return y


def hot_affinities(M: int, EL: int, seed: int):
    """[M, EL] fp32 affinities with one hot expert routed from every row (several work items of one expert) and a
    random few others (weights in [0.1, 1.1))."""
    import torch

    g = torch.Generator().manual_seed(seed)
    aff = torch.zeros(M, EL)
    hot = seed % EL
    aff[:, hot] = torch.rand(M, generator=g) + 0.1
    for e in range(EL):
        if e != hot:
            rows = torch.rand(M, generator=g) < 0.15
            aff[rows, e] = torch.rand(int(rows.sum()), generator=g) + 0.1
    return aff


def all_active_affinities(M: int, EL: int, seed: int):
    """[M, EL] fp32 affinities with every local expert routed from >= 1 row (weights in [0.1, 1.1))."""
    import torch

    g = torch.Generator().manual_seed(seed)
    aff = torch.zeros(M, EL)
    for e in range(EL):
        rows = torch.rand(M, generator=g) < 0.3
        rows[(3 * e) % M] = True
        aff[rows, e] = torch.rand(int(rows.sum()), generator=g) + 0.1
    return aff


def _moe_region(x, aff, w):
    """The decode-MoE device path as one region. The output is made contiguous: routed_fp8_active returns a transposed
    view, and a region output that is a non-contiguous view cannot be read back with .cpu() on the lite route
    (NOTES.md)."""
    from merlin.serving.glm5_flash.neuron.ops import moe

    return moe.routed_fp8_active(x, aff, w).contiguous()


def _moe_router_region(x, wts, ids, w):
    """Round 13: the production decode slot mapping (`moe.local_affinities_dense` of the routing ids against this
    rank's table `slot_ids`, as `moe.ffn_fp8_active` runs it after the router) plus the routed-row kernel, from a
    routing (wts [M, 8] fp32, ids [M, 8] int32), as one region. Returns (partial [M, H] fp32, aff [M, 9] fp32), both
    contiguous."""
    from merlin.serving.glm5_flash.neuron.ops import moe

    aff = moe.local_affinities_dense(wts, ids, w["slot_ids"])
    return moe.routed_fp8_active(x, aff, w).contiguous(), aff.contiguous()


def _moe_route_region(x, keep, w):
    """i15 plan 21: the decode routing kernel (`moe.route_tables`, debug outputs) on the rank's device shard."""
    from merlin.serving.glm5_flash.neuron.ops import moe

    return tuple(o.contiguous() for o in moe.route_tables(x, w, keep, debug=True))


def _moe_fused_region(x, keep, w):
    """Plan 4 (glm-8k1k-i15-gpu): the production decode routed path (`moe.routed_fp8_active_fused`: the routing
    kernel's owner-stage form over the 12 decode slots + the routed kernel on the 13-row stack) as one region."""
    from merlin.serving.glm5_flash.neuron.ops import moe

    return moe.routed_fp8_active_fused(x, w, keep).contiguous()


def _moe_fused_pad_region(x, keep, w):
    """glm-agentx-uc-c32 plan 34: `_moe_fused_region` on plan 11's padded control (`moe.routed_fp8_active_fused`
    m_kernel PAD_ROWS: the rows padded with validity 0 to the M 128 kernel's 128 rows) as one region."""
    from merlin.serving.glm5_flash.neuron.ops import moe

    return moe.routed_fp8_active_fused(x, w, keep, m_kernel=moe.PAD_ROWS).contiguous()


def _moe_pad_region(x, aff, w):
    """glm-agentx-uc-c32 plan 34: `_moe_region` on plan 11's padded control (`moe.routed_fp8_active` m_kernel
    PAD_ROWS) as one region."""
    from merlin.serving.glm5_flash.neuron.ops import moe

    return moe.routed_fp8_active(x, aff, w, m_kernel=moe.PAD_ROWS).contiguous()


def moe_native_check(y_nat, y_pad, y_ref) -> tuple[float, dict]:
    """glm-agentx-uc-c32 plan 34 (moe_m<M>_native): the routed partial of a native M-row call (64 < M < 128, the
    M <= 128 body's ceil PSUM splits) against plan 11's padded control on the same rows and routing, bit for bit (raw
    bytes, `bits_equal`), and against the fp32 reference -> (score, info): the native call's rel err vs fp32 when
    bitwise, else inf (the moe test's exit code)."""
    import torch

    y_nat, y_pad = y_nat.detach().cpu().contiguous(), y_pad.detach().cpu().contiguous()
    bit = bits_equal(y_nat, y_pad)
    rows = None
    if not bit and y_nat.shape == y_pad.shape and y_nat.dtype == y_pad.dtype == torch.float32:
        rows = [int(r) for r in (y_nat.view(torch.int32) != y_pad.view(torch.int32)).any(1).nonzero().view(-1)]
    info = dict(bitwise=bit, rows_differ=rows, rel_vs_fp32=_rel(y_nat, y_ref), pad_rel_vs_fp32=_rel(y_pad, y_ref))
    return (info["rel_vs_fp32"] if bit else float("inf")), info


def _moe_fused_parent_region(x, keep, w):
    """glm-agentx-uc-c32 plan 38: `_moe_fused_region` on the M <= 128 body (`moe.routed_fp8_active_fused` local "",
    the item-local form's parent) as one region (moe_m<M>_local's reference)."""
    from merlin.serving.glm5_flash.neuron.ops import moe

    return moe.routed_fp8_active_fused(x, w, keep, local="").contiguous()


def _moe_parent_region(x, aff, w):
    """Plan 38: `_moe_region` on the M <= 128 body (`moe.routed_fp8_active` local "") as one region (a shard without
    the decode copies)."""
    from merlin.serving.glm5_flash.neuron.ops import moe

    return moe.routed_fp8_active(x, aff, w, local="").contiguous()


LOCAL_TIMEOUT_SCALE = 2.0  # plan 38: a test group holding moe_m<M>_local cases (their cold item-local and parent
#   regions at M 96 / 128 beside the group's own: PD_D) gets this many TIMEOUT_S (`run`)


def is_local_case(name: str) -> bool:
    """Plan 38: is `name` an item-local decode MoE case (moe_m<M>_local)?"""
    head, _, m = name.partition("_m")
    return head == "moe" and m.endswith("_local") and m[:-len("_local")].isdigit()


def moe_local_check(y_loc, y_par, y_ref, form: str) -> tuple[float, dict]:
    """glm-agentx-uc-c32 plan 38 (moe_m<M>_local): the served routed path with the item-local decode kernel (form "a",
    `moe.DECODE_LOCAL`) against its parent, the M <= 128 body, on the same rows and routing -> (score, info): the
    local call's rel err vs the fp32 reference when its line holds, else inf (the moe test's exit code). Form "a":
    every element bit for bit the parent's (raw bytes)."""
    import torch

    y_loc, y_par = y_loc.detach().cpu().contiguous(), y_par.detach().cpu().contiguous()
    bit = bits_equal(y_loc, y_par)
    rows, maxrel = None, None
    same = y_loc.shape == y_par.shape and y_loc.dtype == y_par.dtype == torch.float32
    if not bit and same:
        rows = [int(r) for r in (y_loc.view(torch.int32) != y_par.view(torch.int32)).any(1).nonzero().view(-1)]
    if same:
        den = float(y_par.abs().max())
        maxrel = float((y_loc - y_par).abs().max()) / den if den > 0 else (0.0 if bit else float("inf"))
    info = dict(form=form, bitwise=bit, rows_differ=rows, maxrel_vs_parent=maxrel, rel_vs_fp32=_rel(y_loc, y_ref),
                parent_rel_vs_fp32=_rel(y_par, y_ref))
    ok = bit if form == "a" else False  # only bitwise form "a" is served; any other form fails closed
    info["ok"] = bool(ok)
    return (info["rel_vs_fp32"] if ok else float("inf")), info


def stack_slot_weights(w):
    """Plan 4: a 12-slot weights dict (the decode slots' rows of the 13-row stack) for `moe_reference`."""
    from merlin.serving.glm5_flash.neuron.ops import moe
    from merlin.serving.glm5_flash.neuron.ops import moe_placement as PL

    rows = PL.decode_slot_rows()
    out = {k: w[k + "13"][rows] for k in moe.copy_keys(w, "13")}
    out[moe.GU_TILED] = w.get(moe.GU_TILED)
    return {k: v for k, v in out.items() if v is not None}


ROUTE_PAD = (14, 15)  # i15 plan 21: rows t % 16 in ROUTE_PAD are padded in the route check (as an engine group)


def route_case_check(x, w_cpu, outs) -> tuple[float, dict]:
    """i15 plan 21 (in moe_m64_router): the routing kernel's debug outputs on rows x with ROUTE_PAD rows padded ->
    (score, info). Exact checks (`moe.route_audit`: the exact top-8 of its own fp32 choice values with the lower id on
    ties, padded rows 0, the tables bit for bit `row_items` / `first_item_expert` of its own aff) and against the fp64
    reference (`moe.route_vs_reference`: a differing set only at a near tie); score = the weights' rel err against the
    CPU fp32 torch router's (`moe.router` + `keep_routing` + `local_affinities`) on the rows whose sets agree,
    inf on any failed check."""
    import torch

    from merlin.serving.glm5_flash.neuron.ops import moe

    M = x.shape[0]
    keep = route_keep(M)
    audit = moe.route_audit(x, w_cpu, keep, outs)
    vs = moe.route_vs_reference(x, w_cpu, outs)
    wts, ids = moe.router(x, w_cpu)
    own = len(outs) > 10  # plan 4: the owner-stage form (12 decode slots x the kernel's owner mask)
    sid = w_cpu["dec_slot_ids"] if own else w_cpu["slot_ids"]
    aff_cpu, _ = moe.local_affinities(moe.keep_routing(wts, keep), ids, sid)  # (the loop mapping)
    if own:
        aff_cpu = aff_cpu * outs[10].detach().cpu()[0:1]
    sel_k = outs[8].detach().cpu() == moe.ROUTE_MARK
    sel_c = torch.zeros_like(sel_k)
    sel_c[torch.arange(M).view(M, 1), ids.long()] = True
    same = (sel_k == sel_c).all(1)
    aff_k = outs[6].detach().cpu()
    rel = _rel(aff_k[same], aff_cpu[same]) if bool(same.any()) else 0.0
    info = dict(audit=audit, vs_fp64=vs, rows_same_as_cpu=int(same.sum()), aff_rel_vs_cpu=rel)
    ok = audit["ok"] and vs["ok"] and math.isfinite(rel)
    return (rel if ok else float("inf")), info


def route_keep(M: int):
    import torch

    k = torch.ones(M, 1)
    for t in range(M):
        if t % 16 in ROUTE_PAD:
            k[t] = 0.0
    return k


def _moe_prefill_region(x, wts, ids, sh, w):
    """Round 15: the production prefill routed path from a routing (wts [M, 8] fp32, ids [M, 8] int32) as one region:
    the slot mapping `moe.local_affinities` on the rank's table `slot_ids` (as `moe.ffn_fp8_prefill` runs it after the
    router), then `moe.routed_fp8_prefill` (the nkilib mapping kernels + the FP8 prefill kernel) onto the shared
    partial sh [M, H] fp32. Returns (out [M, H] fp32, aff [M, 9] fp32), both contiguous.
    Plan 14 (the shard carries the prefill copy slot): `moe.prefill_affinities` over the 10 prefill slots (each
    expert's rows split among its holders) and the kernel on the 10-slot stacks, exactly as `moe.ffn_fp8_prefill`;
    aff is [M, 10]."""
    from merlin.serving.glm5_flash.neuron.ops import moe

    if "pf_slot_ids" in w:  # plan 14: the production prefill mapping over the 10 prefill slots (9 + the copy)
        aff = moe.prefill_affinities(wts, ids, w)
        return moe.routed_fp8_prefill(x, aff, moe.prefill_weights(w), sh).contiguous(), aff.contiguous()
    aff, _ = moe.local_affinities(wts, ids, w["slot_ids"])
    return moe.routed_fp8_prefill(x, aff, w, sh).contiguous(), aff.contiguous()


def _moe_prefill_map_region(wts, ids, w):
    """i15 plan 36: the prefill routing map both ways in one region: the NKI map kernel (`moe.prefill_map`) and the
    torch mapping (`moe.prefill_tiles(moe.prefill_affinities(...))`, the nkilib kernels). Returns (aff [M*10, 1], tok,
    trips) of the kernel, then (aff [M, 10], tok, trips) of the torch mapping, all contiguous."""
    from merlin.serving.glm5_flash.neuron.ops import moe

    aff_k, tok_k, trips_k = moe.prefill_map(wts, ids, w)
    aff_t = moe.prefill_affinities(wts, ids, w)
    tok_t, trips_t = moe.prefill_tiles(aff_t)
    return aff_k.contiguous(), tok_k.contiguous(), trips_k.contiguous(), aff_t.contiguous(), tok_t, trips_t


def _moe_prefill_native_region(x, wts, ids, sh, w):
    """i15 plan 41: the served M 32768 routed path as `moe.ffn_fp8_prefill` runs it ("native"): the map kernel (two
    pieces) and ONE routed kernel call onto sh. Returns (out [M, H], aff [M, 10] fp32), both contiguous."""
    from merlin.serving.glm5_flash.neuron.ops import moe

    M = x.shape[0]
    aff, tok, trips = moe.prefill_map(wts, ids, w)
    out = moe.routed_fp8_prefill(x, aff, moe.prefill_weights(w), sh, mapped=(tok, trips))
    return out.contiguous(), aff.view(M, -1).contiguous()


def _moe_prefill_split_region(x, wts, ids, sh, w):
    """i15 plan 41: the same rows as row-disjoint M 16384 pieces (`moe.PREFILL_LARGE_M` "split"): per piece the map
    kernel and one routed kernel call onto that piece of sh, concatenated. Returns out [M, H]."""
    import torch

    from merlin.serving.glm5_flash.neuron.ops import moe

    outs = []
    for b in range(0, x.shape[0], moe.PREFILL_MAX_M):
        e = b + moe.PREFILL_MAX_M
        aff, tok, trips = moe.prefill_map(wts[b:e], ids[b:e], w)
        outs.append(moe.routed_fp8_prefill(x[b:e], aff, moe.prefill_weights(w), sh[b:e], mapped=(tok, trips)))
    return torch.cat(outs, 0).contiguous()


def _moe_prefill_map_pieces_region(wts, ids, w):
    """i15 plan 41: the map kernel at M 32768 and the torch mapping per M 16384 piece: (aff_k [M*10, 1], tok_k, trips_k,
    aff_t [M, 10], then tok / trips of each piece), all contiguous (the host merges the pieces: `merge_piece_tiles`)."""
    from merlin.serving.glm5_flash.neuron.ops import moe

    aff_k, tok_k, trips_k = moe.prefill_map(wts, ids, w)
    aff_t = moe.prefill_affinities(wts, ids, w)
    outs = [aff_k, tok_k, trips_k, aff_t]
    for b in range(0, wts.shape[0], moe.PREFILL_MAX_M):
        outs += list(moe.prefill_tiles(aff_t[b:b + moe.PREFILL_MAX_M]))
    return tuple(o.contiguous() for o in outs)


def moe_prefill_map_compare(outs, aff_py) -> dict:
    """i15 plan 36: the map kernel's (aff, tok, trips) vs the torch mapping's and aff vs the plain-Python table
    mapping aff_py [M, 10], bit for bit (CPU tensors)."""
    aff_k, tok_k, trips_k, aff_t, tok_t, trips_t = outs
    M = aff_t.shape[0]
    d = dict(aff=bits_equal(aff_k.view(M, -1), aff_t), aff_table=bits_equal(aff_t, aff_py),
             tok=tok_k.shape == tok_t.shape and bool((tok_k == tok_t).all()),
             trips=trips_k.shape == trips_t.shape and bool((trips_k == trips_t).all()))
    d["ok"] = all(d.values())
    d["tiles"] = int(trips_t.view(-1)[10:20].sum())
    return d


def _moe_prefill_keep_region(x, wts, ids, keep, sh, w):
    """i15 plan 2: `_moe_prefill_region` on the routing weights masked by the rows' validity keep [M, 1] fp32 with the
    engine's own `moe.keep_routing` (padded rows: weights 0, so no routed work). Returns (out, aff) as it."""
    from merlin.serving.glm5_flash.neuron.ops import moe

    return _moe_prefill_region(x, moe.keep_routing(wts, keep), ids, sh, w)


def prefill_hot_routing(M: int, hot_id: int, seed: int, n_experts: int = 288, k: int = 8, also: int | None = None):
    """A top-8 routing (wts [M, k] fp32: positive, sum 2.5 per row; ids [M, k] int32: distinct per row) whose first
    choice is the global expert `hot_id` on every row (the rank's hot expert: M / 128 tiles of one expert), the other 7
    random (some land on the rank's other experts). Plan 14: `also` (an expert id != hot_id) is every row's second
    choice (the rank's prefill copy: its rows split among the expert's holders), the other 6 random."""
    import torch

    g = torch.Generator().manual_seed(seed)
    ids = torch.empty(M, k, dtype=torch.int32)
    fixed = [hot_id] + ([] if also is None else [also])
    others = torch.tensor([e for e in range(n_experts) if e not in fixed])
    for t in range(M):
        ids[t, :len(fixed)] = torch.tensor(fixed, dtype=torch.int32)
        ids[t, len(fixed):] = others[torch.randperm(len(others), generator=g)[:k - len(fixed)]].to(torch.int32)
    wts = torch.rand(M, k, generator=g) + 0.1
    return wts / wts.sum(-1, keepdim=True) * 2.5, ids


def prefill_reference_rows(aff, sample: int = MOE_PREFILL_SAMPLE):
    """The rows the prefill cases compare: for every active local expert the first row of each of its 128-row tiles
    (its routed rows in ascending order, as the kernel's mapping tiles them) and its last row, plus `sample` evenly
    spread rows. -> sorted int64 ids."""
    import torch

    M, EL = aff.shape
    ids = set(range(0, M, max(1, M // sample)))
    for e in range(EL):
        rows = torch.nonzero(aff[:, e] != 0).view(-1)
        if len(rows):
            ids.update(rows[::128].tolist())
            ids.add(int(rows[-1]))
    return torch.tensor(sorted(ids), dtype=torch.int64)


def moe_prefill_reference(x, w, aff, sh, rows):
    """The compiled torch routed-expert math on `rows` (fp32 on CPU): sh[rows] + sum over each row's local experts of
    bf16(silu(min(g, 10)) * clamp(u, -10, 10) * aff) @ W_dn with W = bf16(fp8 x s) (`moe.dequant_blk`, bf16) and fp32
    GEMM outputs. -> [len(rows), H] fp32."""
    import torch

    from merlin.serving.glm5_flash.neuron.ops import moe, moe_pc

    if moe.is_pc(w):  # per-channel shard: W-only numerics (`moe_pc.emul_routed`, fp32 sums; PREFILL_PC_KERNEL iprbw)
        return moe_pc.emul_routed(x, aff, w, sh.float(), rows=rows, gu_natural=moe.gu_natural)
    xs, a = x[rows].float(), aff[rows].float()
    y = sh[rows].float().clone()
    w_gu = moe.gu_natural(w)  # plan 19: the shard's gate|up tiles back to the input-major layout
    for e in range(w["w_gu"].shape[0]):
        sel = a[:, e] != 0
        if not bool(sel.any()):
            continue
        gu = moe.dequant_blk(w_gu[e], w["w_gu_s"][e], torch.bfloat16).float()
        dn = moe.dequant_blk(w["w_dn"][e], w["w_dn_s"][e], torch.bfloat16).float()
        h = (moe.swiglu(xs[sel] @ gu) * a[sel, e:e + 1]).to(torch.bfloat16).float()
        y[sel] += h @ dn
    return y


def bits_equal(a, b) -> bool:
    """Bitwise equality of two CPU tensors (same dtype and shape; compared as raw bytes: -0.0 != 0.0, equal NaN bits
    are equal)."""
    import torch

    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    return bool(torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)))


def dsa_case_inputs(B: int, n_valid_rows: int, S: int, cmax: int, C: int, seed: int, ape):
    """Host inputs of a DSA decode self-test step: x [B, 1, 4096] bf16, bf16 caches lat/ik/ig [S, cmax, .] with
    random contexts for slots 1..n_valid_rows (stale random data beyond each row's position), the pooled-key cache pk
    [S, cmax/4, 128] fp32 holding pool_keys of every complete pool and garbage in each row's open pool, slots / start /
    n_valid int32 [B] (padded rows: slot 0, n_valid 0). Positions in [2100, C - 8), half pool-completing."""
    import torch

    from merlin.serving.glm5_flash.neuron.ops import dsa

    g = torch.Generator().manual_seed(seed)
    c = dsa.new_cache(S, cmax, pooled=True)
    for k in ("lat", "ik", "ig"):
        c[k] = (torch.randn(c[k].shape, generator=g) * (2.0 if k == "ig" else 1.0)).to(torch.bfloat16)
    span = C - 8 - 2100
    pos = []
    for i in range(n_valid_rows):
        p = 2100 + (i * 977 + 131) % span
        p = p - p % 4 + (3 if i % 2 == 0 else (i // 2) % 3)  # even rows complete a pool, odd rows do not
        pos.append(p)
    slots = list(range(1, n_valid_rows + 1)) + [0] * (B - n_valid_rows)
    start = pos + [0] * (B - n_valid_rows)
    nval = [1] * n_valid_rows + [0] * (B - n_valid_rows)
    P = cmax // dsa.KPOOL
    c["pk"] = (torch.randn(S, P, dsa.IDX_DIM, generator=g) * 50.0).to(dsa.pk_dtype())  # plan 6: cache dtype
    for s, p in zip(slots[:n_valid_rows], pos):
        nc = p // dsa.KPOOL  # ... except the complete pools before the step (as prefill / decode left them)
        c["pk"][s, :nc] = dsa.pool_keys(c["ik"][s:s + 1, :nc * 4], c["ig"][s:s + 1, :nc * 4], ape)[0]
    x = _normed_rows(B, dsa.HIDDEN, seed + 1).view(B, 1, dsa.HIDDEN)
    i32 = lambda v: torch.tensor(v, dtype=torch.int32)  # noqa: E731
    return x, c, i32(slots), i32(start), i32(nval)


def dsa_edge_inputs(B: int, S: int, cmax: int, C: int, seed: int, ape):
    """Host inputs of a sparse-decode edge step (round 8), the same contract as `dsa_case_inputs`: B - 1 valid rows in
    slots 1..B-1 + one padded row (slot 0, n_valid 0). Positions of rows 0-6: a fresh slot (pos 0, 1 or 2: the open
    pool's tail only), the first complete pool (pos 3), < 512 visible pools (pos 1200 and 2045), exactly 512 visible
    pools (pos 2047, completing pool 511), 513 (pos 2051), the last position (pos C - 1: the open pool is clamped and
    empty); row i >= 7 (B 16): p - p % 4 + i % 4 with p = 2100 + (i * 1009) % (C - 2208), every pool phase at long
    contexts. The pooled-key cache holds garbage except the complete pools before the step."""
    import torch

    from merlin.serving.glm5_flash.neuron.ops import dsa

    assert B >= 8, B  # seven special rows + the padded row
    g = torch.Generator().manual_seed(seed)
    c = dsa.new_cache(S, cmax, pooled=True)
    for k in ("lat", "ik", "ig"):
        c[k] = (torch.randn(c[k].shape, generator=g) * (2.0 if k == "ig" else 1.0)).to(torch.bfloat16)
    nv = B - 1
    pos = [seed % 3, 3, 1200, 2045, 2047, 2051, C - 1][:nv]
    i = len(pos)
    while len(pos) < nv:
        p = 2100 + (i * 1009) % (C - 2208)
        pos.append(p - p % 4 + i % 4)
        i += 1
    slots = list(range(1, nv + 1)) + [0]
    start = pos + [0]
    nval = [1] * nv + [0]
    P = cmax // dsa.KPOOL
    c["pk"] = (torch.randn(S, P, dsa.IDX_DIM, generator=g) * 50.0).to(dsa.pk_dtype())  # plan 6: cache dtype
    for s, p in zip(slots[:nv], pos):
        nc = p // dsa.KPOOL
        if nc:
            c["pk"][s, :nc] = dsa.pool_keys(c["ik"][s:s + 1, :nc * 4], c["ig"][s:s + 1, :nc * 4], ape)[0]
    x = _normed_rows(B, dsa.HIDDEN, seed + 1).view(B, 1, dsa.HIDDEN)
    i32 = lambda v: torch.tensor(v, dtype=torch.int32)  # noqa: E731
    return x, c, i32(slots), i32(start), i32(nval)


def dsa_reference(x, w, c, slots, start, n_valid, C: int, poolsel_dev):
    """fp32 reference of one decode step given the host caches (before the step) and the device's pool selection:
    -> (y [B, 4096], scores [B, C/4]) for every row (padded rows included; callers drop them)."""
    import torch

    from merlin.serving.glm5_flash.neuron.ops import dsa
    from merlin.serving.glm5_flash.neuron.ops.common import Fp8W, lin

    f32 = torch.float32
    w32 = {k: (v if isinstance(v, Fp8W) else v.to(f32)) for k, v in w.items()}
    B = x.shape[0]
    cc = {k: c[k].to(f32) for k in ("lat", "ik", "ig")}
    q, latent, q_idx, k_i, g_i, wts = dsa.project(x.reshape(B, -1).to(f32), w32)
    dsa.cache_write(cc["lat"], slots, start, n_valid, latent.view(B, 1, -1))
    dsa.cache_write(cc["ik"], slots, start, n_valid, k_i.view(B, 1, -1))
    dsa.cache_write(cc["ig"], slots, start, n_valid, g_i.view(B, 1, -1))
    pk = dsa.pool_keys(dsa.read_ctx(cc["ik"], slots, C), dsa.read_ctx(cc["ig"], slots, C), w32["idx_ape"])
    sc = dsa.scores(q_idx.view(B, 1, dsa.IDX_HEADS, dsa.IDX_DIM), wts.view(B, 1, dsa.IDX_HEADS), pk)
    pos = start[:, None]
    tmask = dsa.token_mask(poolsel_dev.bool(), pos, C)
    o = dsa.mla_attention(q.view(B, 1, -1, dsa.QK_DIM), w32, dsa.read_ctx(cc["lat"], slots, C), tmask)
    y = lin(o.reshape(B, -1), w32["o"]).view(B, -1)
    return y, sc[:, 0]


def _dsa_region(x, w, lat, ik, ig, pk, slots, start, n_valid, C, own_rows=None, mask_gather=None):
    from merlin.serving.glm5_flash.neuron.ops import dsa

    out = dsa.dsa_forward(x, w, lat, ik, ig, slots, start, n_valid, C, debug=True, pk=pk, own_rows=own_rows,
                          mask_gather=mask_gather)
    return out["y"].contiguous(), out["scores"].contiguous(), out["poolsel"].to(x.dtype).contiguous()


def dsa_check(x, c, slots, start, n_valid, C: int, y_dev, sc_dev, sel_dev, w_cpu) -> float:
    """Compare a device DSA decode step (y, scores, pool selection) with the fp32 reference; the rel err (inf if the
    device's selection is not the exact top-512 rule on its own scores)."""
    import torch

    from merlin.serving.glm5_flash.neuron.ops import dsa

    valid = n_valid > 0
    pos = start[:, None]
    sel_dev = sel_dev.view(sel_dev.shape[0], 1, -1) > 0
    exact = dsa.select_pools(sc_dev.view(sc_dev.shape[0], 1, -1).float(), pos)
    if not torch.equal(exact[valid], sel_dev[valid]):
        return float("inf")
    if not bool(y_dev.isfinite().all()):  # every row, padded rows included (a NaN row would poison later layers)
        return float("inf")
    y_ref, sc_ref = dsa_reference(x, w_cpu, c, slots, start, n_valid, C, sel_dev.to(torch.float32))
    P = sc_ref.shape[-1]
    vis = torch.arange(P)[None, :] < ((start + 1) // dsa.KPOOL)[:, None]
    vis = vis & valid[:, None]
    sc_d = sc_dev.view(-1, P).float()
    err_sc = _rel(sc_d[vis], sc_ref[vis])
    done = valid & (start % dsa.KPOOL == dsa.KPOOL - 1)  # rows whose own pool completed in this step
    j = (start // dsa.KPOOL).long()
    err_own = _rel(sc_d[done, j[done]], sc_ref[done, j[done]]) if bool(done.any()) else 0.0
    err_y = _rel(y_dev.view(y_dev.shape[0], -1).float()[valid], y_ref[valid])
    return max(err_sc, err_own, err_y)


def dsa_front_positions(B: int, C: int, seed: int, kind: str) -> tuple[list[int], list[int]]:
    """(positions of the B - 1 valid rows, indices of the rows whose pk is "as prefill left it") of a dsa_front_vs_torch
    case (round 14): kind "long": long contexts (>= 2600: every row selects the top 512 of > 650 pools) at every pool
    phase; "edge": a fresh slot (pos 0-2), the first pool (pos 3), exactly 512 / 513 visible pools (pos 2047 / 2051),
    the last position (C - 1), the first decode after a prefill chunk ending pool-aligned (pos 4096) and mid-pool (pos
    4099: completes the pool prefill left holding a stale token); B 16 adds < 512 visible pools (pos 1200), two more
    prefill-state rows (pos 4098, 6145) and long rows; "c2048" (C = 2048, the static visible-only path): pos 0-2, 3,
    1203, 2046, 2047 (512 visible), a prefill-state row at 2044, a row below 2048."""
    nv = B - 1
    if kind == "long":
        pos = []
        for i in range(nv):
            p = 2600 + (i * 1999 + 37 * seed) % (C - 2608)
            pos.append(p - p % 4 + i % 4)
        return pos, []
    if kind == "edge" and B >= 16:
        pos = [seed % 3, 3, 1200, 2047, 2051, C - 1, 4096, 4099, 4098, 6145]
        prefill = [6, 7, 8, 9]
    elif kind == "edge":  # seven rows: < 512 visible pools at P > 512 is the B 16 case's (pos 1200)
        pos = [seed % 3, 3, 2047, 2051, C - 1, 4096, 4099]
        prefill = [5, 6]
    elif kind == "c2048":
        pos = [seed % 3, 3, 1203, 2046, 2047, 2044]
        prefill = [5]
    else:
        raise ValueError(kind)
    pos, prefill = pos[:nv], [i for i in prefill if i < nv]
    i = len(pos)
    while len(pos) < nv:
        p = (2100 + (i * 1009 + 13 * seed) % (C - 2208)) if C > 4096 else (4 + (i * 389 + seed) % (C - 8))
        pos.append(p - p % 4 + i % 4)
        i += 1
    return pos, prefill


def dsa_front_inputs(B: int, S: int, cmax: int, C: int, seed: int, kind: str, w):
    """Host inputs of a dsa_front_vs_torch case (round 14), the `dsa_case_inputs` contract: x [B, 1, 4096] bf16, caches
    {lat, ik, ig [S, cmax, .] bf16, pk [S, cmax/4, 128] fp32} with stale random data everywhere, slots / start / n_valid
    int32 [B] (B - 1 valid rows in slots 1..B-1, the last row padded: slot 0, pos 0, n_valid 0), at the positions of
    `dsa_front_positions`. pk holds garbage (x50) except each valid row's complete pools before the step; a
    prefill-state row's pk[slot, :C/4] is `pool_keys` over the whole bucket instead (what a prefill chunk ending at pos
    leaves: complete pools final, the open and future pools from stale tokens). Designed exact ties (kind "long", rows
    0 and 1 when they see > 600 pools): DSA_FRONT_TIES - 1 low-scoring complete pools get a copy of the pooled key at
    rank ~508 of the CPU scores (`dsa.project` on the CPU shard `w`), so DSA_FRONT_TIES equal scores straddle the
    512-th. Returns (x, caches, slots, start, n_valid, info)."""
    import torch

    from merlin.serving.glm5_flash.neuron.ops import dsa

    g = torch.Generator().manual_seed(seed)
    c = dsa.new_cache(S, cmax, pooled=True)
    for k in ("lat", "ik", "ig"):
        c[k] = (torch.randn(c[k].shape, generator=g) * (2.0 if k == "ig" else 1.0)).to(torch.bfloat16)
    nv = B - 1
    pos, prefill = dsa_front_positions(B, C, seed, kind)
    slots = list(range(1, nv + 1)) + [0]
    start = pos + [0]
    nval = [1] * nv + [0]
    P4 = cmax // dsa.KPOOL
    ape = w["idx_ape"]
    c["pk"] = (torch.randn(S, P4, dsa.IDX_DIM, generator=g) * 50.0).to(dsa.pk_dtype())  # plan 6: cache dtype
    for i, (s, p) in enumerate(zip(slots[:nv], pos)):
        if i in prefill:
            c["pk"][s, :C // dsa.KPOOL] = dsa.pool_keys(c["ik"][s:s + 1, :C], c["ig"][s:s + 1, :C], ape)[0]
        elif p // dsa.KPOOL:
            nc = p // dsa.KPOOL
            c["pk"][s, :nc] = dsa.pool_keys(c["ik"][s:s + 1, :nc * 4], c["ig"][s:s + 1, :nc * 4], ape)[0]
    x = _normed_rows(B, dsa.HIDDEN, seed + 1).view(B, 1, dsa.HIDDEN)
    ties = []
    if kind == "long":
        _, _, q_idx, _, _, wts = dsa.project(x.view(B, -1), w)
        for i in (0, 1):
            s, nc = slots[i], pos[i] // dsa.KPOOL  # complete pools before the step (the own pool is rewritten)
            if nc <= 600:
                continue
            sc = dsa.scores(q_idx[i:i + 1].view(1, 1, dsa.IDX_HEADS, dsa.IDX_DIM),
                            wts[i:i + 1].view(1, 1, dsa.IDX_HEADS), c["pk"][s:s + 1, :nc])[0, 0]
            order = torch.argsort(sc, descending=True, stable=True)
            src = int(order[dsa.TOPK_POOLS - 5])
            dst = order[-(DSA_FRONT_TIES - 1):].tolist()
            c["pk"][s, dst] = c["pk"][s, src].clone()
            ties.append((i, src, sorted(dst)))
    i32 = lambda v: torch.tensor(v, dtype=torch.int32)  # noqa: E731
    info = dict(pos=pos, prefill_rows=prefill, ties=ties)
    return x, c, i32(slots), i32(start), i32(nval), info


def near_tie_gap(sc, start, n_valid) -> float:
    """The near-tie guard of dsa_front_vs_torch (round 14), on one block's scores [B, P] only: the smallest
    min |s - kth| over the visible s != kth, relative to the row's max |score|, over the valid rows that select the top
    512 (> 512 visible pools); exact ties (s == kth) do not count. inf when no row selects."""
    import torch

    from merlin.serving.glm5_flash.neuron.ops import dsa

    sc = sc.float().view(sc.shape[0], -1)
    gap = float("inf")
    for b in range(sc.shape[0]):
        nvis = (int(start[b]) + 1) // dsa.KPOOL
        if int(n_valid[b]) <= 0 or nvis <= dsa.TOPK_POOLS:
            continue
        v = sc[b, :nvis]
        kth = torch.sort(v, descending=True).values[dsa.TOPK_POOLS - 1]
        other = v[v != kth]
        if other.numel():
            gap = min(gap, float((other - kth).abs().min() / v.abs().max().clamp_min(1e-30)))
    return gap


def _dsa_torch_region(x, w, lat, ik, ig, pk, slots, start, n_valid, C):
    """Round 14: the torch DSA decode block (`dsa_forward(..., front="torch")`: torch scores, `select_pools`,
    `compact_pools`, `decode_kernel_args`, then round 8's attention kernel), the compiled numerical reference of the NKI
    front (`_dsa_region`, the production default); outputs as `_dsa_region`."""
    from merlin.serving.glm5_flash.neuron.ops import dsa

    out = dsa.dsa_forward(x, w, lat, ik, ig, slots, start, n_valid, C, debug=True, pk=pk, front="torch")
    return out["y"].contiguous(), out["scores"].contiguous(), out["poolsel"].to(x.dtype).contiguous()


def dsa_front_check(start, n_valid, nki, ref) -> tuple[float, dict]:
    """Score of the NKI front block's (y, scores, poolsel, caches) against the compiled torch block's on the same
    inputs (round 14): y rel over the valid rows / DSA_FRONT_Y_LIMIT; inf if any row of either block's y is not finite,
    the selected pool sets of a valid row differ, a cache (lat, ik, ig, pk) is not bitwise equal, or the NKI selection
    is not the exact rule (`select_pools`) on its own scores. Each of nki / ref: (y [B, 4096], scores [B, P], poolsel
    [B, P], {cache name: post-step cache}). Returns (score, detail)."""
    import torch

    from merlin.serving.glm5_flash.neuron.ops import dsa

    (y_n, sc_n, sel_n, c_n), (y_t, sc_t, sel_t, c_t) = nki, ref
    valid = n_valid > 0
    B = y_n.shape[0]
    sel_n, sel_t = sel_n.view(B, -1) > 0, sel_t.view(B, -1) > 0
    sc_n, sc_t = sc_n.float().view(B, -1), sc_t.float().view(B, -1)
    exact = dsa.select_pools(sc_n.view(B, 1, -1), start.view(B, 1))[:, 0]
    P = sc_n.shape[-1]
    vis = (torch.arange(P)[None, :] < ((start + 1) // dsa.KPOOL)[:, None]) & valid[:, None]
    d = dict(finite=bool(y_n.isfinite().all()) and bool(y_t.isfinite().all()),
             sets_equal=bool(torch.equal(sel_n[valid], sel_t[valid])),
             rows_differing=int((sel_n != sel_t).any(-1)[valid].sum()),
             exact=bool(torch.equal(exact[valid], sel_n[valid])),
             caches_equal={k: bits_equal(c_n[k], c_t[k]) for k in c_t},
             y=_rel(y_n.view(B, -1)[valid], y_t.view(B, -1)[valid]),
             max_dscore=float((sc_n - sc_t)[vis].abs().max() / sc_t[vis].abs().max().clamp_min(1e-30))
             if bool(vis.any()) else 0.0,
             n_sel=sel_n.sum(-1).tolist())
    if not (d["finite"] and d["sets_equal"] and d["exact"] and all(d["caches_equal"].values())):
        return float("inf"), d
    return d["y"] / DSA_FRONT_Y_LIMIT, d


def dsa_front_qidx_probe(x, w, slots, start, n_valid, pk_post, sc_dev) -> dict:
    """Probe diagnostic of dsa_front_vs_torch (round 14; logged, no verdict): is the compiled torch block's device score
    closer to the CPU fp32 score built from an fp32 q_idx (the F.linear product kept fp32) or from the bf16-rounded
    q_idx (the source's rounding)? Both on the step's post-write pooled keys read back from the device, over the
    visible pools of the valid rows. Returns {rel_fp32_qidx, rel_bf16_qidx}."""
    import torch
    import torch.nn.functional as F

    from merlin.serving.glm5_flash.neuron.ops import dsa
    from merlin.serving.glm5_flash.neuron.ops.common import lin

    B = x.shape[0]
    x2 = x.view(B, -1)
    q_resid = dsa._rms(lin(x2, w["q_a"]), w["q_a_norm"])
    q32 = F.linear(q_resid.float(), w["idx_wq"].float()).view(B, 1, dsa.IDX_HEADS, dsa.IDX_DIM)
    q16 = q32.to(torch.bfloat16).float()
    wts = (F.linear(x2.float(), w["idx_wp"].float()) * (dsa.IDX_HEADS ** -0.5)).view(B, 1, dsa.IDX_HEADS)
    sc_dev = sc_dev.float().view(B, -1)
    P = sc_dev.shape[-1]
    pkc = dsa.read_ctx(pk_post, slots, P)
    valid = n_valid > 0
    vis = (torch.arange(P)[None, :] < ((start + 1) // dsa.KPOOL)[:, None]) & valid[:, None]
    if not bool(vis.any()):
        return dict(rel_fp32_qidx=0.0, rel_bf16_qidx=0.0)
    out = {}
    for name, q in (("rel_fp32_qidx", q32), ("rel_bf16_qidx", q16)):
        s = dsa.scores(q, wts, pkc)[:, 0]
        out[name] = _rel(sc_dev[vis], s[vis])
    return out


def dsa_prefill_inputs(T: int, S: int, cmax: int, start: int, n_valid: int, seed: int):
    """Host inputs of a DSA prefill self-test step (plan 6): x [1, T, 4096] bf16 (normed rows), bf16 caches lat / ik /
    ig [S, cmax, .] with random contents (the prefix below `start` and stale data beyond), the pooled-key cache pk
    holding garbage (prefill recomputes and stores every pool of [:C]), slot 1, start / n_valid int32 [1]."""
    import torch

    from merlin.serving.glm5_flash.neuron.ops import dsa

    g = torch.Generator().manual_seed(seed)
    c = dsa.new_cache(S, cmax, pooled=True)
    for k in ("lat", "ik", "ig"):
        c[k] = (torch.randn(c[k].shape, generator=g) * (2.0 if k == "ig" else 1.0)).to(torch.bfloat16)
    c["pk"] = (torch.randn(c["pk"].shape, generator=g) * 50.0).to(dsa.pk_dtype())  # plan 6: cache dtype
    x = _normed_rows(T, dsa.HIDDEN, seed + 1).view(1, T, dsa.HIDDEN)
    i32 = lambda v: torch.tensor(v, dtype=torch.int32)  # noqa: E731
    return x, c, i32([1]), i32([start]), i32([n_valid])


def dsa_prefill_rows(n_valid: int, n: int = DSA_PREFILL_ROWS) -> list[int]:
    """Sampled valid rows of the prefill reference: the first, the last and n evenly spread (every pool phase)."""
    step = max(1, n_valid // n)
    return sorted({0, n_valid - 1, *range(step // 2 + 1, n_valid, step)})


def dsa_prefill_check(x, c, slots, start, n_valid, C: int, y_dev, sc_dev, sel_dev, w_cpu, rows) -> float:
    """Compare a device DSA prefill step (y [1, T, 4096], scores [1, T, C/4], pool selection) with the CPU fp32
    reference on the sampled rows: inf if the device's selection is not the exact top-512 rule on its own scores (any
    valid row) or y is not finite (any row); else the max rel err of the scores (visible pools) and of y. The reference
    writes the chunk's latent / indexer keys for every row (fp32), recomputes the pooled keys over [:C], and for the
    sampled rows the scores and the retained dense masked attention (`dsa.mla_attention`) over the device's
    selection, then o_proj."""
    import torch
    import torch.nn.functional as F

    from merlin.serving.glm5_flash.neuron.ops import dsa
    from merlin.serving.glm5_flash.neuron.ops.common import Fp8W, lin

    T = x.shape[1]
    nv = int(n_valid[0])
    pos = start[:, None] + torch.arange(T, dtype=torch.int32)[None, :]
    sel = sel_dev.view(1, T, -1) > 0
    sc_dev = sc_dev.view(1, T, -1).float()
    exact = dsa.select_pools(sc_dev, pos)
    if not torch.equal(exact[:, :nv], sel[:, :nv]):
        return float("inf")
    if not bool(y_dev.isfinite().all()):
        return float("inf")
    f32 = torch.float32
    w32 = {k: (v if isinstance(v, Fp8W) else v.to(f32)) for k, v in w_cpu.items()}
    x2 = x.reshape(T, -1).to(f32)
    latent = dsa._rms(lin(x2, w32["kv_a"]), w32["kv_a_norm"])
    kg = F.linear(x2, w32["idx_kg"])
    ik = dsa._layer_norm(kg[:, :dsa.IDX_DIM], w32["idx_kn_w"], w32["idx_kn_b"])
    ig = kg[:, dsa.IDX_DIM:]
    cc = {k: c[k].to(f32) for k in ("lat", "ik", "ig")}
    for k, v in (("lat", latent), ("ik", ik), ("ig", ig)):
        dsa.cache_write(cc[k], slots, start, n_valid, v.view(1, T, -1))
    pk = dsa.pool_keys(dsa.read_ctx(cc["ik"], slots, C), dsa.read_ctx(cc["ig"], slots, C), w32["idx_ape"])
    r = torch.tensor(rows, dtype=torch.long)
    q, _, q_idx, _, _, wts = dsa.project(x2[r], w32)
    n = len(rows)
    sc = dsa.scores(q_idx.view(1, n, dsa.IDX_HEADS, dsa.IDX_DIM), wts.view(1, n, dsa.IDX_HEADS), pk)[0]
    vis = torch.arange(sc.shape[-1])[None, :] < ((pos[0, r] + 1) // dsa.KPOOL)[:, None]
    err_sc = _rel(sc_dev[0, r][vis], sc[vis]) if bool(vis.any()) else 0.0
    tmask = dsa.token_mask(sel[:, r], pos[:, r], C)
    o = dsa.mla_attention(q.view(1, n, -1, dsa.QK_DIM), w32, dsa.read_ctx(cc["lat"], slots, C), tmask)
    y_ref = lin(o.reshape(n, -1), w32["o"])
    err_y = _rel(y_dev.view(T, -1).float()[r], y_ref)
    return max(err_sc, err_y)


def mhc_case_inputs(N: int, seed: int):
    """Decode-like mHC inputs: streams [N, 4, 4096] bf16 (four distinct scales of a shared row + noise, like the
    residual streams) and a block output y [N, 4096] fp32 (round 13: the production dtype, the fp32 sum of the
    cross-rank partials; full fp32 values)."""
    import torch

    g = torch.Generator().manual_seed(seed)
    base = torch.randn(N, 1, 4096, generator=g)
    streams = base * torch.tensor([1.0, 0.7, -0.4, 1.3]).view(1, 4, 1) + 0.1 * torch.randn(N, 4, 4096, generator=g)
    return streams.to(torch.bfloat16), 0.3 * torch.randn(N, 4096, generator=g)


def _mhc_region(streams, y, w):
    """The fused decode mHC path as one region: hc_pre (N <= 16 rows, bf16 mix: the fused kernel) and hc_post on its
    coefficients with the fp32 block output y (round 13: as the engine feeds it). Outputs are made contiguous (post /
    comb are views of the kernel's coefficient output)."""
    from merlin.serving.glm5_flash.neuron.ops import mhc

    col, post, comb = mhc.hc_pre(streams, w, mix_dtype="bf16")
    out = mhc.hc_post(y, streams, post, comb)
    return col.contiguous(), post.contiguous(), comb.contiguous(), out.contiguous()


def mhc_check(streams, y, w_cpu, outs) -> float:
    """rel err of a device (collapsed, post, comb, hc_post output) against the fp32 reference (`reference.ops`)."""
    from merlin.serving.glm5_flash.reference import ops as R

    col, post, comb, out = outs
    s32 = streams.float()
    pre_r, post_r, comb_r = R.hc_weights(s32, w_cpu["fn"].float(), w_cpu["base"], w_cpu["scale"], eps_norm=1e-5,
                                         hc_eps=1e-6, iters=20)
    col_r = R.hc_collapse(s32, pre_r)
    out_r = R.hc_expand(y.float(), s32, post_r, comb_r)
    return max(_rel(col, col_r), _rel(post, post_r), _rel(comb, comb_r), _rel(out, out_r))


def kda_case_inputs(T: int, Hl: int, seed: int, norm_w=None):
    """Host inputs of a KDA prefill self-test case: x [T, 4096] bf16 (normed rows, the layer's input_layernorm), a
    non-zero incoming conv [3, 3C] bf16 and ssm [Hl, 128, 128] fp32."""
    import torch

    g = torch.Generator().manual_seed(seed)
    x = _normed_rows(T, 4096, seed, norm_w)
    conv = (torch.randn(3, 3 * Hl * 128, generator=g) * 0.5).to(torch.bfloat16)
    ssm = torch.randn(Hl, 128, 128, generator=g) * 0.05
    return x, conv, ssm


def _kda_region(x, w, conv, ssm, n_valid):
    """The production KDA prefill (`kda.kda_prefill` default: the NKI kernel) as one region; outputs contiguous."""
    from merlin.serving.glm5_flash.neuron.ops import kda

    out, conv2, ssm2 = kda.kda_prefill(x, w, conv, ssm, n_valid)
    return out.contiguous(), conv2.contiguous(), ssm2.contiguous()


def kda_check(x, w_cpu, conv, ssm, nv: int, out_dev, conv_dev, ssm_dev) -> float:
    """rel err of a device KDA prefill (partial, new conv, new ssm) against today's torch prefill math in fp32 on the
    same shard (`kda.kda_prefill_reference`); inf if any device output (padded rows included) is not finite."""
    import torch

    from merlin.serving.glm5_flash.neuron.ops import kda

    if not all(bool(t.isfinite().all()) for t in (out_dev, conv_dev, ssm_dev)):
        return float("inf")
    out_r, conv_r, ssm_r = kda.kda_prefill_reference(x, w_cpu, conv, ssm, torch.tensor(nv, dtype=torch.int32))
    return max(_rel(out_dev[:nv], out_r[:nv]), _rel(ssm_dev, ssm_r), _rel(conv_dev, conv_r))


def kda_vs_torch_inputs(T: int, Hl: int, seed: int, norm_w=None):
    """Host inputs of a kda_vs_torch case (round 10): `kda_case_inputs` with the in-projection input rows scaled by
    KDA_VS_TORCH_SCALE (bf16), so that a bf16-rounded gate product moves the new state far beyond its limit."""
    import torch

    x, conv, ssm = kda_case_inputs(T, Hl, seed, norm_w)
    return (x.float() * KDA_VS_TORCH_SCALE).to(torch.bfloat16), conv, ssm


def _kda_torch_region(x, w, conv, ssm, n_valid):
    """Round 10: the torch KDA prefill block (`kda.kda_prefill(..., impl="torch")`) as one region, the compiled
    numerical reference of the NKI block; outputs contiguous."""
    from merlin.serving.glm5_flash.neuron.ops import kda

    out, conv2, ssm2 = kda.kda_prefill(x, w, conv, ssm, n_valid, impl="torch")
    return out.contiguous(), conv2.contiguous(), ssm2.contiguous()


def kda_vs_torch_check(nv: int, nki, ref) -> tuple[float, dict]:
    """Score of the NKI block's (partial, new conv, new ssm) against the compiled torch block's on the same inputs:
    max(ssm rel / 1e-4, partial rel over the valid rows / 1.5e-3) (KDA_VS_TORCH_LIMITS); inf if the conv states are not
    bitwise equal or any output of either block (padded rows included) is not finite. Returns (score, detail)."""
    import torch

    (out_n, conv_n, ssm_n), (out_t, conv_t, ssm_t) = nki, ref
    finite = all(bool(t.isfinite().all()) for t in (out_n, conv_n, ssm_n, out_t, conv_t, ssm_t))
    d = dict(ssm=_rel(ssm_n, ssm_t), out=_rel(out_n[:nv], out_t[:nv]), conv_equal=bool(torch.equal(conv_n, conv_t)),
             finite=finite)
    if not (finite and d["conv_equal"]):
        return float("inf"), d
    lim = KDA_VS_TORCH_LIMITS
    return max(d["ssm"] / lim["ssm"], d["out"] / lim["out"]), d


def kda_decode_vs_torch_inputs(B: int, Hl: int, S: int, seed: int, norm_w=None):
    """Host inputs of a kda_decode_vs_torch case (round 11): x [B, 4096] bf16 (normed rows, the layer's
    input_layernorm, x KDA_DEC_SCALE), fresh pools conv [S, 3, 3C] bf16 and ssm [S, Hl, 128, 128] fp32 with every slot
    non-zero, and B distinct slots int32 (a seeded permutation of 1..S-1; B <= S - 1)."""
    import torch

    assert 0 < B < S, (B, S)
    g = torch.Generator().manual_seed(seed)
    x = (_normed_rows(B, 4096, seed, norm_w).float() * KDA_DEC_SCALE).to(torch.bfloat16)
    conv_pool = (torch.randn(S, 3, 3 * Hl * 128, generator=g) * 0.5).to(torch.bfloat16)
    ssm_pool = torch.randn(S, Hl, 128, 128, generator=g) * 0.05
    slots = (torch.randperm(S - 1, generator=g)[:B] + 1).to(torch.int32)
    return x, conv_pool, ssm_pool, slots


def _kda_decode_region(x, w, conv_pool, ssm_pool, slots):
    """The production KDA decode (`kda.kda_decode` default; round 17: the fused kernel from x, which reads the slots
    from the pools) and the engine's pool writes, as one region; round 17: + the kernel's own yin (`with_yin`: the new
    conv state's last tap and the kernel's b | f_a | g_a output). Outputs contiguous."""
    from merlin.serving.glm5_flash.neuron.ops import kda

    out, conv2, ssm2, yin = kda.kda_decode(x, w, conv_pool, ssm_pool, slots, with_yin=True)
    conv_pool[slots] = conv2
    ssm_pool[slots] = ssm2
    return out.contiguous(), conv2.contiguous(), ssm2.contiguous(), yin.contiguous()


def _kda_decode_in_place_region(x, w, conv_pool, ssm_pool, slots):
    """Plan 20: the engine's KDA decode (`kda.kda_decode_in_place`: the fused kernel stores the new state into the
    pools itself, hidden from torch) as one region, + yin. CONTRACT: the pools are not read after the kernel in this
    region; the caller reads them afterwards. Outputs contiguous: (partial, yin)."""
    from merlin.serving.glm5_flash.neuron.ops import kda

    out, yin = kda.kda_decode_in_place(x, w, conv_pool, ssm_pool, slots, with_yin=True)
    return out.contiguous(), yin.contiguous()


def _kda_pair_region(x, w, conv_pool, ssm_pool, slots, slots_out):
    """gpu-mtp plan 4: the MTP verify's KDA pair kernel (`kda.kda_decode_in_place_pair`) as one region -> partial."""
    from merlin.serving.glm5_flash.neuron.ops import kda

    return kda.kda_decode_in_place_pair(x, w, conv_pool, ssm_pool, slots, slots_out).contiguous()


def _kda_chain_region(x, w, conv_pool, ssm_pool, slots, slots_out, n: int = 4):
    """c8-mtp plan 1: the MTP verify's KDA chain kernel (`kda.kda_decode_in_place_chain`, n rows per request) as one
    region -> partial."""
    from merlin.serving.glm5_flash.neuron.ops import kda

    return kda.kda_decode_in_place_chain(x, w, conv_pool, ssm_pool, slots, slots_out, n).contiguous()


def kda_in_place_check(ip_out, copy_out, ip_pools, copy_pools, pools0, slots, tol=None) -> dict:
    """Plan 20: the in-place region's partial / yin and the whole pools after it (every slot) against the copy region's
    (plan 9: kernel outputs + `pool[slots] = new`), bit for bit; the slots outside the batch unchanged. -> detail with
    `ok`. tol (plan 8 stage B, `kda.DECODE_IN_PLACE_TOL`: the in-place kernel's recurrence runs with the TensorE
    operand roles swapped): {"ssm": rel, "partial": rel} bounds for the batch slots' state and the partial instead of
    bitwise; yin, the conv pool and the untouched slots stay bitwise."""
    S = pools0[0].shape[0]
    rest = [s for s in range(S) if s not in set(slots.tolist())]
    d = dict(partial=bits_equal(ip_out[0], copy_out[0]), yin=bits_equal(ip_out[1], copy_out[3]),
             conv_pool=bits_equal(ip_pools[0], copy_pools[0]), ssm_pool=bits_equal(ip_pools[1], copy_pools[1]),
             untouched=bits_equal(ip_pools[0][rest], pools0[0][rest])
             and bits_equal(ip_pools[1][rest], pools0[1][rest]))
    if tol is None:
        d["ok"] = all(d.values())
        return d
    idx = slots.long()
    ssm_rel = _rel_err(ip_pools[1][idx].float(), copy_pools[1][idx].float())
    part_rel = _rel_err(ip_out[0].float(), copy_out[0].float())
    finite = bool(ip_out[0].float().isfinite().all()) and bool(ip_pools[1][idx].isfinite().all())
    d.update(ssm_rel=ssm_rel, partial_rel=part_rel, finite=finite, tol=dict(tol))
    d["ok"] = (d["yin"] and d["conv_pool"] and d["untouched"] and finite and ssm_rel <= tol["ssm"]
               and part_rel <= tol["partial"])
    return d


def _rel_err(a, b) -> float:
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def _kda_decode_torch_region(x, yin, w, conv_pool, ssm_pool, slots):
    """Round 17: the reference of the fused kernel: the compiled torch decode block (impl "torch": gathers
    `pool[slots]`; compiled, it keeps the gate products fp32) run from the kernel's yin (`kda.kda_decode_from_yin`) and
    the same pool writes, plus the compiled torch in-projection GEMM of x (round 11's production form, `fusion_barrier
    (F.linear(x, w_in))`) for the in-projection check. Outputs contiguous: (partial, new conv, new ssm, yin_ref)."""
    import torch.nn.functional as F

    from merlin.serving.glm5_flash.neuron.ops import kda

    yin_ref = kda.fusion_barrier(F.linear(x, w["w_in"]))
    out, conv2, ssm2 = kda.kda_decode_from_yin(yin, w, conv_pool, ssm_pool, slots)
    conv_pool[slots] = conv2
    ssm_pool[slots] = ssm2
    return out.contiguous(), conv2.contiguous(), ssm2.contiguous(), yin_ref.contiguous()


def bf16_ulp(t):
    """One bf16 ulp at |t| (fp32 tensor): 2^(floor(log2 |t|) - 7), the smallest normal's below 2^-126."""
    import torch

    v = t.abs().float().clamp_min(2.0 ** -126)
    return torch.exp2(torch.floor(torch.log2(v)) - 7)


def inproj_check(yin, yin_ref, x, w_in) -> dict:
    """Round 17: the fused kernel's yin [B, W] bf16 against the compiled torch GEMM `F.linear(x, w_in)` (bf16):
    per element |a - b| <= KDA_DEC_INPROJ["ulps"] bf16 ulps of max(|a|, |b|) + KDA_DEC_INPROJ["cancel"] x sum_k
    |x_k w_k| (the fp32 accumulation order of a sum that cancels near zero can move it by more than its own ulp; the
    allowance is > 2000x the largest such excess seen on CPU (7.4e-9) and ~1000x below a wrong weight row), and rel <=
    KDA_DEC_INPROJ["rel"]. x, w_in: the CPU inputs / shard. -> {ok, rel, max_ulps, max_excess, n_diff}."""
    import torch
    import torch.nn.functional as F

    a, b = yin.float(), yin_ref.float()
    if a.shape != b.shape or not (bool(a.isfinite().all()) and bool(b.isfinite().all())):
        return dict(ok=False, rel=float("inf"), max_ulps=float("inf"), max_excess=float("inf"), n_diff=-1)
    lim = KDA_DEC_INPROJ
    d = (a - b).abs()
    u = bf16_ulp(torch.maximum(a.abs(), b.abs()))
    absum = F.linear(x.float().abs(), w_in.float().abs())
    excess = (d - lim["ulps"] * u).clamp_min(0.0) / absum.clamp_min(1e-30)
    out = dict(rel=_rel(a, b), max_ulps=float((d / u).max()), max_excess=float(excess.max()), n_diff=int((d > 0).sum()))
    out["ok"] = out["rel"] <= lim["rel"] and out["max_excess"] <= lim["cancel"]
    return out


def kda_decode_vs_torch_check(nki, ref, inproj: dict | None = None) -> tuple[float, dict]:
    """Score of the production decode region's (partial, new conv, new ssm[, yin]) against the torch decode region's
    on the same inputs: max(ssm rel / 1e-4, partial rel / 1.5e-3) (KDA_DEC_LIMITS); inf if the conv states are not
    bitwise equal, any output of either region is not finite, or (round 17) the in-projection check `inproj` failed.
    Round 17: the partial is compared at the reference's own output precision: if every value of the reference
    partial is a bf16 value (the compiler rounded its GEMM output), the production partial is rounded to bf16 first
    (`ref_partial_bf16` in the detail). Every row is a real row (distinct slots). Returns (score, detail)."""
    import torch

    (out_n, conv_n, ssm_n), (out_t, conv_t, ssm_t) = nki[:3], ref[:3]
    finite = all(bool(t.isfinite().all()) for t in (out_n, conv_n, ssm_n, out_t, conv_t, ssm_t))
    ref16 = bool(finite and bits_equal(out_t.float(), out_t.float().to(torch.bfloat16).float()))
    cmp = out_n.float().to(torch.bfloat16).float() if ref16 else out_n
    d = dict(ssm=_rel(ssm_n, ssm_t), out=_rel(cmp, out_t), conv_equal=bool(torch.equal(conv_n, conv_t)),
             finite=finite, ref_partial_bf16=ref16)
    if inproj is not None:
        d["inproj"] = inproj
    if not (finite and d["conv_equal"]) or (inproj is not None and not inproj["ok"]):
        return float("inf"), d
    lim = KDA_DEC_LIMITS
    return max(d["ssm"] / lim["ssm"], d["out"] / lim["out"]), d


def _mhc_norm_region(streams, y, y3, w_a, nw_a, w_b, nw_b):
    """Round 17: the production decode mHC block boundary as one region: `mhc.hc_pre_norm` (block a: weights w_a,
    norm weight nw_a) and `mhc.hc_post_pre_norm` (block a's hc_post with the fp32 y, then block b's hc_pre + norm);
    round 19: + block b's `mhc.hc_post_cf` with the fp32 y3 (the engine's third decode mHC kernel). At these sizes the
    `mhc.DECODE_IMPL` kernels (round 19: fused20). Outputs contiguous: (h_a, coef_a, streams2, h_b, coef_b, streams3)."""
    from merlin.serving.glm5_flash.neuron.ops import mhc

    h, cf = mhc.hc_pre_norm(streams, w_a, nw_a, MHC_NORM_EPS, mix_dtype="bf16")
    s2, h2, cf2 = mhc.hc_post_pre_norm(y, streams, cf, w_b, nw_b, MHC_NORM_EPS, mix_dtype="bf16")
    s3 = mhc.hc_post_cf(y3, s2, cf2)
    return h.contiguous(), cf.contiguous(), s2.contiguous(), h2.contiguous(), cf2.contiguous(), s3.contiguous()


def _mhc_norm_torch_region(streams, y, y3, cf, s2, cf2, w_a, nw_a, w_b, nw_b):
    """The independent device path the production kernels are checked against (round 19: on the production region's
    own intermediate inputs, so each kernel is compared on the same inputs): the round-4 hc_pre kernel ->
    `common.rms_norm` on the streams (h, coefficients of block a), the round-4 hc_post kernel on the production
    coefficients cf (streams2), the round-4 hc_pre kernel -> `common.rms_norm` on the production streams2 (h, coefficients
    of block b), the round-4 hc_post kernel on cf2 with y3 (streams3). Outputs as `_mhc_norm_region` (the round-4
    kernels' coefficient tensors [2, N, 24])."""
    from merlin.serving.glm5_flash.neuron.ops import common, mhc

    col, coef = mhc.hc_pre_fused_coef(streams, w_a)
    h = common.rms_norm(col, nw_a, MHC_NORM_EPS)
    s2_t = mhc.hc_post_fused(y, streams, *mhc.coef_post_comb(cf))
    col2, coef2 = mhc.hc_pre_fused_coef(s2, w_b)
    h2 = common.rms_norm(col2, nw_b, MHC_NORM_EPS)
    s3_t = mhc.hc_post_fused(y3, s2, *mhc.coef_post_comb(cf2))
    return h.contiguous(), coef.contiguous(), s2_t.contiguous(), h2.contiguous(), coef2.contiguous(), s3_t.contiguous()


def mhc_coef_diff(cf, ref) -> float:
    """Round 19: max over the coefficients of |cf - ref| / max(|ref|, 1e-2) (copy 0 of each [P, N, 24] tensor)."""
    a, b = cf[0].double(), ref[0].double()
    return float(((a - b).abs() / b.abs().clamp_min(1e-2)).max())


def mhc_norm_check(streams, y, y3, wc_a, nw_a, wc_b, nw_b, fused, ref, coef2_fp32: bool = False) -> tuple[float, dict]:
    """The production block-boundary outputs (h, coef, streams2, h2, coef2, streams3) against the independent device path
    `ref` (same tuple, `_mhc_norm_torch_region`) and the fp32 reference (`reference.ops`; wc_*: the CPU mHC weight sets,
    nw_*: the norm weights). Round 19 (the projection's fp32 summation order differs from round 4's kernel, so the
    coefficients are no longer bitwise round 4's): inf if an output is not finite, a coefficient tensor is not the same
    on every partition / program bit for bit, a stream element differs bit for bit from the round-4 hc_post kernel on
    the production coefficients (streams2, streams3), a coefficient differs from the round-4 kernel's on the same
    streams by more than MHC_COEF_LIMIT x max(|c|, 1e-2), or h / h2 is farther than MHC_NORM_H_LIMIT from the compiled
    torch norm; else the max rel err against the fp32 reference (h, post, comb, streams2, h2, post2, comb2, streams3),
    which passes at <= TOL. Returns (value, detail).
    coef2_fp32 (the latency layout's boundary kernel, l64_mhc): cf2 is checked against the fp32 coefficients
    (`reference.ops.hc_weights`) of the production streams2 instead of round 4's (mhc_coef_diff's measure): within
    MHC_COEF_FP32_LIMIT and no farther than the round-4 kernel's coefficients on the same streams (glm5-trn2: CPU
    simulator 6e-7..1.2e-6 vs round 4's 1e-3..2.4e-3; a 1e-4 fault in the kernel's coefficients: 2.3e-4)."""
    from merlin.serving.glm5_flash.reference import ops as R

    h, cf, s2, h2, cf2, s3 = fused
    h_t, cf_t, s2_t, h2_t, cf2_t, s3_t = ref
    finite = all(bool(t.float().isfinite().all()) for t in fused)
    c2v = mhc_coef_diff(cf2, cf2_t)
    if coef2_fp32:
        import torch

        kw2 = dict(eps_norm=MHC_NORM_EPS, hc_eps=1e-6, iters=20)
        p2, q2, m2 = R.hc_weights(s2.float(), wc_b["fn"].float(), wc_b["base"], wc_b["scale"], **kw2)
        f32c = torch.cat([p2, q2, m2.reshape(m2.shape[0], -1)], dim=-1).unsqueeze(0)  # [1, N, 24]
        d_new, d_r4 = mhc_coef_diff(cf2, f32c), mhc_coef_diff(cf2_t, f32c)
        c2v = 0.0 if d_new <= min(d_r4, MHC_COEF_FP32_LIMIT) else float("inf")
    d = dict(finite=finite, coef_vs_round4=max(mhc_coef_diff(cf, cf_t), c2v),
             programs_equal=all(bits_equal(c[0], c[i]) for c in (cf, cf2) for i in range(1, c.shape[0])),
             streams_bitwise=bits_equal(s2, s2_t) and bits_equal(s3, s3_t), h_vs_torch=_rel(h.float(), h_t.float()),
             h2_vs_torch=_rel(h2.float(), h2_t.float()),
             h_max_ulps=float(((h.float() - h_t.float()).abs() / bf16_ulp(h_t.float())).max()),
             h2_max_ulps=float(((h2.float() - h2_t.float()).abs() / bf16_ulp(h2_t.float())).max()))
    d["coef_bitwise"] = d["coef_vs_round4"] == 0.0  # logged (round 17: required; round 19: within MHC_COEF_LIMIT)
    if coef2_fp32:
        d.update(coef2_vs_fp32=d_new, coef2_round4_vs_fp32=d_r4, coef2_vs_round4=mhc_coef_diff(cf2, cf2_t))
    s32 = streams.float()
    kw = dict(eps_norm=MHC_NORM_EPS, hc_eps=1e-6, iters=20)
    pre_r, post_r, comb_r = R.hc_weights(s32, wc_a["fn"].float(), wc_a["base"], wc_a["scale"], **kw)
    h_r = R.rms_norm(R.hc_collapse(s32, pre_r), nw_a.float(), MHC_NORM_EPS)
    s2_r = R.hc_expand(y.float(), s32, post_r, comb_r)
    pre2_r, post2_r, comb2_r = R.hc_weights(s2_r, wc_b["fn"].float(), wc_b["base"], wc_b["scale"], **kw)
    h2_r = R.rms_norm(R.hc_collapse(s2_r, pre2_r), nw_b.float(), MHC_NORM_EPS)
    s3_r = R.hc_expand(y3.float(), s2_r, post2_r, comb2_r)
    c0, c2 = cf[0].float(), cf2[0].float()
    N = h.shape[0]
    errs = dict(h=_rel(h.float(), h_r), post=_rel(c0[:, 4:8], post_r), comb=_rel(c0[:, 8:].reshape(N, 4, 4), comb_r),
                streams=_rel(s2.float(), s2_r), h2=_rel(h2.float(), h2_r), post2=_rel(c2[:, 4:8], post2_r),
                comb2=_rel(c2[:, 8:].reshape(N, 4, 4), comb2_r), streams3=_rel(s3.float(), s3_r))
    d["vs_fp32"] = errs
    if not (finite and d["coef_vs_round4"] <= MHC_COEF_LIMIT and d["programs_equal"] and d["streams_bitwise"]
            and d["h_vs_torch"] <= MHC_NORM_H_LIMIT and d["h2_vs_torch"] <= MHC_NORM_H_LIMIT):
        return float("inf"), d
    return max(errs.values()), d


def device_cases(eng, rank: int, world: int, log, compile_fn=None) -> list[Case]:
    """The six tests (18 cases) on this rank's Engine (weights on device) with CPU fp32 references from the checkpoint
    shard.
    Round 9: + kda_prefill (2 cases, after them; KDA_TESTS). Round 10: + kda_vs_torch (2 cases, after kda_prefill).
    Round 11: + kda_decode_vs_torch (2 cases, after kda_vs_torch). Round 13: the MoE router cases run the production
    slot mapping on device (`_moe_router_region`) and check it against the table bit for bit; the mHC cases feed
    hc_post an fp32 y. `rank` is the EP rank within the replica (the placement table's).
    compile_fn: how a region is compiled (default `runtime.compile`; CPU tests pass the identity)."""
    from merlin.serving.glm5_flash.neuron.ops import dsa, kda, mhc, moe
    from merlin.serving.glm5_flash.neuron.ops import moe_placement as PL
    from merlin.serving.glm5_flash.reference.weights import Checkpoint

    if compile_fn is None:
        from merlin.serving.glm5_flash.neuron import runtime as rt

        compile_fn = rt.compile

    cfg = eng.cfg
    assert cfg.is_moe(LAYER) and cfg.is_dsa(LAYER) and LAYER in eng.w, LAYER
    ck = Checkpoint(cfg.model_dir)
    t0 = time.time()
    wd_ffn, wd_attn = eng.w[LAYER]["ffn"], eng.w[LAYER]["attn"]
    # CPU copy of exactly this rank's FFN shard, in the engine's form: its expert encoding (EngineConfig.expert_scales;
    # the MoE references emulate the bytes and scales the device holds, so a per-channel engine (C128) is checked
    # against its re-encoded weights, not the checkpoint's block scales: glm-8k1k-c128 j6) and the decode copy slots
    # only if it has them
    scales = eng.ecfg.expert_scales
    w_ffn = moe.shard_ffn(ck, LAYER, rank, world, cfg, scales=scales, decode_copies=moe.owner_on(wd_ffn))
    w_attn = dsa.shard_dsa(ck, LAYER, eng.tp_rank, eng.tp)
    norm_w = ck.get(f"layers.{LAYER}.post_attention_layernorm.weight")
    log(f"self-test reference shards loaded in {time.time() - t0:.1f} s (expert scales {scales})")
    dev = eng.dev
    # the MoE references emulate the reference shard's encoding (`moe_reference`, `moe_prefill_reference`: block scales
    # or per-channel, `moe.is_pc`): a reference in another encoding than the device shard's is a setup error (38), not
    # a ~4e-2 rel err charged to the kernel (glm-8k1k-c128 j6: per-channel device shard, block reference)
    if moe.is_pc(w_ffn) != moe.is_pc(wd_ffn):
        raise ValueError(f"self-test reference shard per-channel {moe.is_pc(w_ffn)} (expert scales {scales!r}) but "
                         f"the engine's layer-{LAYER} shard per-channel {moe.is_pc(wd_ffn)}")
    EL = w_ffn["w_gu"].shape[0]
    table_ids = PL.experts(LAYER, rank)  # round 13: this rank's 9 experts of the placement table (table order)
    assert EL == PL.EXPERTS_PER_RANK and w_ffn["slot_ids"].tolist() == [float(e) for e in table_ids], (EL, rank)
    moe_fn = compile_fn(_moe_region)
    moe_router_fn = compile_fn(_moe_router_region)  # round 13: the production slot mapping + the kernel
    route_fn = compile_fn(_moe_route_region)  # i15 plan 21: the decode routing kernel (moe_m64_router)
    fused_fn = compile_fn(_moe_fused_region)  # plan 4: the production 12-slot routed path (moe_m32/m64_router)
    fused_pad_fn = compile_fn(_moe_fused_pad_region)  # glm-agentx-uc-c32 plan 34: its padded control (moe_m96_native)
    moe_pad_fn = compile_fn(_moe_pad_region)  # plan 34: the routed kernel's padded control (shards without copies)
    local = getattr(eng.ecfg, "moe_local", "") or ""  # plan 38: the profile's item-local decode MoE ("" off)
    if local:  # its parent, the M <= 128 body (moe_m<M>_local's reference)
        fused_parent_fn, moe_parent_fn = compile_fn(_moe_fused_parent_region), compile_fn(_moe_parent_region)
    cases = []

    def moe_local_case(M: int):
        """glm-agentx-uc-c32 plan 38: the served routed path at M rows (64 < M <= 128) with the profile's item-local
        decode kernel (`moe.DECODE_LOCAL`, which must be the engine config's form) against the M <= 128 body on the
        same rows and routing (`moe_local_check`: bitwise for form "a"), and against the fp32 reference. A shard with
        the decode copies: the fused path (the routing kernel's owner form, `route_keep` rows invalid), the reference
        on the routing kernel's own owned affinities; else the routed kernel on the layer router's affinities."""
        def fn():
            if moe.DECODE_LOCAL != local:  # the served dispatch is not the profile's form: fail closed
                log(f"selftest moe M={M} item-local: served moe.DECODE_LOCAL {moe.DECODE_LOCAL!r} != the engine "
                    f"config's moe_local {local!r}")
                return float("inf")
            x = _normed_rows(M, moe.HIDDEN, seed=7000 + M, norm_w=norm_w)
            if moe.owner_on(wd_ffn) and moe.ROUTE_KERNEL and "gate_kpx" in wd_ffn:
                keep = route_keep(M).to(dev)
                y_loc = fused_fn(x.to(dev), keep, wd_ffn).cpu()
                y_par = fused_parent_fn(x.to(dev), keep, wd_ffn).cpu()
                aff = [o.cpu() for o in route_fn(x.to(dev), keep, wd_ffn)][6]  # the kernel's owned 12-slot weights
                ref, path = moe_reference(x, stack_slot_weights(w_ffn), aff), "fused 12-slot routed path"
            else:
                wts, ids = moe.router(x, w_ffn)
                aff = PL.python_affinities(wts, ids, LAYER, rank)
                y_loc = moe_fn(x.to(dev), aff.to(dev), wd_ffn).cpu()
                y_par = moe_parent_fn(x.to(dev), aff.to(dev), wd_ffn).cpu()
                ref, path = moe_reference(x, w_ffn, aff), "routed kernel"
            score, info = moe_local_check(y_loc, y_par, ref, local)
            n_items = int(moe.row_items(aff, moe.item_rows(M))[4])
            log(f"selftest moe M={M} item-local form {local} vs the M <= 128 body ({path}, {n_items} work items): "
                f"bitwise {info['bitwise']}, max rel {info['maxrel_vs_parent']}, local vs fp32 "
                f"{info['rel_vs_fp32']:.3e}, parent vs fp32 {info['parent_rel_vs_fp32']:.3e}, line ok {info['ok']}")
            if not info["ok"]:
                r = (info["rows_differ"] or [0])[0]
                log(f"  rows differing {info['rows_differ']}; row {r} local {y_loc[r].flatten()[:8].tolist()}")
                log(f"  row {r} parent {y_par[r].flatten()[:8].tolist()}")
            return score

        return fn

    def moe_native_case(M: int):
        """glm-agentx-uc-c32 plan 34: the served routed path at M rows (64 < M < 128) natively against plan 11's padded
        control (the same rows padded to 128 with validity 0), bitwise on every row, and against the fp32 reference.
        A shard with the decode copies (the decode-only replica's): the fused path (the routing kernel's owner form +
        the routed kernel on the 13-row stack, `route_keep` rows invalid), the reference on the routing kernel's own
        owned affinities; else the routed kernel on the layer router's affinities."""
        def fn():
            x = _normed_rows(M, moe.HIDDEN, seed=5000 + M, norm_w=norm_w)
            if moe.owner_on(wd_ffn) and moe.ROUTE_KERNEL and "gate_kpx" in wd_ffn:
                keep = route_keep(M).to(dev)
                y_nat = fused_fn(x.to(dev), keep, wd_ffn).cpu()
                y_pad = fused_pad_fn(x.to(dev), keep, wd_ffn).cpu()
                aff = [o.cpu() for o in route_fn(x.to(dev), keep, wd_ffn)][6]  # the kernel's owned 12-slot weights
                ref, path = moe_reference(x, stack_slot_weights(w_ffn), aff), "fused 12-slot routed path"
            else:
                wts, ids = moe.router(x, w_ffn)
                aff = PL.python_affinities(wts, ids, LAYER, rank)
                y_nat = moe_fn(x.to(dev), aff.to(dev), wd_ffn).cpu()
                y_pad = moe_pad_fn(x.to(dev), aff.to(dev), wd_ffn).cpu()
                ref, path = moe_reference(x, w_ffn, aff), "routed kernel"
            score, info = moe_native_check(y_nat, y_pad, ref)
            n_items = int(moe.row_items(aff, moe.item_rows(M))[4])
            log(f"selftest moe M={M} native vs padded to {moe.PAD_ROWS} rows ({path}, {n_items} work items): bitwise "
                f"{info['bitwise']}, native vs fp32 {info['rel_vs_fp32']:.3e}, padded vs fp32 "
                f"{info['pad_rel_vs_fp32']:.3e}")
            if not info["bitwise"]:
                r = (info["rows_differ"] or [0])[0]
                log(f"  rows differing {info['rows_differ']}; row {r} native {y_nat[r].flatten()[:8].tolist()}")
                log(f"  row {r} padded {y_pad[r].flatten()[:8].tolist()}")
            return score

        return fn

    def moe_case(M: int, routing: str):
        def fn():
            x = _normed_rows(M, moe.HIDDEN, seed=1000 + M, norm_w=norm_w)
            exact = None
            if routing == "router":
                wts, ids = moe.router(x, w_ffn)  # the layer's real router (fp32, + bias, x2.5) on CPU
                aff = PL.python_affinities(wts, ids, LAYER, rank)  # independent plain-Python mapping from the table
                y, aff_dev = moe_router_fn(x.to(dev), wts.to(dev), ids.to(dev), wd_ffn)
                y, aff_dev = y.cpu().float(), aff_dev.cpu()
                exact = bits_equal(aff_dev, aff)  # the device's mapping must be the table's, bit for bit
                err = _rel(y, moe_reference(x, w_ffn, aff)) if exact else float("inf")
                own_on = moe.owner_on(wd_ffn)  # plan 4: the route kernel's owner-stage form at M 32 and 64
                if (M == moe.ACTIVE_MAX_M or own_on) and moe.ROUTE_KERNEL and "gate_kpx" in wd_ffn:  # i15 plan 21
                    outs = route_fn(x.to(dev), route_keep(M).to(dev), wd_ffn)
                    outs = [o.cpu() for o in outs]
                    rerr, info = route_case_check(x, w_ffn, outs)
                    if own_on:  # plan 4: owner flags bitwise vs the Python rule, exact cover, the fused routed path
                        oa = moe.owner_audit(outs, LAYER, rank, route_keep(M))
                        yf = fused_fn(x.to(dev), route_keep(M).to(dev), wd_ffn).cpu().float()
                        ferr = _rel(yf, moe_reference(x, stack_slot_weights(w_ffn), outs[6]))
                        log(f"selftest moe M={M} owner stage: flags bitwise {oa['flags_bitwise']}, own bitwise "
                            f"{oa['own_bitwise']}, exact cover {oa['exact_cover']}, moves per group {oa['moves']}, "
                            f"owned {oa['owned']}, max load {oa['max_load']}; fused 12-slot routed path vs fp32 "
                            f"{ferr:.3e}")
                        rerr = max(rerr, ferr) if oa["ok"] else float("inf")
                    a, v = info["audit"], info["vs_fp64"]
                    log(f"selftest moe M={M} route kernel: top-8 exact {a['top8_exact']} (ties at the 8th "
                        f"{a['ties_at_8th']}), tables bitwise {a['tables_bitwise']} {a['tables_bad']}, padded rows 0 "
                        f"{a['padded_zero']}, aff vs own scores {a['aff_rel']:.2e}, local scores bitwise "
                        f"{a['local_scores_bitwise']}; vs fp64: {v['kernel']['mismatch_rows']} rows differ (near ties "
                        f"{v['kernel']['near_ties']}, delta {v['delta']:.2e}); aff vs CPU router {rerr:.3e} on "
                        f"{info['rows_same_as_cpu']} rows")
                    err = max(err, rerr)
            else:
                if routing == "hot":
                    aff = hot_affinities(M, EL, seed=4000 + M + rank)
                else:
                    aff = all_active_affinities(M, EL, seed=2000 + M)
                y = moe_fn(x.to(dev), aff.to(dev), wd_ffn).cpu().float()
                err = _rel(y, moe_reference(x, w_ffn, aff))
            n_act = int((aff != 0).any(0).sum())
            n_items = int(moe.row_items(aff, moe.item_rows(M))[4])
            log(f"selftest moe M={M} {routing}: {n_act} of {EL} local experts active, {n_items} work items, "
                f"max {int((aff != 0).sum(0).max())} rows per expert"
                + ("" if exact is None else f"; table experts {table_ids}, device mapping equals the table: {exact}"))
            return err

        return fn

    for M in (32, 64):
        for routing in MOE_ROUTINGS:
            cases.append(Case(f"moe_m{M}_{routing}", f"moe_m{M}", moe_case(M, routing)))
    spec_m = eng.ecfg.dp * max(getattr(eng.ecfg, "spec_rows", (0,))) if getattr(eng.ecfg, "dp_spec", False) else 0
    if moe.ACTIVE_MAX_M >= 128 and spec_m > moe.BLOCK_MAX_M:  # gpu-mtp plan 4: the MTP verify width (M 128) under the
        # moe_m64 test's exit codes; c64-mtp plan 1: only when the profile's verify gathers more than 64 rows
        for routing in MOE_ROUTINGS:
            cases.append(Case(f"moe_m128_{routing}", "moe_m64", moe_case(128, routing)))
    # glm-agentx-uc-c32 plan 11: a verify width between M 64 and M 128 (the decode-only replica's 24-row bucket: M 96,
    # the M 128 kernel's generic windows), under the moe_m64 test's exit codes
    spec_ms = sorted({eng.ecfg.dp * B for B in eng.ecfg.spec_rows}) if getattr(eng.ecfg, "dp_spec", False) else []
    for M in (m for m in spec_ms if moe.BLOCK_MAX_M < m < moe.ACTIVE_MAX_M):
        for routing in MOE_ROUTINGS:
            cases.append(Case(f"moe_m{M}_{routing}", "moe_m64", moe_case(M, routing)))
        # plan 34: that width runs natively (ceil PSUM splits); bitwise its padded 128-row control, + the fp32 line
        cases.append(Case(f"moe_m{M}_native", "moe_m64", moe_native_case(M)))
    if local:  # plan 38: the item-local form at those widths and at M 128, against the M <= 128 body, + the fp32 line
        for M in sorted({m for m in spec_ms if moe.BLOCK_MAX_M < m < moe.ACTIVE_MAX_M} | {moe.ACTIVE_MAX_M}):
            cases.append(Case(f"moe_m{M}_local", "moe_m64", moe_local_case(M)))

    # the self-test's own host pools (never the engine's): at least 17 slots (B 16 cases + scratch), whatever the
    # profile's request slots (AgentX stage 0: 5); cmax: the retained per-slot DSA cases' cache length
    S, cmax = max(eng.ecfg.slots, DET_SLOTS + 1), eng.ecfg.cmax
    if getattr(eng.ecfg, "arena_tokens", 0):
        cmax = 9216  # (the retained per-slot DSA cases do not run with an arena; their geometry stays bounded)
    C = cmax

    dsa_fns = {}  # the compiled DSA region per B (the edge case reuses its test's region: same shapes, no retrace)

    def dsa_case(B: int, nv: int, edge: bool = False):
        def fn():
            import functools

            if edge:
                x, c, slots, start, n_valid = dsa_edge_inputs(B, S, cmax, C, 6000 + B, w_attn["idx_ape"])
            else:
                x, c, slots, start, n_valid = dsa_case_inputs(B, nv, S, cmax, C, 3000 + B, w_attn["idx_ape"])
            cd = {k: v.to(dev) for k, v in c.items()}
            if B not in dsa_fns:
                dsa_fns[B] = compile_fn(functools.partial(_dsa_region, C=C))
            f = dsa_fns[B]
            y, sc, sel = f(x.to(dev), wd_attn, cd["lat"], cd["ik"], cd["ig"], cd["pk"], slots.to(dev), start.to(dev),
                           n_valid.to(dev))
            y, sc, sel = y.cpu().float(), sc.cpu().float(), sel.cpu().float()
            del cd
            return dsa_check(x, c, slots, start, n_valid, C, y, sc, sel, w_attn)

        return fn

    arena = int(getattr(eng.ecfg, "arena_tokens", 0) or 0)  # AgentX stage 0: the retained per-slot DSA cases skipped
    # the prefill cases come from the served prefill step: the DSA prefill at the served chunk T (`dsa_prefill_cases`),
    # the M 32768 prefill MoE cases only when the step's FFN gathers more than one mapping piece (dp x T > 16384: the
    # 8192-row chunk; the latency layout's 4 x 4096 = 16384 is moe_prefill_m16384's M)
    T_pf = max(eng.ecfg.prefill_buckets)
    big = eng.ecfg.dp * T_pf > moe.PREFILL_MAX_M
    if not arena:
        cases.append(Case("dsa_b8", "dsa_b8", dsa_case(8, 7)))
        cases.append(Case("dsa_b8_edge", "dsa_b8", dsa_case(8, 7, edge=True)))
        cases.append(Case("dsa_b16", "dsa_b16", dsa_case(16, 16)))
        cases.append(Case("dsa_b16_edge", "dsa_b16", dsa_case(16, 15, edge=True)))

    w_hc = mhc.shard_hc(ck, LAYER)  # CPU copy of the layer's mHC weights (replicated: every rank holds the same)
    mhc_fn = compile_fn(_mhc_region)

    def mhc_case(N: int, which: str):
        def fn():
            streams, y = mhc_case_inputs(N, seed=5000 + 31 * N + (which == "ffn"))
            outs = mhc_fn(streams.to(dev), y.to(dev), eng.w[LAYER]["hc"][which])
            return mhc_check(streams, y, w_hc[which], [o.cpu().float() for o in outs])

        return fn

    for test, rows in MHC_ROWS.items():
        for N in rows:
            for which in ("attn", "ffn"):
                cases.append(Case(f"{test}_n{N}_{which}", test, mhc_case(N, which)))

    # round 9: the KDA prefill NKI kernel on a KDA layer (this rank's TP head shard), T 2048, non-zero state
    assert not cfg.is_dsa(KDA_LAYER) and KDA_LAYER in eng.w, KDA_LAYER
    w_kda = kda.shard_kda(ck, KDA_LAYER, eng.tp_rank, eng.tp)  # CPU copy of exactly this rank's shard
    in_norm = ck.get(f"layers.{KDA_LAYER}.input_layernorm.weight")
    wd_kda = eng.w[KDA_LAYER]["attn"]
    Hl = kda.heads_of(w_kda)
    kda_fn = compile_fn(_kda_region)  # both cases: the same shapes (one compile)

    def kda_case(nv: int):
        def fn():
            import torch

            x, conv, ssm = kda_case_inputs(KDA_T, Hl, seed=7000 + nv, norm_w=in_norm)
            n = torch.tensor(nv, dtype=torch.int32)
            out, conv2, ssm2 = kda_fn(x.to(dev), wd_kda, conv.to(dev), ssm.to(dev), n.to(dev))
            out, conv2, ssm2 = out.cpu().float(), conv2.cpu().float(), ssm2.cpu().float()
            return kda_check(x, w_kda, conv, ssm, nv, out, conv2, ssm2)

        return fn

    for name, nv in KDA_CASES.items():
        cases.append(Case(name, "kda_prefill", kda_case(nv)))

    # round 10: the NKI block (kda_fn, the region above) against the compiled torch block, same shard and inputs
    kda_torch_fn = compile_fn(_kda_torch_region)  # both cases: the same shapes (one compile)

    def kda_vs_torch_case(nv: int):
        def fn():
            import torch

            x, conv, ssm = kda_vs_torch_inputs(KDA_T, Hl, seed=7000 + nv, norm_w=in_norm)
            n = torch.tensor(nv, dtype=torch.int32)
            outs = []
            for f in (kda_fn, kda_torch_fn):  # the NKI block, then the torch block: fresh device copies of the inputs
                o = f(x.to(dev), wd_kda, conv.to(dev), ssm.to(dev), n.to(dev))
                outs.append([t.cpu().float() for t in o])
            score, d = kda_vs_torch_check(nv, *outs)
            log(f"selftest kda_vs_torch n_valid {nv} (input rows x{KDA_VS_TORCH_SCALE:g}): new ssm rel {d['ssm']:.3e} "
                f"(<= {KDA_VS_TORCH_LIMITS['ssm']:g}), partial rel {d['out']:.3e} (<= {KDA_VS_TORCH_LIMITS['out']:g}), "
                f"conv equal {d['conv_equal']}, finite {d['finite']}: score {score:.3e} (<= 1)")
            return score

        return fn

    for name, nv in KDA_VS_TORCH_CASES.items():
        cases.append(Case(name, "kda_vs_torch", kda_vs_torch_case(nv)))

    # round 11: the decode NKI region against the torch decode region, same shard, fresh test pools, distinct slots
    dec_fns = {}  # (region, B) -> compiled region (each region and B compiles once)

    def kda_decode_case(B: int):
        def fn():
            x, cp, sp, sl = kda_decode_vs_torch_inputs(B, Hl, S, seed=9000 + B, norm_w=in_norm)
            for region in (_kda_decode_region, _kda_decode_torch_region, _kda_decode_in_place_region):
                if (region, B) not in dec_fns:
                    dec_fns[(region, B)] = compile_fn(region)
            # the copy region (plan 9's form), then the torch block from its yin: fresh copies of the pools each (the
            # regions write them in place)
            cpc, spc = cp.to(dev, copy=True), sp.to(dev, copy=True)
            o = dec_fns[(_kda_decode_region, B)](x.to(dev), wd_kda, cpc, spc, sl.to(dev))
            nki = [t.cpu() for t in o]
            # plan 20: the engine's in-place region on fresh copies: bitwise the copy region (outputs, every slot)
            cpi, spi = cp.to(dev, copy=True), sp.to(dev, copy=True)
            oi = [t.cpu() for t in dec_fns[(_kda_decode_in_place_region, B)](x.to(dev), wd_kda, cpi, spi, sl.to(dev))]
            tol = kda.in_place_tol(B)  # issue 18: the opt-in bf16-recurrence kernel has its own bound
            ipd = kda_in_place_check(oi, nki, (cpi.cpu(), spi.cpu()), (cpc.cpu(), spc.cpu()), (cp, sp), sl, tol=tol)
            tol_txt = "" if tol is None else (
                f" (plan 8 stage B / issue 18, within {tol}: ssm rel {ipd['ssm_rel']:.3e}, partial rel "
                f"{ipd['partial_rel']:.3e}, finite {ipd['finite']})")
            log(f"selftest kda_decode_in_place B {B} (served kernel {kda.served_ip_kernel_name(B)}): partial {ipd['partial']}, yin {ipd['yin']}, conv pool "
                f"{ipd['conv_pool']}, ssm pool {ipd['ssm_pool']} bitwise the copy region's; untouched slots "
                f"{ipd['untouched']}{tol_txt}: ok {ipd['ok']}")
            r = dec_fns[(_kda_decode_torch_region, B)](x.to(dev), o[3], wd_kda, cp.to(dev, copy=True),
                                                       sp.to(dev, copy=True), sl.to(dev))
            ref = [t.cpu() for t in r]
            inproj = inproj_check(nki[3], ref[3], x, w_kda["w_in"])
            score, d = kda_decode_vs_torch_check([t.float() for t in nki[:3]], [t.float() for t in ref[:3]], inproj)
            if not ipd["ok"]:
                score = float("inf")  # plan 20: the in-place region differs from the copy region
            log(f"selftest kda_decode_vs_torch B {B} (input rows x{KDA_DEC_SCALE:g}, slots {sl.tolist()}; fused kernel "
                f"vs the compiled torch block from its yin): new ssm rel {d['ssm']:.3e} (<= {KDA_DEC_LIMITS['ssm']:g}), "
                f"partial rel {d['out']:.3e} (<= {KDA_DEC_LIMITS['out']:g}; reference partial bf16-valued "
                f"{d['ref_partial_bf16']}), conv equal {d['conv_equal']}, finite {d['finite']}; in-projection vs the "
                f"compiled GEMM: rel {inproj['rel']:.2e} (<= {KDA_DEC_INPROJ['rel']:g}), max {inproj['max_ulps']:.2f} "
                f"ulps, excess {inproj['max_excess']:.2e} of sum|x w| (<= {KDA_DEC_INPROJ['cancel']:.2e}), "
                f"{inproj['n_diff']} elements differ, ok {inproj['ok']}: score {score:.3e} (<= 1)")
            return score

        return fn

    for name, B in KDA_DEC_CASES.items():
        cases.append(Case(name, "kda_decode_vs_torch", kda_decode_case(B)))

    # round 14: the NKI DSA decode front (the production default, `_dsa_region`) against the compiled torch DSA decode
    # block (`_dsa_torch_region`) on layer 3, this rank's shard, fresh device copies of the same host caches
    front_fns = {}  # (front, B, C) -> compiled region

    def front_region(front: str, B: int, C: int):
        import functools

        key = (front, B, C)
        if key not in front_fns:
            if front == "nki" and C == cmax and B in dsa_fns:
                front_fns[key] = dsa_fns[B]  # the dsa_b8 / dsa_b16 region: the same production path and shapes
            else:
                region = _dsa_region if front == "nki" else _dsa_torch_region
                front_fns[key] = compile_fn(functools.partial(region, C=C))
        return front_fns[key]

    def run_front(front: str, C: int, x, c, slots, start, n_valid):
        B = x.shape[0]
        cd = {k: v.to(dev, copy=True) for k, v in c.items()}  # the regions write the caches in place
        y, sc, sel = front_region(front, B, C)(x.to(dev), wd_attn, cd["lat"], cd["ik"], cd["ig"], cd["pk"],
                                               slots.to(dev), start.to(dev), n_valid.to(dev))
        out = (y.cpu().float(), sc.cpu().float(), sel.cpu().float(), {k: v.cpu() for k, v in cd.items()})
        del cd
        return out

    def dsa_front_case(name: str, B: int, kind: str):
        def fn():
            C = 2048 if kind == "c2048" else cmax
            for attempt in range(DSA_FRONT_RESEEDS + 1):  # seeds are rank-independent
                seed = 12000 + 1000 * attempt + 10 * B + ("long", "edge", "c2048").index(kind)
                x, c, slots, start, n_valid, info = dsa_front_inputs(B, S, cmax, C, seed, kind, w_attn)
                ref = run_front("torch", C, x, c, slots, start, n_valid)
                gap = near_tie_gap(ref[1], start, n_valid)  # the torch block's scores only, never the NKI outputs
                if gap >= DSA_FRONT_TIE_GAP:
                    break
                log(f"selftest {name}: near tie in the torch block's scores (gap {gap:.2e} < {DSA_FRONT_TIE_GAP:g} of "
                    f"the row max) at seed {seed}: re-seed ({attempt + 1} of {DSA_FRONT_RESEEDS})")
            nki = run_front("nki", C, x, c, slots, start, n_valid)
            score, d = dsa_front_check(start, n_valid, nki, ref)
            probe = dsa_front_qidx_probe(x, w_attn, slots, start, n_valid, ref[3]["pk"], ref[1])
            log(f"selftest {name} (B {B}, C {C}, seed {seed}, pos {info['pos']}, prefill-state rows "
                f"{info['prefill_rows']}, designed ties {[(r, s) for r, s, _ in info['ties']]}): sets equal "
                f"{d['sets_equal']} ({d['rows_differing']} rows differ), exact on its own scores {d['exact']}, caches "
                f"equal {d['caches_equal']}, finite {d['finite']}, y rel {d['y']:.3e} (<= {DSA_FRONT_Y_LIMIT:g}), "
                f"selected {d['n_sel']}; probe (no verdict): max |dscore| {d['max_dscore']:.2e} of the max, smallest "
                f"boundary gap {gap:.2e}, torch scores vs CPU fp32 q_idx {probe['rel_fp32_qidx']:.2e} / bf16 q_idx "
                f"{probe['rel_bf16_qidx']:.2e}: score {score:.3e} (<= 1)")
            return score

        return fn

    for name, (B, kind) in DSA_FRONT_CASES.items() if not arena else ():
        cases.append(Case(name, "dsa_front_vs_torch", dsa_front_case(name, B, kind)))

    # round 17: the fused mHC block-boundary kernels against the compiled torch composition (layer 3's weights)
    hcd = eng.w[LAYER]["hc"]
    mn_fns = {}  # (region, N) -> compiled region

    def mhc_norm_case(N: int, which: str):
        def fn():
            a, b = ("attn", "ffn") if which == "attn" else ("ffn", "attn")
            na, nb = ("in_norm", "post_norm") if which == "attn" else ("post_norm", "in_norm")
            streams, y = mhc_case_inputs(N, seed=17000 + 31 * N + (which == "ffn"))
            _, y3 = mhc_case_inputs(N, seed=19000 + 31 * N + (which == "ffn"))  # round 19: block b's hc_post input
            for region in (_mhc_norm_region, _mhc_norm_torch_region):
                if (region, N) not in mn_fns:
                    mn_fns[(region, N)] = compile_fn(region)
            sd, yd, y3d = streams.to(dev), y.to(dev), y3.to(dev)
            o = mn_fns[(_mhc_norm_region, N)](sd, yd, y3d, hcd[a], hcd[na], hcd[b], hcd[nb])
            o_t = mn_fns[(_mhc_norm_torch_region, N)](sd, yd, y3d, o[1], o[2], o[4], hcd[a], hcd[na], hcd[b], hcd[nb])
            outs = [[t.cpu() for t in o], [t.cpu() for t in o_t]]
            val, d = mhc_norm_check(streams, y, y3, w_hc[a], w_hc[na], w_hc[b], w_hc[nb], *outs)
            log(f"selftest mhc_norm_vs_torch N {N} {which} (blocks {a} -> {b}): coef vs round 4 {d['coef_vs_round4']:.2e} "
                f"(<= {MHC_COEF_LIMIT:g}; bitwise {d['coef_bitwise']}; programs / partitions equal "
                f"{d['programs_equal']}), streams bitwise {d['streams_bitwise']}, h vs the compiled "
                f"torch norm rel {d['h_vs_torch']:.2e} / {d['h2_vs_torch']:.2e} (<= {MHC_NORM_H_LIMIT:g}; max ulps "
                f"{d['h_max_ulps']:.1f} / {d['h2_max_ulps']:.1f}), finite {d['finite']}; vs fp32 "
                + ", ".join(f"{k} {v:.2e}" for k, v in d["vs_fp32"].items()) + f": {val:.3e} (<= {TOL:g})")
            return val

        return fn

    for N in MHC_NORM_ROWS:
        for which in ("attn", "ffn"):
            cases.append(Case(f"mhc_norm_vs_torch_n{N}_{which}", "mhc_norm_vs_torch", mhc_norm_case(N, which)))
    if getattr(eng.ecfg, "pd_decode", False):  # plan 11: the decode-only replica's per-rank verify rows (B / tp: 3, 4)
        for N in sorted({B // eng.ecfg.tp for B in eng.ecfg.spec_rows} - set(MHC_NORM_ROWS)):
            for which in ("attn", "ffn"):
                cases.append(Case(f"mhc_norm_vs_torch_n{N}_{which}", "mhc_norm_vs_torch", mhc_norm_case(N, which)))
    # round 16: the prefill FP8 MoE kernel on device (layer 3, this rank's table experts) at M 4096 and the engine's
    # M 16384 (one region per M), from a routing through the production slot mapping, onto a shared partial; sparse
    # fp32 reference on sampled routed rows
    moe_p_fn = compile_fn(_moe_prefill_region)

    def moe_prefill_case(test: str, routing: str):
        def fn():
            import torch

            t0 = time.monotonic()
            M = MOE_PREFILL_M[test]
            x = _normed_rows(M, moe.HIDDEN, seed=13000 + M, norm_w=norm_w)
            g = torch.Generator().manual_seed(13100 + M + rank)
            sh = torch.randn(M, moe.HIDDEN, generator=g) * 0.05
            copy_slot = "pf_slot_ids" in w_ffn  # plan 14: the 10 prefill slots, rows split among holders
            if routing == "router":
                wts, ids = moe.router(x, w_ffn)  # the layer's real router (fp32, + bias, x2.5) on CPU
            else:
                if copy_slot:  # plan 14: an uncopied table expert on every row (all M rows here) + this rank's
                    #   copy on every row (split among its holders: this rank computes its part)
                    hold = PL.holders(LAYER)
                    hot = next((e for i in range(EL) for e in [table_ids[(rank + i) % EL]] if len(hold[e]) == 1),
                               table_ids[rank % EL])
                    wts, ids = prefill_hot_routing(M, hot, seed=13200 + M + rank, also=PL.copy_expert(LAYER, rank))
                else:
                    wts, ids = prefill_hot_routing(M, table_ids[rank % EL], seed=13200 + M + rank)
            if copy_slot:  # independent plain-Python mapping from the decode table + the copy table
                aff = PL.python_prefill_affinities(wts, ids, LAYER, rank)
            else:
                aff = PL.python_affinities(wts, ids, LAYER, rank)  # independent plain-Python mapping from the table
            # plan 4: the in-place kernel consumes its sh, so the region gets its own copy (sh is the reference's)
            y, aff_dev = moe_p_fn(x.to(dev), wts.to(dev), ids.to(dev), sh.to(dev, copy=True), wd_ffn)
            y, aff_dev = y.cpu().float(), aff_dev.cpu()  # (the device outputs are released here)
            exact = bits_equal(aff_dev, aff)  # the device's mapping must be the table's, bit for bit
            unrouted = (aff == 0).all(1)
            sh_kept = bits_equal(y[unrouted], sh[unrouted])  # unrouted rows: the shared partial, bit for bit
            finite = bool(y.isfinite().all())
            rows = prefill_reference_rows(aff)
            threads = torch.get_num_threads()
            torch.set_num_threads(min(threads, MOE_PREFILL_THREADS))
            try:
                ref = moe_prefill_reference(x, moe.prefill_weights(w_ffn) if copy_slot else w_ffn, aff, sh, rows)
            finally:
                torch.set_num_threads(threads)
            err = _rel(y[rows] - sh[rows], ref - sh[rows]) if exact and sh_kept and finite else float("inf")
            load = (aff != 0).sum(0)
            n_act = int((load > 0).sum())
            tiles = int(((load + 127) // 128).sum())
            log(f"selftest {test}_{routing} M={M}: {n_act} of {aff.shape[1]} local slots active, {tiles} tiles of 128 rows, "
                f"max {int(load.max())} rows per expert, FP8 bytes streamed {n_act * 25_165_824} ({n_act} x 25.2 MB); "
                f"device mapping equals the table: {exact}; unrouted rows ({int(unrouted.sum())}) equal sh bit for "
                f"bit: {sh_kept}; finite {finite}; {len(rows)} reference rows, routed rel err {err:.3e}, "
                f"{time.monotonic() - t0:.1f} s")
            return err

        return fn

    # i15 plan 2: padded rows leave the MoE (the engine's `moe.keep_routing` on device) at the engine's M 16384
    moe_pk_fn = compile_fn(_moe_prefill_keep_region)

    def moe_prefill_pad_case(test: str):
        def fn():
            import torch

            t0 = time.monotonic()
            M = MOE_PREFILL_M[test]
            T = M // len(MOE_PREFILL_PAD_NS)
            x = _normed_rows(M, moe.HIDDEN, seed=13300 + M, norm_w=norm_w)
            g = torch.Generator().manual_seed(13400 + M + rank)
            sh = torch.randn(M, moe.HIDDEN, generator=g) * 0.05
            wts, ids = moe.router(x, w_ffn)  # the layer's real router on CPU
            valid = torch.cat([torch.arange(T) < n for n in MOE_PREFILL_PAD_NS])
            keep = valid.to(torch.float32).view(M, 1)
            wk = moe.keep_routing(wts, keep)
            if "pf_slot_ids" in w_ffn:
                aff = PL.python_prefill_affinities(wk, ids, LAYER, rank)
            else:
                aff = PL.python_affinities(wk, ids, LAYER, rank)
            xd, wd, idd = x.to(dev), wts.to(dev), ids.to(dev)
            y, aff_dev = moe_pk_fn(xd, wd, idd, keep.to(dev), sh.to(dev, copy=True), wd_ffn)
            y, aff_dev = y.cpu().float(), aff_dev.cpu()
            yu, _ = moe_pk_fn(xd, wd, idd, torch.ones(M, 1).to(dev), sh.to(dev, copy=True), wd_ffn)
            yu = yu.cpu().float()
            exact = bits_equal(aff_dev, aff)  # the masked mapping must be the table's of the masked routing
            pad_sh = bits_equal(y[~valid], sh[~valid])  # padded rows: no routed work, the shared partial bit for bit
            same = bits_equal(y[valid], yu[valid])  # valid rows: unchanged by the mask, bit for bit
            finite = bool(y.isfinite().all())
            rows = prefill_reference_rows(aff)
            threads = torch.get_num_threads()
            torch.set_num_threads(min(threads, MOE_PREFILL_THREADS))
            try:
                ref = moe_prefill_reference(x, moe.prefill_weights(w_ffn) if "pf_slot_ids" in w_ffn else w_ffn, aff,
                                            sh, rows)
            finally:
                torch.set_num_threads(threads)
            ok = exact and pad_sh and same and finite
            err = _rel(y[rows] - sh[rows], ref - sh[rows]) if ok else float("inf")
            log(f"selftest {MOE_PREFILL_PAD_CASE} M={M} valid rows per group {MOE_PREFILL_PAD_NS}: "
                f"{int((~valid).sum())} padded rows, masked mapping equals the table: {exact}; padded rows equal "
                f"sh bit for bit: {pad_sh}; valid rows equal the unmasked call bit for bit: {same}; finite {finite}; "
                f"{len(rows)} reference rows, routed rel err {err:.3e}, {time.monotonic() - t0:.1f} s")
            return err

        return fn

    # i15 plan 30: the BF16-partial kernel (`moe.PREFILL_BF16`; i15 plan 35: `moe_fp8_prefill_iprbh`, bitwise
    # `moe_fp8_prefill_iprb`: the routed sum added in place onto a bf16 shared
    # partial, one rounding per touch) at the engine's M 16384 on the layer's real router routing, against the fp32
    # kernel on the same inputs and the sparse fp32 reference
    def moe_prefill_bf16_case(test: str):
        def fn():
            import torch

            t0 = time.monotonic()
            M = MOE_PREFILL_M[test]
            x = _normed_rows(M, moe.HIDDEN, seed=13500 + M, norm_w=norm_w)
            g = torch.Generator().manual_seed(13600 + M + rank)
            shb = (torch.randn(M, moe.HIDDEN, generator=g) * 0.05).to(torch.bfloat16)
            sh = shb.float()  # the fp32 kernel's and the reference's shared partial: exactly bf16(sh)
            wts, ids = moe.router(x, w_ffn)  # the layer's real router on CPU
            copy_slot = "pf_slot_ids" in w_ffn
            if copy_slot:
                aff = PL.python_prefill_affinities(wts, ids, LAYER, rank)
            else:
                aff = PL.python_affinities(wts, ids, LAYER, rank)
            xd, wd, idd = x.to(dev), wts.to(dev), ids.to(dev)
            yb, aff_dev = moe_p_fn(xd, wd, idd, shb.to(dev, copy=True), wd_ffn)  # the bf16 twin (sh dtype)
            yb, aff_dev = yb.cpu(), aff_dev.cpu()
            y32, _ = moe_p_fn(xd, wd, idd, sh.to(dev, copy=True), wd_ffn)  # the fp32 kernel, same inputs
            y32 = y32.cpu()
            is_bf16 = yb.dtype == torch.bfloat16
            exact = bits_equal(aff_dev, aff)
            unrouted = (aff == 0).all(1)
            sh_kept = is_bf16 and bits_equal(yb[unrouted], shb[unrouted])  # unrouted rows: bf16(sh), bit for bit
            ybf = yb.float()
            finite = bool(ybf.isfinite().all())
            rows = prefill_reference_rows(aff)
            threads = torch.get_num_threads()
            torch.set_num_threads(min(threads, MOE_PREFILL_THREADS))
            try:
                ref = moe_prefill_reference(x, moe.prefill_weights(w_ffn) if copy_slot else w_ffn, aff, sh, rows)
            finally:
                torch.set_num_threads(threads)
            ok = exact and sh_kept and finite
            vs32 = _rel(ybf, y32) if ok else float("inf")
            err = _rel(ybf[rows], ref) if ok and vs32 <= MOE_PREFILL_BF16_LIMIT else float("inf")
            log(f"selftest {MOE_PREFILL_BF16_CASE} M={M}: output bf16 {is_bf16}; device mapping equals the table: "
                f"{exact}; unrouted rows ({int(unrouted.sum())}) equal bf16(sh) bit for bit: {sh_kept}; finite "
                f"{finite}; rel vs the fp32 kernel {vs32:.3e} (limit {MOE_PREFILL_BF16_LIMIT}); {len(rows)} reference "
                f"rows, rel err {err:.3e}, {time.monotonic() - t0:.1f} s")
            return err

        return fn

    # i15 plan 36: the prefill routing map kernel vs the torch mapping on device at the engine's M 16384
    def moe_prefill_map_case(test: str):
        def fn():
            t0 = time.monotonic()
            M = MOE_PREFILL_M[test]
            if not moe.map_kernel_ok(M, w_ffn):
                log(f"selftest {MOE_PREFILL_MAP_CASE} M={M}: not applicable (no prefill copy slot / M)")
                return 0.0
            f = compile_fn(_moe_prefill_map_region)
            x = _normed_rows(M, moe.HIDDEN, seed=13700 + M, norm_w=norm_w)
            hold = PL.holders(LAYER)
            hot = next((e for i in range(EL) for e in [table_ids[(rank + i) % EL]] if len(hold[e]) == 1),
                       table_ids[rank % EL])
            res = []
            for name, (wts, ids) in (("router", moe.router(x, w_ffn)),
                                     ("hot", prefill_hot_routing(M, hot, seed=13800 + M + rank,
                                                                 also=PL.copy_expert(LAYER, rank)))):
                outs = [t.cpu() for t in f(wts.to(dev), ids.to(dev), wd_ffn)]
                d = moe_prefill_map_compare(outs, PL.python_prefill_affinities(wts, ids, LAYER, rank))
                res.append(d["ok"])
                log(f"selftest {MOE_PREFILL_MAP_CASE} M={M} {name}: map kernel vs torch mapping bit for bit: aff "
                    f"{d['aff']}, tok {d['tok']}, trips {d['trips']}; aff equals the table: {d['aff_table']}; "
                    f"{d['tiles']} tiles")
            log(f"selftest {MOE_PREFILL_MAP_CASE}: {time.monotonic() - t0:.1f} s")
            return 0.0 if all(res) else float("inf")

        return fn

    # i15 plan 41: the served M 32768 (native: map kernel in two pieces + one routed kernel call) vs the split path
    def moe_prefill_m32_case(routing: str):
        def fn():
            import torch

            t0 = time.monotonic()
            M = MOE_PREFILL_SERVED_M
            name = f"moe_prefill_m32768_{routing}"
            if not moe.map_kernel_ok(M, w_ffn):
                log(f"selftest {name}: not applicable (no prefill copy slot / M)")
                return 0.0
            f_n, f_s = compile_fn(_moe_prefill_native_region), compile_fn(_moe_prefill_split_region)
            x = _normed_rows(M, moe.HIDDEN, seed=13900 + len(routing), norm_w=norm_w)
            g = torch.Generator().manual_seed(14000 + len(routing) + rank)
            sh = torch.randn(M, moe.HIDDEN, generator=g) * 0.05
            if routing == "router":
                wts, ids = moe.router(x, w_ffn)
            else:
                hold = PL.holders(LAYER)
                hot = next((e for i in range(EL) for e in [table_ids[(rank + i) % EL]] if len(hold[e]) == 1),
                           table_ids[rank % EL])
                wts, ids = prefill_hot_routing(M, hot, seed=14100 + rank, also=PL.copy_expert(LAYER, rank))
            aff = PL.python_prefill_affinities(wts, ids, LAYER, rank)
            xd, wd, idd = x.to(dev), wts.to(dev), ids.to(dev)
            y, aff_dev = f_n(xd, wd, idd, sh.to(dev, copy=True), wd_ffn)
            y, aff_dev = y.cpu().float(), aff_dev.cpu()
            ys = f_s(xd, wd, idd, sh.to(dev, copy=True), wd_ffn).cpu().float()
            exact = bits_equal(aff_dev, aff)
            split_eq = bits_equal(y, ys)  # every row: native == split, bit for bit
            unrouted = (aff == 0).all(1)
            sh_kept = bits_equal(y[unrouted], sh[unrouted])
            finite = bool(y.isfinite().all())
            rows = prefill_reference_rows(aff)
            threads = torch.get_num_threads()
            torch.set_num_threads(min(threads, MOE_PREFILL_THREADS))
            try:
                ref = moe_prefill_reference(x, moe.prefill_weights(w_ffn), aff, sh, rows)
            finally:
                torch.set_num_threads(threads)
            ok = exact and split_eq and sh_kept and finite
            err = _rel(y[rows] - sh[rows], ref - sh[rows]) if ok else float("inf")
            load = (aff != 0).sum(0)
            log(f"selftest {name} M={M}: {int((load > 0).sum())} of {aff.shape[1]} slots active, max "
                f"{int(load.max())} rows per slot; mapping equals the table: {exact}; native equals split (two M "
                f"16384 calls) bit for bit: {split_eq}; unrouted rows ({int(unrouted.sum())}) equal sh: {sh_kept}; "
                f"finite {finite}; {len(rows)} reference rows, routed rel err {err:.3e}, "
                f"{time.monotonic() - t0:.1f} s")
            return err

        return fn

    def moe_prefill_m32_map_case():
        t0 = time.monotonic()
        M = MOE_PREFILL_SERVED_M
        name = MOE_PREFILL_M32_CASES[2]
        if not moe.map_kernel_ok(M, w_ffn):
            log(f"selftest {name}: not applicable (no prefill copy slot / M)")
            return 0.0
        f = compile_fn(_moe_prefill_map_pieces_region)
        x = _normed_rows(M, moe.HIDDEN, seed=14200, norm_w=norm_w)
        hold = PL.holders(LAYER)
        hot = next((e for i in range(EL) for e in [table_ids[(rank + i) % EL]] if len(hold[e]) == 1),
                   table_ids[rank % EL])
        res = []
        for rname, (wts, ids) in (("router", moe.router(x, w_ffn)),
                                  ("hot", prefill_hot_routing(M, hot, seed=14300 + rank,
                                                              also=PL.copy_expert(LAYER, rank)))):
            o = [t.cpu() for t in f(wts.to(dev), ids.to(dev), wd_ffn)]
            tok_t, trips_t = moe.merge_piece_tiles(list(zip(o[4::2], o[5::2])), M, o[3].shape[1])
            d = moe_prefill_map_compare(o[:4] + [tok_t, trips_t], PL.python_prefill_affinities(wts, ids, LAYER, rank))
            res.append(d["ok"])
            log(f"selftest {name} M={M} {rname}: map kernel vs the torch mapping per piece, bit for bit: aff "
                f"{d['aff']}, tok {d['tok']}, trips {d['trips']}; aff equals the table: {d['aff_table']}; "
                f"{d['tiles']} tiles")
        log(f"selftest {name}: {time.monotonic() - t0:.1f} s")
        return 0.0 if all(res) else float("inf")

    for test in MOE_PREFILL_TESTS:
        for routing in MOE_PREFILL_ROUTINGS:
            cases.append(Case(f"{test}_{routing}", test, moe_prefill_case(test, routing)))
        if test == "moe_prefill_m16384":
            cases.append(Case(MOE_PREFILL_PAD_CASE, test, moe_prefill_pad_case(test)))
            cases.append(Case(MOE_PREFILL_BF16_CASE, test, moe_prefill_bf16_case(test)))  # i15 plan 30
            cases.append(Case(MOE_PREFILL_MAP_CASE, test, moe_prefill_map_case(test)))  # i15 plan 36
            if not arena and big:  # AgentX stage 0 (M 8192) and the latency layout (M 16384): no M 32768 case
                for routing, cname in zip(MOE_PREFILL_ROUTINGS, MOE_PREFILL_M32_CASES):  # i15 plan 41
                    cases.append(Case(cname, test, moe_prefill_m32_case(routing)))
                cases.append(Case(MOE_PREFILL_M32_CASES[2], test, moe_prefill_m32_map_case))

    # plan 6: the production DSA prefill (the NKI prefill attention) at the served chunk, largest buckets
    def dsa_prefill_case(name: str, C: int, start: int, nv: int):
        def fn():
            import functools

            from merlin.serving.glm5_flash.neuron.ops import dsa as D

            Cc = min(C, cmax)
            T = T_pf  # the served chunk
            x, c, slots, st, n_valid = dsa_prefill_inputs(T, S, cmax, start, nv, 18000 + Cc)
            cd = {k: v.to(dev) for k, v in c.items()}
            # plan 17: in a TP group (the inputs are the same on every rank of it) the engine's split front: this
            # rank's rows + the mask all-gather, as the prefill DSA region runs it
            from merlin.serving.glm5_flash.neuron.engine import engine as E

            own = eng._own_rows(T) if (E._GROUPS.get("tp") is not None and hasattr(eng, "_own_rows")) else None
            f = compile_fn(functools.partial(_dsa_region, C=Cc, mask_gather=None if own is None else E._tp_gather))
            y, sc, sel = f(x.to(dev), wd_attn, cd["lat"], cd["ik"], cd["ig"], cd["pk"], slots.to(dev), st.to(dev),
                           n_valid.to(dev), own_rows=own)
            y, sc, sel = y.cpu().float(), sc.cpu().float(), sel.cpu().float()
            del cd
            rows = dsa_prefill_rows(nv)
            err = dsa_prefill_check(x, c, slots, st, n_valid, Cc, y, sc, sel, w_attn, rows)
            log(f"selftest {name} (T {T}, start {start}, C {Cc}, cmax {cmax}, n_valid {nv}, attn "
                f"{'nki_prefill' if D.prefill_kernel_ok(T, Cc) else 'dense'}, start_max "
                f"{D.prefill_start_max(T, Cc, cmax)}, front split {own is not None}, {len(rows)} reference rows): "
                f"{err:.3e} (<= {TOL:g})")
            return err

        return fn

    for name, (C, start, nv) in (dsa_prefill_cases(eng.ecfg) if not arena else {}).items():
        cases.append(Case(name, "dsa_prefill", dsa_prefill_case(name, C, start, nv)))

    # gpu-mtp plan 4: the KDA pair kernel (MTP k = 1 verify) vs two sequential served in-place steps (PAIR_TESTS);
    # c8-mtp plan 1: the chain kernel of the engine's k (n = k + 1 rows per request) at its verify row buckets
    pair_fns = {}

    def kda_pair_case(B: int, n: int = 2):
        def fn():
            import torch

            # uc-c1 plan 4: a one-request chain (B == n, the solo verify's live block: kda_chain4_b4) is checked inside
            # a two-request rig (c8-mtp: the one-row reference needs >= 2 rows): the reference runs both requests,
            # the chain kernel request 0 only, and request 0 is compared
            Br = max(B, 2 * n)
            m = Br // n  # requests of the rig
            mu = B // n  # requests the chain kernel runs
            Sp = (n + 1) * m + 1
            x, cp, sp, _ = kda_decode_vs_torch_inputs(Br, Hl, Sp, seed=150 + eng.tp_rank + B + 7 * (n - 2),
                                                      norm_w=in_norm)
            # request i: input slot base, snapshots base + 1 .. base + n - 1 (rows 0 .. n - 2), the reference's working
            # slot base + n; the chain's last row stores into the input slot IN PLACE (the service's ring rotation)
            base = [1 + (n + 1) * i for i in range(m)]
            ins = base
            outs = [base[i] + 1 + r if r < n - 1 else base[i] for i in range(m) for r in range(n)]
            sl = torch.tensor([ins[b // n] for b in range(B)], dtype=torch.int32)
            so = torch.tensor(outs[:B], dtype=torch.int32)
            work = torch.tensor([base[i] + n for i in range(m)], dtype=torch.int32)
            region = _kda_pair_region if n == 2 else functools.partial(_kda_chain_region, n=n)
            for key, reg in ((("pair", B, n), region), (("one", m), _kda_decode_in_place_region)):
                if key not in pair_fns:
                    pair_fns[key] = compile_fn(reg)
            cc, sc = cp.to(dev, copy=True), sp.to(dev, copy=True)
            p_pair = pair_fns[("pair", B, n)](x[:B].contiguous().to(dev), wd_kda, cc, sc, sl.to(dev), so.to(dev)).cpu()
            cc, sc = cc.cpu(), sc.cpu()
            crh, srh = cp.clone(), sp.clone()
            crh[work.long()], srh[work.long()] = cp[torch.tensor(ins)], sp[torch.tensor(ins)]
            cr, sr = crh.to(dev), srh.to(dev)
            d = {}
            worst = 0.0
            exact = True
            for r in range(n):  # n sequential served one-row steps on the working slots, the state after each
                xr = x[r::n].contiguous().to(dev)
                pr = pair_fns[("one", m)](xr, wd_kda, cr, sr, work.to(dev))[0].cpu()[:mu]
                snap_c, snap_s = cr.cpu()[work.long()][:mu].clone(), sr.cpu()[work.long()][:mu].clone()
                o_r = torch.tensor(outs[:B][r::n]).long()
                d[f"part{r}"], d[f"ssm{r}"] = _rel(p_pair[r::n], pr), _rel(sc[o_r], snap_s)
                d[f"conv{r}"] = bits_equal(cc[o_r], snap_c)
                worst = max(worst, d[f"part{r}"], d[f"ssm{r}"])
                exact = exact and d[f"conv{r}"]
            d["in_place"] = sorted(set(outs[:B][n - 1::n])) == ins[:mu]
            rest = [s_ for s_ in range(Sp) if s_ not in set(outs[:B])]
            d["rest_kept"] = bits_equal(cc[rest], cp[rest]) and bits_equal(sc[rest], sp[rest])
            exact = exact and d["in_place"] and d["rest_kept"]
            score = worst / PAIR_LIMIT if exact and math.isfinite(worst) else float("inf")
            log(f"selftest kda_pair B {B} chain {n} (chain kernel, last row in place, vs {n} served in-place steps): "
                f"{d}: score {score:.3e} (<= 1)")
            return score

        return fn

    if getattr(eng.ecfg, "dp_spec", False):
        n = eng.ecfg.spec_n
        # uc-c1 plan 4: the solo verify runs the chain kernel on one block (n rows)
        for B in tuple(eng.ecfg.spec_rows) + ((n,) if getattr(eng.ecfg, "spec_solo_rows", 0) else ()):
            name = f"kda_pair_b{B}" if n == 2 else f"kda_chain{n}_b{B}"
            cases.append(Case(name, "kda_pair", kda_pair_case(B, n)))

    # AgentX stage 0: the token arena path (ARENA_TESTS)
    def arena_case(name: str, kind: str, C: int):
        def fn():
            import functools

            f = compile_fn(functools.partial(_arena_region, C=C, n=1 if kind == "prefill" else 4))
            return arena_case_run(name, kind, C, f, wd_attn, w_attn, dev, log, seed=31000 + C)

        return fn

    if arena:
        for name, (kind, C) in ARENA_CASES.items():
            cases.append(Case(name, "dsa_arena", arena_case(name, kind, C)))
        if getattr(eng.ecfg, "arena_cp", 1) > 1:  # AgentX stage 3a: the CP decode kernel (a case of dsa_arena)
            for B in (4,):  # (dsa.cp_decode runs the kernel per CP_DECODE_ROWS = 4 rows at every verify bucket)
                cases.append(Case(f"dsa_cp_lse_b{B}", "dsa_arena",
                                  lambda B=B: cp_lse_case_run(B, compile_fn, dev, log, seed=32000 + B)))
            # uc-c1 plan 5: the CP select kernels at the largest local pool count they serve (cases of dsa_arena)
            from merlin.serving.glm5_flash.neuron.ops import dsa as _dsa

            cpw = eng.ecfg.arena_cp
            if _dsa.cp_select_uses_kernel(4, _dsa.CP_SELECT_MAX_POOLS, cpw):
                for kind in CP_SELECT_KINDS:
                    cases.append(Case(f"dsa_cp_select_{kind}", "dsa_arena",
                                      lambda kind=kind: cp_select_case_run(kind, cpw, compile_fn, dev, log)))
            # uc-c1 plan 5 (j15): cp_decode in-graph at Pl 1024 with short positions and a -FLT_MAX filler, every rank
            # of the TP group (the real collectives), NKI route vs torch route bitwise
            from merlin.serving.glm5_flash.neuron.engine import engine as E

            pl_s = _dsa.cp_local_pages(CP_DECODE_SELECT_C, cpw) * _dsa.PK_PAGE
            if _dsa.cp_select_uses_kernel(4, pl_s, cpw) and E._GROUPS.get("tp") is not None and getattr(eng, "tp", 1) == cpw:
                cases.append(Case("dsa_cp_decode_select", "dsa_arena",
                                  lambda: cp_decode_select_case_run(cpw, eng.tp_rank, wd_attn, compile_fn, dev, log,
                                                                    E._tp_gather, E._tp_rs)))
                cases += cp_r2_combine_cases(eng, cpw, wd_attn, compile_fn, dev, log, E)  # C32 plans 53 / 56 (level 4)
                # plan 40 step 2: at level 3 the one-program site against level 2, bit for bit (o), at D's buckets
                for B_s, C_s in cp_site_cases(eng.ecfg):
                    cases.append(Case(cp_site_case_name(B_s, C_s), "dsa_arena",
                                      lambda B_s=B_s, C_s=C_s: cp_site_case_run(
                                          cpw, eng.tp_rank, wd_attn, compile_fn, dev, log, E._tp_gather, E._tp_rs,
                                          C_s, B_s)))
                # issue #21: the fused CP decode site against the unfused one (real collectives), at the profile's
                # level only (none at level 0); glm-agentx-uc-c32 plan 9: also at the B 16 verify block (4 requests)
                lvl_f = int(getattr(eng.ecfg, "dsa_cp_fuse", 0) or 0)
                for B_f, C_f in cp_decode_fuse_cases(eng.ecfg):
                    cases.append(Case(cp_decode_fuse_case_name(B_f, C_f, 4 if B_f == 4 else eng.ecfg.spec_n), "dsa_arena",
                                      lambda B_f=B_f, C_f=C_f, n_f=4 if B_f == 4 else eng.ecfg.spec_n: cp_decode_fuse_case_run(
                                          cpw, eng.tp_rank, wd_attn, compile_fn, dev, log, E._tp_gather, E._tp_rs,
                                          C_f, lvl_f, B=B_f, n=n_f)))
            # glm-agentx-uc-c32 plan 11: a verify bucket above 16 rows runs the select kernels per row chunk: its
            # widest bucket at Pl 32768 (C 1,048,576), NKI route vs torch route bitwise
            B_ch = max(eng.ecfg.spec_rows) if getattr(eng.ecfg, "dp_spec", False) else 0
            pl_ch = _dsa.cp_local_pages(CP_DECODE_CHUNKED_C, cpw) * _dsa.PK_PAGE
            if (B_ch > _dsa.CP_SELECT_MAX_ROWS and _dsa.cp_select_uses_kernel(B_ch, pl_ch, cpw)
                    and E._GROUPS.get("tp") is not None and getattr(eng, "tp", 1) == cpw):
                cases.append(Case(f"dsa_cp_decode_select_b{B_ch}", "dsa_arena",
                                  lambda: cp_decode_chunked_case_run(B_ch, cpw, eng.tp_rank, wd_attn, compile_fn, dev,
                                                                     log, E._tp_gather, E._tp_rs)))
            # glm-agentx-uc-c32 plan 1: the T 512 whole-block layout of the row-packed union form vs the row split
            if E._GROUPS.get("tp") is not None and getattr(eng, "tp", 1) == cpw and _dsa.block_dup_ok(512, cpw):
                for C in T512_UNION_CASES:
                    if C in eng.ecfg.context_buckets and _dsa.union_t_on(C):
                        cases.append(Case(f"dsa_t512_union_c{C}", "dsa_t512_union",
                                          lambda C=C: t512_union_case_run(
                                              C, cpw, eng.tp_rank, wd_attn, w_attn, compile_fn, dev, log,
                                              E._tp_gather, E._tp_rs, *t512_union_cpu_colls(E._GROUPS["tp"], cpw))))
            # integration plan 7: the TP-split row-packed union route of the served T >= 1024 chunks (UNION_T_TESTS)
            if E._GROUPS.get("tp") is not None and getattr(eng, "tp", 1) == cpw:
                dbg = union_debug_on()  # plan 15: the debug sub-runs only with Profile.union_debug (off when served)
                for name, (T_u, C_u) in union_t_cases(eng.ecfg, cpw).items():
                    cases.append(Case(name, "dsa_union_t", lambda T_u=T_u, C_u=C_u: union_t_case_run(
                        T_u, C_u, cpw, eng.tp_rank, eng._own_rows(T_u, C_u).cpu().tolist(), wd_attn, w_attn,
                        compile_fn, dev, log, E._tp_gather, E._tp_rs,
                        *t512_union_cpu_colls(E._GROUPS["tp"], cpw), debug=dbg)))
                # plan 10: the same route on the segmented path (chunks of T >= 1024 warmed past 262,144)
                for name, (T_u, C_u) in union_seg_cases(eng.ecfg, cpw).items():
                    cases.append(Case(name, "dsa_union_seg", lambda T_u=T_u, C_u=C_u: union_seg_case_run(
                        T_u, C_u, cpw, eng.tp_rank, eng._own_rows(T_u, C_u).cpu().tolist(), wd_attn, w_attn,
                        compile_fn, dev, log, E._tp_gather, E._tp_rs,
                        *t512_union_cpu_colls(E._GROUPS["tp"], cpw), debug=dbg)))
    if getattr(eng.ecfg, "pd_decode", False):  # plan 11: the decode-only replica runs its verify path's cases only
        cases = [c for c in cases if pd_decode_case(c)]
    return cases


CP_SELECT_KINDS = ("edge", "ties", "small")  # uc-c1 plan 5: B 4 input sets (see `cp_select_case_inputs`)


def _cp_select_region(sc, base_r, start, g, cp):
    """uc-c1 plan 5: the CP local select + compaction kernel and the merge-select kernel (debug outputs) as a region."""
    from merlin.serving.glm5_flash.neuron.ops import dsa

    sel, pick = dsa._cp_select_call(0, sc, base_r, start, cp=cp, debug=1)
    keep, kall = dsa._cp_select_call(1, g, base_r, cp=cp, debug=1)
    return sel, pick, keep, kall


def cp_select_case_inputs(kind: str, cp: int, seed: int):
    """B 4 rows at Pl = CP_SELECT_MAX_POOLS local pools (the largest the kernels serve) -> (sc [4, Pl] fp32, base_r [4]
    int32 (base + rank, bases multiples of the stripe), start [4] int32 (every pool phase), g [cp * 4 * 2 * 512] the
    all-gather of every rank's reference candidates of a global row).
    edge: local rows with all pools visible (random), 513 visible (+-0.0 scores), exactly 512, none; global rows with
    every pool, 511, 512 and 513 visible pools (fewer / exactly / one more than 512 valid candidates). ties: few-level
    scores (exact ties straddling the 512-th, across ranks), -0.0 / +0.0 among them, deep and shallow rows. small: the
    edge rows at the smallest served local pool count (2 pages, Pl 1024: the 32,768 bucket at cp 8)."""
    import torch

    from merlin.serving.glm5_flash.neuron.ops import dsa

    K = dsa.TOPK_POOLS
    Pl = 2 * dsa.PK_PAGE if kind == "small" else dsa.CP_SELECT_MAX_POOLS
    B, P = 4, cp * Pl
    g = torch.Generator().manual_seed(seed)

    def nvis_local(nloc, r):
        if nloc <= 0:
            return r * K
        page, off = divmod(nloc - 1, K)
        return (page * cp + r) * K + off + 1

    ranks = [0, cp - 1, 3 % cp, 5 % cp]
    if kind in ("edge", "small"):
        sc = torch.randn(B, Pl, generator=g) * 2.0
        sc[1, ::2] = -0.0
        sc[1, 1::2] = 0.0
        sc[1, 7::5] = 1.0
        nl = [Pl, 513, 512, 0]
        gsc = torch.randn(B, P, generator=g)
        gsc[:, ::3] = -0.0
        gnv = [P, 511, 512, 513]
    else:
        sc = torch.randint(0, 4, (B, Pl), generator=g).float() * 0.5 - 0.5
        sc[:, 3::11] = -0.0
        nl = [Pl, Pl - 100, 6000, 1500]
        gsc = torch.randint(0, 3, (B, P), generator=g).float() * 0.25 - 0.25
        gsc[:, ::7] = -0.0
        gnv = [P, P // 2 + 3, 20000, 600]
    nv = torch.tensor([nvis_local(n, r) for n, r in zip(nl, ranks)], dtype=torch.int32)
    start = torch.where(nv > 0, 4 * nv - 1 + torch.arange(B, dtype=torch.int32) % 4, torch.zeros_like(nv))
    base_r = torch.tensor([(5 + 3 * b) * dsa.stripe(cp) + r for b, r in enumerate(ranks)], dtype=torch.int32)
    n_loc = Pl // K
    cands = []
    for r in range(cp):
        rk = torch.full((B,), r, dtype=torch.int32)
        gidx = dsa.cp_local_pool_index(n_loc, rk, cp)
        loc = gsc.gather(1, gidx.long())
        sel = dsa.cp_local_select_ref(loc, dsa.stripe(cp) + rk, torch.tensor(gnv, dtype=torch.int32) * 4 - 1, cp)
        si = sel.clamp(min=0).long()
        cs = torch.where(sel >= 0, loc.gather(1, si), torch.full((B, K), float("-inf")))
        cj = torch.where(sel >= 0, gidx.gather(1, si).float(), torch.full((B, K), dsa._CP_BIG))
        cands.append(torch.stack([cs, cj], 1))
    gflat = torch.stack(cands).reshape(-1).contiguous()
    return sc, base_r, start.to(torch.int32), gflat


def cp_select_case_run(kind: str, cp: int, compile_fn, dev, log) -> float:
    """uc-c1 plan 5: the CP select kernels on device against the torch reference functions on the CPU (`dsa.
    cp_local_select_ref` / `cp_merge_select_ref`): sel, the pick mask, keep and keep_all bitwise -> 0.0, else inf (the
    mismatching rows printed)."""
    import functools

    import torch

    from merlin.serving.glm5_flash.neuron.ops import dsa

    sc, base_r, start, gflat = cp_select_case_inputs(kind, cp, seed=33000 + len(kind))
    f = compile_fn(functools.partial(_cp_select_region, cp=cp))
    sel, pick, keep, kall = (t.cpu() for t in f(sc.to(dev), base_r.to(dev), start.to(dev), gflat.to(dev)))
    e_sel, e_pick = dsa.cp_local_select_ref(sc, base_r, start, cp, debug=1)
    e_keep, e_all = dsa.cp_merge_select_ref(gflat, base_r, cp, debug=1)
    d = {"sel": bits_equal(sel, e_sel), "pick": bits_equal(pick, e_pick), "keep": bits_equal(keep, e_keep),
         "keep_all": bits_equal(kall, e_all)}
    if not all(d.values()):
        log(f"selftest dsa_cp_select_{kind} MISMATCH: sel rows {(sel != e_sel).sum(1).tolist()}, pick rows "
            f"{(pick != e_pick).sum(1).tolist()}, keep rows {(keep != e_keep).sum(1).tolist()}, keep_all rows "
            f"{(kall != e_all).sum(1).tolist()}; device sel[:, :8] {sel[:, :8].tolist()} torch {e_sel[:, :8].tolist()}")
    log(f"selftest dsa_cp_select_{kind} (B 4, Pl {sc.shape[1]}, cp {cp}; NKI vs torch, bitwise): {d}")
    return 0.0 if all(d.values()) else float("inf")


CP_DECODE_SELECT_C = 32768  # uc-c1 plan 5: the smallest bucket (Pl 1024 at cp 8), where the oracle prompts run
CP_DECODE_SELECT_START = (18, 19, 20, 33)  # short positions: 4-8 visible pools, all on rank 0 (< 512 valid candidates)


def _cp_decode_select_region(q, q_idx, wts, w, lat, pk, base_r, start, C, cp, ag, rs, route, fill):
    """uc-c1 plan 5: `dsa.cp_decode` (the solo verify block: B 4, n 4) with the CP selections through `route` ("nki":
    the select kernels; "torch": the reference functions, the parent revision's graph) and the empty candidate slots
    filled with `fill`, as one compiled region with the real TP collectives -> o [4, Hl, 256]."""
    from merlin.serving.glm5_flash.neuron.ops import dsa

    return dsa.cp_decode(q, q, q_idx, wts, w, lat, pk, base_r, start, C, 4, ag, rs, cp, select=route, fill=fill)[0]


def cp_decode_select_case_inputs(cp: int, Hl: int, rank: int, seed: int):
    """(q [4, Hl, 256] bf16, q_idx [4, 32, 128] bf16, wts [4, 32] fp32, lat, pk (this rank's physical arena: 4 pages,
    random), base_r [4] int32 (one request at base = 1 stripe, + rank), start [4] int32 (CP_DECODE_SELECT_START)).
    q / q_idx / wts are the same on every rank (seed); the arena differs per rank (seed + 1 + rank)."""
    import torch

    from merlin.serving.glm5_flash.neuron.ops import dsa

    g = torch.Generator().manual_seed(seed)
    B = 4
    q = (torch.randn(B, Hl, dsa.QK_DIM, generator=g) * 0.5).to(torch.bfloat16)
    q_idx = torch.randn(B, 32, dsa.IDX_DIM, generator=g).to(torch.bfloat16)
    wts = torch.rand(B, 32, generator=g) * 0.2
    ga = torch.Generator().manual_seed(seed + 1 + rank)
    npg = 4
    lat = (torch.randn(npg * dsa.ARENA_PAGE, dsa.KV_LORA, generator=ga) * 0.5).to(torch.bfloat16)
    pk = torch.randn(npg * dsa.PK_PAGE, dsa.IDX_DIM, generator=ga).to(torch.bfloat16)
    base_r = torch.full((B,), dsa.stripe(cp) + rank, dtype=torch.int32)
    start = torch.tensor(CP_DECODE_SELECT_START, dtype=torch.int32)
    return q, q_idx, wts, lat, pk, base_r, start


def cp_decode_select_case_run(cp: int, rank: int, w, compile_fn, dev, log, ag, rs, seed: int = 34000) -> float:
    """uc-c1 plan 5 (j15): `dsa.cp_decode` in a compiled graph at Pl 1024 (C 32768) with short positions (< 512 valid
    candidates over the CP group) and a -FLT_MAX filler in the empty candidate slots (the form the compiled -inf
    takes), the select kernels against the torch route, o bitwise on this rank -> 0.0, else inf. 69dc0a76's merge
    kernel kept nothing here (CPU simulator: test_dsa_cp_select_nki.test_cp_decode_select_selftest). Every rank of
    the TP group runs it (collectives). w: this rank's DSA layer weights on device (w_uk / w_uv)."""
    import functools

    import torch

    from merlin.serving.glm5_flash.neuron.ops import dsa

    C = CP_DECODE_SELECT_C
    Hl = w["w_uk"].shape[0]
    fill = -torch.finfo(torch.float32).max
    q, q_idx, wts, lat, pk, base_r, start = cp_decode_select_case_inputs(cp, Hl, rank, seed)
    args = [t.to(dev) for t in (q, q_idx, wts)] + [w] + [t.to(dev) for t in (lat, pk, base_r, start)]
    outs = {}
    for route in ("nki", "torch"):
        f = compile_fn(functools.partial(_cp_decode_select_region, C=C, cp=cp, ag=ag, rs=rs, route=route, fill=fill))
        outs[route] = f(*args).cpu()
    ok = bits_equal(outs["nki"], outs["torch"])
    if not ok:
        diff = (outs["nki"].float() - outs["torch"].float()).abs()
        log(f"selftest dsa_cp_decode_select MISMATCH (rank {rank}): max |nki - torch| {float(diff.max()):.3e}, rows "
            f"{(diff.flatten(1) > 0).sum(1).tolist()}")
    log(f"selftest dsa_cp_decode_select (cp_decode compiled, B 4 n 4, C {C}, Pl "
        f"{dsa.cp_local_pages(C, cp) * dsa.PK_PAGE}, start {list(CP_DECODE_SELECT_START)}, filler -FLT_MAX; NKI vs "
        f"torch route, o bitwise, rank {rank}): {ok}")
    return 0.0 if ok else float("inf")


# glm-agentx-uc-c32 plan 11: the row-chunked CP select (`dsa.cp_select_row_chunks`: > 16 rows call both select kernels
# per <= 16-row chunk) at the decode-only replica's widest verify bucket and the largest local pool count the kernels
# serve (C 1,048,576: Pl 32768 at cp 8), NKI route vs torch route bitwise, the real TP collectives. Requests (4 rows
# each, consecutive positions as a verify block) at their own arena bases (`cp_decode_chunked_reqs`).
CP_DECODE_CHUNKED_C = 1048576


def cp_decode_chunked_reqs(C: int) -> tuple[tuple[int, int], ...]:
    """Plan 11: the chunked case's requests at bucket C, (base page, first row's position) in row order (B / 4 of them):
    every pool visible; mid; 7-8 pools (< 512 candidates over the group: the filler); across a stripe edge; rank 0 just
    past 512 local pools; a quarter; one stripe short of the end; 512 -> 513 visible pools inside the block."""
    st = 16384  # the stripe at cp 8 (positions only: any cp sees the same rows)
    return ((1, C - 5), (3, (C * 57 // 100) | 1), (5, 30), (8, st * max(2, C * 37 // 64 // st) - 2),
            (2, 513 * 4 * 8 - 3), (6, C // 4 + 7), (4, C - st - 1), (7, 2049))


def cp_decode_chunked_case_inputs(B: int, cp: int, Hl: int, rank: int, seed: int, C: int = CP_DECODE_CHUNKED_C):
    """Plan 11: (q [B, Hl, 256] bf16, q_idx [B, 32, 128] bf16, wts [B, 32] fp32, lat, pk (this rank's physical arena:
    the highest base page + C's local pages, random), base_r [B] int32 (request r at its base page x the stripe, +
    rank), start [B] int32 (request r's rows at its position + 0 .. 3)). q / q_idx / wts are the same on every rank
    (seed); the arena differs per rank (seed + 1 + rank)."""
    import torch

    from merlin.serving.glm5_flash.neuron.ops import dsa

    n = 4
    reqs = cp_decode_chunked_reqs(C)[:B // n]
    assert B % n == 0 and len(reqs) == B // n, (B, len(reqs))
    g = torch.Generator().manual_seed(seed)
    q = (torch.randn(B, Hl, dsa.QK_DIM, generator=g) * 0.5).to(torch.bfloat16)
    q_idx = torch.randn(B, 32, dsa.IDX_DIM, generator=g).to(torch.bfloat16)
    wts = torch.rand(B, 32, generator=g) * 0.2
    ga = torch.Generator().manual_seed(seed + 1 + rank)
    npg = max(b0 for b0, _ in reqs) + dsa.cp_local_pages(C, cp)  # every request's extent inside the arena
    lat = (torch.randn(npg * dsa.ARENA_PAGE, dsa.KV_LORA, generator=ga) * 0.5).to(torch.bfloat16)
    pk = torch.randn(npg * dsa.PK_PAGE, dsa.IDX_DIM, generator=ga).to(torch.bfloat16)
    base_r = torch.tensor([b0 * dsa.stripe(cp) + rank for b0, _ in reqs for _ in range(n)], dtype=torch.int32)
    start = torch.tensor([p + j for _, p in reqs for j in range(n)], dtype=torch.int32)
    assert 0 <= int(start.min()) and int(start.max()) < C, (start.tolist(), C)
    return q, q_idx, wts, lat, pk, base_r, start


def cp_decode_chunked_case_run(B: int, cp: int, rank: int, w, compile_fn, dev, log, ag, rs, seed: int = 36000,
                               C: int = CP_DECODE_CHUNKED_C) -> float:
    """Plan 11: `dsa.cp_decode` in a compiled graph at B rows (> 16: the select kernels per row chunk) and bucket C
    (CP_DECODE_CHUNKED_C: Pl 32768 at cp 8) on `cp_decode_chunked_case_inputs`, with a -FLT_MAX filler: the NKI route
    against the torch route (the same rule row for row), o bitwise on this rank -> 0.0, else inf (both printed). Every
    rank of the TP group runs it (collectives). w: this rank's DSA layer weights on device (w_uk / w_uv)."""
    import functools

    import torch

    from merlin.serving.glm5_flash.neuron.ops import dsa

    Hl = w["w_uk"].shape[0]
    fill = -torch.finfo(torch.float32).max
    q, q_idx, wts, lat, pk, base_r, start = cp_decode_chunked_case_inputs(B, cp, Hl, rank, seed, C)
    args = [t.to(dev) for t in (q, q_idx, wts)] + [w] + [t.to(dev) for t in (lat, pk, base_r, start)]
    outs = {}
    for route in ("nki", "torch"):
        f = compile_fn(functools.partial(_cp_decode_select_region, C=C, cp=cp, ag=ag, rs=rs, route=route, fill=fill))
        outs[route] = f(*args).cpu()
    del args
    ok = bits_equal(outs["nki"], outs["torch"])
    Pl = dsa.cp_local_pages(C, cp) * dsa.PK_PAGE
    name = f"dsa_cp_decode_select_b{B}"
    if not ok:
        diff = (outs["nki"].float() - outs["torch"].float()).abs().flatten(1)
        bad = [b for b in range(B) if float(diff[b].max()) > 0]
        log(f"selftest {name} MISMATCH (rank {rank}): max |nki - torch| {float(diff.max()):.3e}, rows differing {bad} "
            f"(positions {[int(start[b]) for b in bad]})")
        for b in bad[:4]:
            log(f"  row {b} nki   {outs['nki'][b].float().flatten()[:8].tolist()}")
            log(f"  row {b} torch {outs['torch'][b].float().flatten()[:8].tolist()}")
    log(f"selftest {name} (cp_decode compiled, B {B} n 4, C {C}, Pl {Pl}, select kernel calls per site "
        f"{list(dsa.cp_select_row_chunks(B))}, requests (base page, position) {list(cp_decode_chunked_reqs(C)[:B // 4])}"
        f", filler -FLT_MAX; NKI vs torch route, o bitwise, rank {rank}): {ok}")
    return 0.0 if ok else float("inf")


def pd_decode_case(case: Case) -> bool:
    """Plan 11: is `case` on the decode-only replica's (decode_layout "pd_decode") verify path? It runs no prefill:
    the prefill kernels' cases (KDA / MoE / DSA prefill, the arena prefill, the union prefill routes) are dropped from
    its startup self-test (they never run there)."""
    if case.test in ("kda_prefill", "kda_vs_torch", "dsa_prefill", "dsa_t512_union", "dsa_union_t", "dsa_union_seg") \
            or case.test in MOE_PREFILL_TESTS:  # (dsa_union_seg: plan 10's segmented prefill route)
        return False
    return not (case.name in ARENA_CASES and ARENA_CASES[case.name][0] == "prefill")


def cp_decode_fuse_buckets(ecfg, qk: bool = False) -> tuple[int, ...]:
    """Issue #21: the context buckets of the fused CP decode site's self-test (`cp_decode_fuse_case_run`): none unless
    the engine fuses (EngineConfig.dsa_cp_fuse, the profile's level, on a striped arena); else its smallest and largest
    verify buckets (AgentX profiles at cp 8: Pl 1024, where the in-kernel scores are gated off, and the largest Pl the
    fused site serves). qk (glm-agentx-uc-c32 plan 9, the B 16 cases): at level 2 also the smallest bucket with the
    scores in the kernel (`dsa.CP_FUSE_SCORES_MIN_POOLS`: 262,144 at cp 8)."""
    from merlin.serving.glm5_flash.neuron.ops import dsa

    level = int(getattr(ecfg, "dsa_cp_fuse", 0) or 0)
    cp = int(getattr(ecfg, "arena_cp", 1) or 1)
    if not level or cp <= 1:
        return ()
    b = sorted(set(ecfg.spec_buckets))
    first = [C for C in b if dsa.CP_FUSE_SCORES_MIN_POOLS <= dsa.cp_local_pages(C, cp) * dsa.PK_PAGE
             <= dsa.CP_FUSE_SCORES_MAX_POOLS][:1] if qk and level >= 2 else []
    return tuple(sorted({b[0], b[-1], *first}))


def cp_decode_fuse_cases(ecfg) -> tuple[tuple[int, int], ...]:
    """The fused CP decode site's self-test cases ((rows B, context bucket C), ...), none unless the engine fuses: with
    the solo form (the C1 profiles), its block (B 4: one request's k + 1 = 4 rows) at `cp_decode_fuse_buckets` (issue
    #21's cases); glm-agentx-uc-c32 plan 9 step 3: every multi-request verify bucket the profile fuses
    (EngineConfig.dsa_cp_fuse_rows, n = spec_n = 4 or, at k 1, 2 rows per request) at every bucket where it runs fused
    (level 2, `dsa._qk_ok`: Pl >= CP_FUSE_SCORES_MIN_POOLS), i.e. one case per fused (B, n, Pl) shape."""
    from merlin.serving.glm5_flash.neuron.ops import dsa

    solo = [(4, C) for C in cp_decode_fuse_buckets(ecfg)] if getattr(ecfg, "spec_solo", False) else []
    level = int(getattr(ecfg, "dsa_cp_fuse", 0) or 0)
    cp = int(getattr(ecfg, "arena_cp", 1) or 1)
    rows = tuple(getattr(ecfg, "dsa_cp_fuse_rows", ()) or ()) if level >= 2 and cp > 1 else ()
    assert not rows or (n := int(ecfg.spec_n)) in (2, 3, 4), ("the fused cases' blocks: 2 .. 4 verify rows", ecfg.spec_n)
    multi = [(B, C) for B in rows for C in sorted(set(ecfg.spec_buckets))
             if B > 4 and B % n == 0 and dsa._qk_ok(B, n, dsa.cp_local_pages(C, cp) * dsa.PK_PAGE)]
    return tuple(solo + multi)


def cp_decode_fuse_case_inputs(cp: int, Hl: int, rank: int, seed: int, C: int, B: int = 4, n: int = 4):
    """(q, q_idx, wts, lat, pk, base_r, starts) of `cp_decode_fuse_case_run`: B rows of B / n requests (n 4, or
    2 at k 1) over this rank's random arena, and the start sets (rows deep in C; at C = CP_DECODE_SELECT_C also the short
    positions of `cp_decode_select_case_run`). B 4: one request at base = 1 stripe (issue #21's inputs). B > 4
    (glm-agentx-uc-c32 plan 9): request j at base = (1 + j) stripes, so each request reads other pages (its own keys),
    deep rows 5 j positions apart; the arena holds every extent."""
    import torch

    from merlin.serving.glm5_flash.neuron.ops import dsa

    n_loc = dsa.cp_local_pages(C, cp)
    ga = torch.Generator().manual_seed(seed + 1 + rank)
    if B == n == 4:
        q, q_idx, wts, _, _, base_r, _ = cp_decode_select_case_inputs(cp, Hl, rank, seed)
        npg = n_loc + 2  # scratch page, the request's pages from physical page 1
        deep = [C - 1999 + i for i in range(4)]
        short = list(CP_DECODE_SELECT_START)
    else:
        R = B // n
        assert B == n * R, (B, n)
        g = torch.Generator().manual_seed(seed)
        q = (torch.randn(B, Hl, dsa.QK_DIM, generator=g) * 0.5).to(torch.bfloat16)
        q_idx = torch.randn(B, 32, dsa.IDX_DIM, generator=g).to(torch.bfloat16)
        wts = torch.rand(B, 32, generator=g) * 0.2
        base_r = torch.tensor([dsa.stripe(cp) * (1 + b // n) + rank for b in range(B)], dtype=torch.int32)
        npg = n_loc + R + 1  # scratch page, request j's pages from physical page 1 + j
        deep = [C - 1999 - 5 * (b // n) + b % n for b in range(B)]
        short = [CP_DECODE_SELECT_START[b % n] + b // n for b in range(B)]
    lat = (torch.randn(npg * dsa.ARENA_PAGE, dsa.KV_LORA, generator=ga) * 0.5).to(torch.bfloat16)
    pk = torch.randn(npg * dsa.PK_PAGE, dsa.IDX_DIM, generator=ga).to(torch.bfloat16)
    starts = [deep] + ([short] if C == CP_DECODE_SELECT_C else [])
    return q, q_idx, wts, lat, pk, base_r, starts


def _cp_decode_fuse_region(q, q_idx, wts, w, lat, pk, base_r, start, C, cp, ag, rs, fuse, n=4):
    """Issue #21: `dsa.cp_decode` (n rows per request, default 4; B 4 the solo block, B 16 four requests) with the site
    fusion level `fuse` (0: unfused)."""
    from merlin.serving.glm5_flash.neuron.ops import dsa

    return dsa.cp_decode(q, q, q_idx, wts, w, lat, pk, base_r, start, C, n, ag, rs, cp, fuse=fuse)[0]


def cp_decode_fuse_case_run(cp: int, rank: int, w, compile_fn, dev, log, ag, rs, C: int, level: int,
                            seed: int = 35000, B: int = 4, n: int = 4) -> float:
    """Issue #21: the CP decode site at fusion level `level` (the profile's) against the unfused one in compiled graphs
    with the real TP collectives, B rows of B / n requests (n 4: B 4 the solo block, B 16 the C32 verify block; n 2: k 1)
    deep in bucket C (C = CP_DECODE_SELECT_C: also the short positions of `cp_decode_select_case_run`) over a random
    arena of this rank (`cp_decode_fuse_case_inputs`). Where the scores stay
    in torch (level 1, or level 2 outside `dsa._qk_ok`): o bitwise -> 0.0, else inf. With the scores in the kernel (not
    bitwise): o rel err (<= TOL), inf when not finite. Every rank of the TP group runs it."""
    import functools

    import torch

    from merlin.serving.glm5_flash.neuron.ops import dsa

    q, q_idx, wts, lat, pk, base_r, starts = cp_decode_fuse_case_inputs(cp, w["w_uk"].shape[0], rank, seed, C, B, n)
    Pl = dsa.cp_local_pages(C, cp) * dsa.PK_PAGE
    eff = dsa._fuse_level(level, dsa.cp_select_uses_kernel(B, Pl, cp), B, n, Pl)  # the level the site runs
    if B > 4 and eff != level:  # plan 9 step 3: a block the profile fuses must run fused (`dsa.CP_FUSE_ROWS`)
        log(f"selftest {cp_decode_fuse_case_name(B, C, n)} SETUP: B {B} n {n} at Pl {Pl} runs level {eff}, not {level} "
            f"(CP_FUSE_ROWS {sorted(dsa.CP_FUSE_ROWS)}, rank {rank})")
        return float("inf")
    exact = eff == 1 or not (eff >= 2 and dsa._qk_ok(B, n, Pl))
    fns = {lvl: compile_fn(functools.partial(_cp_decode_fuse_region, C=C, cp=cp, ag=ag, rs=rs, fuse=lvl, n=n))
           for lvl in (0, level)}
    errs = []
    for start in starts:
        st = torch.tensor(start, dtype=torch.int32)
        args = [t.to(dev) for t in (q, q_idx, wts)] + [w] + [t.to(dev) for t in (lat, pk, base_r, st)]
        b, a = (fns[lvl](*args).cpu() for lvl in (0, level))  # (unfused, fused)
        if exact:
            errs.append(0.0 if bits_equal(a, b) else float("inf"))
        else:
            errs.append(_rel(a.float(), b.float()) if bool(torch.isfinite(a.float()).all()) else float("inf"))
    err = max(errs)
    log(f"selftest {cp_decode_fuse_case_name(B, C, n)} (cp_decode fuse {level} vs 0, B {B} n {n}, rank {rank}; "
        f"{'bitwise' if exact else 'rel'}): {errs}")
    return err


CP_SITE_KINDS = ("deep", "ties", "equal")  # plan 40 step 2: the inputs of `cp_site_case_run`


def cp_site_cases(ecfg) -> tuple[tuple[int, int], ...]:
    """glm-agentx-uc-c32 plan 40 step 2: the one-program site's self-test shapes ((rows B, context bucket C), ...): none
    below level 3; else every multi-request row count the profile fuses (EngineConfig.dsa_cp_fuse_rows) at the
    smallest and the largest verify bucket where it runs the site (`dsa._fuse_level` 3, `dsa._site_ok`: none at k 1)."""
    from merlin.serving.glm5_flash.neuron.ops import dsa

    level = int(getattr(ecfg, "dsa_cp_fuse", 0) or 0)
    cp = int(getattr(ecfg, "arena_cp", 1) or 1)
    if level < 3 or cp <= 1:
        return ()
    out, n = [], int(ecfg.spec_n)
    for B in tuple(getattr(ecfg, "dsa_cp_fuse_rows", ()) or ()):
        bk = [C for C in sorted(set(ecfg.spec_buckets))
              if dsa._qk_ok(B, n, dsa.cp_local_pages(C, cp) * dsa.PK_PAGE)
              and dsa._site_ok(B, n, dsa.cp_local_pages(C, cp) * dsa.PK_PAGE)]
        out += [(B, C) for C in sorted({bk[0], bk[-1]})] if bk else []
    return tuple(out)


def cp_site_case_name(B: int, C: int) -> str:
    return f"dsa_cp_site_b{B}_{C}"


def cp_site_case_inputs(cp: int, Hl: int, rank: int, seed: int, C: int, B: int, kind: str):
    """Plan 40 step 2: `cp_decode_fuse_case_inputs` (B rows of B / 4 requests, deep rows, this rank's random arena)
    with kind's edits, the same on every rank except the rank's own arena: "deep" as is; "ties" runs of 700 identical
    pooled keys in every 1024 of the arena and the rows' queries pulled toward that key (rank-independent), so exact
    ties straddle every row's 512th score; "equal" zero queries for requests 0, 2, 4 (every visible pool ties at 0).
    -> (q, q_idx, wts, lat, pk, base_r, start)."""
    import torch

    q, q_idx, wts, lat, pk, base_r, starts = cp_decode_fuse_case_inputs(cp, Hl, rank, seed, C, B)
    if kind == "ties":
        g = torch.Generator().manual_seed(seed + 7)
        kv = torch.randn(pk.shape[1], generator=g).to(pk.dtype)  # rank-independent
        for r0 in range(0, pk.shape[0], 1024):
            pk[r0:r0 + 700] = kv
        q_idx = (q_idx.float() * 0.25 + kv.float().view(1, 1, -1)).to(q_idx.dtype)
    elif kind == "equal":
        for j in range(0, B // 4, 2):
            q_idx[4 * j:4 * j + 4] = 0
    return q, q_idx, wts, lat, pk, base_r, torch.tensor(starts[0], dtype=torch.int32)


def cp_site_case_run(cp: int, rank: int, w, compile_fn, dev, log, ag, rs, C: int, B: int, seed: int = 36000) -> float:
    """glm-agentx-uc-c32 plan 40 step 2: `dsa.cp_decode` at level 3 (the one-program site, its in-kernel TP
    all-gather) against level 2 in compiled graphs with the real TP collectives, B rows of B / 4 requests deep in
    bucket C, on CP_SITE_KINDS' inputs: 0.0 when every o is bit for bit level 2's, else inf (fails closed: a site
    that is not level 2 exactly never serves). Every rank of the TP group runs it."""
    import functools

    import torch

    from merlin.serving.glm5_flash.neuron.ops import dsa

    Pl = dsa.cp_local_pages(C, cp) * dsa.PK_PAGE
    lv = {lvl: dsa._fuse_level(lvl, dsa.cp_select_uses_kernel(B, Pl, cp), B, 4, Pl) for lvl in (2, 3)}
    if lv != {2: 2, 3: 3}:  # the shape must run level 2 and the site (`dsa.CP_FUSE_ROWS`, `_site_ok`)
        log(f"selftest {cp_site_case_name(B, C)} SETUP: B {B} n 4 at Pl {Pl} runs levels {lv} (CP_FUSE_ROWS "
            f"{sorted(dsa.CP_FUSE_ROWS)}, rank {rank})")
        return float("inf")
    fns = {lvl: compile_fn(functools.partial(_cp_decode_fuse_region, C=C, cp=cp, ag=ag, rs=rs, fuse=lvl))
           for lvl in (2, 3)}
    res = {}
    for kind in CP_SITE_KINDS:
        ins = cp_site_case_inputs(cp, w["w_uk"].shape[0], rank, seed, C, B, kind)
        args = [t.to(dev) for t in ins[:3]] + [w] + [t.to(dev) for t in ins[3:]]
        a, b = (fns[lvl](*args).cpu() for lvl in (2, 3))
        res[kind] = bool(bits_equal(a, b)) and bool(torch.isfinite(a.float()).all())
    log(f"selftest {cp_site_case_name(B, C)} (cp_decode level 3 vs 2, B {B} n 4, rank {rank}; bitwise o): {res}")
    return 0.0 if all(res.values()) else float("inf")


def cp_decode_fuse_case_name(B: int, C: int, n: int = 4) -> str:
    """The logged case name of `cp_decode_fuse_case_run` (B 4 keeps issue #21's names, n 4 plan 9's)."""
    return f"dsa_cp_decode_fuse_{'' if n == 4 else f'n{n}_'}{'' if B == n == 4 else f'b{B}_'}{C}"


def _cp_lse_region(q_lat, lat_rows, idxT, orow, bias):
    """AgentX stage 3a: the 64-head CP decode kernel (`dsa_decode_nki.dsa_decode_tkg_lse`) alone as a region."""
    from merlin.serving.glm5_flash.neuron.ops import dsa

    return dsa.decode_attn_lse((q_lat, lat_rows, idxT, orow, bias))


def cp_lse_case_run(B: int, compile_fn, dev, log, seed: int) -> float:
    """AgentX stage 3a: the CP decode kernel on device (B rows x 64 heads over a random 64-page arena: rows with 512,
    37, 300 and 0 kept local pools, open-pool tails of 0-3 tokens) against `dsa.decode_lse_reference` (fp32 on the CPU):
    max(o rel err, lse abs err x 20) over the rows holding a key; inf when a keyless row's lse is not ~-1e30 or a value
    is not finite."""
    import torch

    from merlin.serving.glm5_flash.neuron.ops import dsa

    g = torch.Generator().manual_seed(seed)
    ntok, H = 64 * 2048, dsa.NUM_HEADS
    lat = (torch.randn(ntok, dsa.KV_LORA, generator=g) * 0.5).to(torch.bfloat16)
    q = (torch.randn(B, H, dsa.KV_LORA, generator=g) * 0.05).to(torch.bfloat16)
    sel = torch.full((B, 512), -1, dtype=torch.int32)
    keep = torch.zeros(B, 512, dtype=torch.bool)
    for b in range(B):
        k = [512, 37, 300, 0][b % 4]
        sel[b, :k] = torch.randperm(ntok // 4 - 10, generator=g)[:k].sort().values.int()
        keep[b, :k] = torch.rand(k, generator=g) < 0.8
    tcnt = torch.tensor([float((b + 1) % 4) for b in range(B)])
    tcnt[3::4] = 0.0  # the keyless rows (no kept pool, no tail): weight 0 in the combine
    args = dsa.decode_kernel_args_cp(q, lat, torch.zeros(B), sel, keep, torch.arange(B).float() + 11, tcnt)
    f = compile_fn(_cp_lse_region)
    o, st = f(*[a.to(dev) for a in args])
    o, st = o.cpu().float(), st.cpu().float()
    o_ref, st_ref = dsa.decode_lse_reference(*args)
    has = (keep & (sel >= 0)).any(1) | (tcnt > 0)
    lse = (torch.log(st[1]) - st[0]).view(B, H)
    lse_ref = (torch.log(st_ref[1]) - st_ref[0]).view(B, H)
    err_o = _rel(o[has], o_ref.float()[has])
    err_l = float((lse - lse_ref)[has].abs().max())
    ok = bool(torch.isfinite(o).all()) and bool((lse[~has] < -1e29).all()) and bool(torch.isfinite(lse[has]).all())
    score = max(err_o, err_l * 20.0) if ok else float("inf")
    log(f"selftest dsa_cp_lse_b{B} (64-head CP decode kernel with statistics vs fp32): o rel {err_o:.3e}, lse abs "
        f"{err_l:.3e}, keyless rows ok {ok}: {score:.3e} (<= {TOL:g})")
    return score


def _t512_union_region(x, w, lat, pk, rik, rig, slots, base, start, n_valid, own_rows, C, ag, rs, rows=None,
                       own_idx=None, end=None):
    """Plan 1: `dsa.arena_forward` of a 512-row chunk with this TP rank's own rows on the CP-striped arena (the
    engine's prefill DSA call) -> y [1, 512, 4096] fp32 (this rank's o_proj partial). rows (debug): (y, the own rows'
    scores at own-row indices `own_idx` (default 0 and nr - 1; the bench) [2, P] fp32, the chunk-order pool mask at
    `rows` [len(rows), P]), and with own_idx also the pool mask at those own rows [len(own_idx), P] (a runtime gather:
    the graph is rank-invariant)."""
    from merlin.serving.glm5_flash.neuron.ops import dsa

    out = dsa.arena_forward(x, w, lat, pk, rik, rig, slots, base, start, n_valid, C, own_rows=own_rows,
                            mask_gather=ag, debug=rows is not None, coll=(ag, rs), end=end)
    if rows is None:
        return out
    nr = own_rows.shape[0]
    oi = [0, nr - 1] if own_idx is None else list(own_idx)
    sc = out["scores"].reshape(nr, -1)
    ps = out["poolsel"][0]
    res = (out["y"], sc[oi], ps[list(rows)].to(x.dtype))
    if own_idx is None:
        return res
    return res + (ps.index_select(0, own_rows[oi].long()).to(x.dtype),)


def t512_union_layouts(cp: int, rank: int) -> dict:
    """Plan 1: this rank's own rows of a 512-row chunk: {"blocks": the whole-block layout (`dsa.block_dup_rows`),
    "rowsplit": the strided row split (rows rank, rank + cp, ..; the engine's layout without plan 1)}."""
    from merlin.serving.glm5_flash.neuron.ops import dsa

    return {"blocks": dsa.block_dup_rows(512, cp, rank), "rowsplit": list(range(rank, 512, cp))}


def t512_union_case_inputs(C: int, cp: int, rank: int, seed: int, start: int | None = None,
                           n_valid: int = T512_UNION_NV, T: int = 512):
    """Plan 1: (x [1, T, 4096] bf16 (the same on every rank), this rank's stripe {lat, pk} of a CP-striped logical
    arena of one stripe + C tokens holding garbage (a per-rank seed) and the rings {rik, rig} (the same on every rank),
    slots, base_r (the request at logical base = one stripe, + the rank), start (default: the bucket's deepest chunk),
    n_valid). T: the chunk's rows (plan 1: 512; plan 7's dsa_union_t: the served chunk)."""
    import torch

    from merlin.serving.glm5_flash.neuron.ops import dsa

    S = dsa.stripe(cp)
    ntok = (S + C) // cp  # this rank's physical tokens
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(1, T, dsa.HIDDEN, generator=g)
    x = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True))).to(torch.bfloat16)
    c = {k: torch.randn(5, dsa.RING, dsa.IDX_DIM, generator=g).to(torch.bfloat16) for k in ("rik", "rig")}
    gr = torch.Generator().manual_seed(seed + 1 + rank)
    c["lat"] = (torch.randn(ntok, dsa.KV_LORA, generator=gr) * 0.5).to(torch.bfloat16)
    c["pk"] = torch.randn(ntok // dsa.KPOOL, dsa.IDX_DIM, generator=gr).to(torch.bfloat16)
    i32 = lambda v: torch.tensor(v, dtype=torch.int32)  # noqa: E731
    st = C - T if start is None else start
    assert st % dsa.KPOOL == 0 and st + T <= C, (st, C)
    return x, c, i32([2]), i32([S + rank]), i32([st]), i32([n_valid])


def t512_union_run_layout(f, w, inputs, own, dev):
    """Plan 1: run a compiled `_t512_union_region` (w: this rank's DSA layer weights on device) once on fresh device
    copies of the case's caches (the chunk writes them) -> (its outputs on the CPU, this rank's post-write stripe
    {lat, pk} on the CPU)."""
    import torch

    x, c, slots, base, start, n_valid = inputs
    cd = {k: v.to(dev, copy=True) for k, v in c.items()}
    out = f(x.to(dev), w, cd["lat"], cd["pk"], cd["rik"], cd["rig"], slots.to(dev), base.to(dev), start.to(dev),
            n_valid.to(dev), torch.tensor(own, dtype=torch.int32).to(dev), end=(start + (n_valid - 1).clamp(min=0)).to(dev))
    out = tuple(o.cpu() for o in out) if isinstance(out, tuple) else out.cpu()
    post = {k: cd[k].cpu() for k in ("lat", "pk")}
    del cd
    return out, post


def t512_union_cpu_colls(group, world: int):
    """Plan 1: (gather, total) over a TP group's gloo process group on CPU tensors: gather(t bf16 [n, even]) -> every
    rank's t (rank order; sent as int32 pairs: gloo has no 16-bit types), total(t fp32) -> the sum over the ranks."""
    import torch
    import torch.distributed as dist

    def gather(t):
        v = t.contiguous().view(torch.int32)
        out = [torch.empty_like(v) for _ in range(world)]
        dist.all_gather(out, v, group=group)
        return [o.view(t.dtype) for o in out]

    def total(t):
        dist.all_reduce(t, group=group)
        return t

    return gather, total


def _stripes_logical(stripes, page: int, cp: int):
    """The ranks' stripes [n, D] (rank order) of a CP-striped arena -> the logical-order arena [cp n, D] (logical page
    k cp + r = rank r's physical page k)."""
    import torch

    n, D = stripes[0].shape
    return torch.stack(stripes).view(cp, n // page, page, D).permute(1, 0, 2, 3).reshape(cp * n, D)


def t512_union_check(inputs, w_cpu, out, post, own, own_idx, rows, C: int, cp: int, rank: int, gather, total) -> dict:
    """Plan 1: one layout's debug outputs out = (y, own scores [2, P], mask at `rows`, mask at the own rows) against
    the CPU fp32 reference (`arena_case_run`'s checks) over the post-write context: the pooled keys of the request's
    pools (every rank's stripe), the latents of the tokens the sampled rows attend (and their own positions) from their
    owner rank (`total` of the owners' rows) -> {exact, finite, y (row -> rel), scores, latent, value}."""
    import torch
    import torch.nn.functional as F

    from merlin.serving.glm5_flash.neuron.ops import dsa

    x, _, _, _, start, n_valid = inputs
    st, nv = int(start[0]), int(n_valid[0])
    T, P, S = x.shape[1], C // dsa.KPOOL, dsa.stripe(cp)
    y, sc, sel_rows, sel_own = (o.float() for o in out)
    y = y.reshape(T, -1)
    sel_rows, sel_own = sel_rows > 0, sel_own > 0
    pk = _stripes_logical(gather(post["pk"]), dsa.PK_PAGE, cp)[S // dsa.KPOOL:S // dsa.KPOOL + P]
    chk_rows = [t for t in rows if t < nv]
    sel_of = {t: sel_rows[i] for i, t in enumerate(rows)}
    own_rows = [own[i] for i in own_idx]
    sel_of.update({t: sel_own[i] for i, t in enumerate(own_rows)})
    pos_of = {t: st + t for t in sel_of}
    toks = {t: dsa.token_mask(sel_of[t].view(1, 1, P), torch.tensor([[pos_of[t]]], dtype=torch.int32),
                              C)[0, 0].nonzero().flatten() for t in chk_rows}
    need = torch.unique(torch.cat(list(toks.values()) + [torch.tensor([st + t for t in chk_rows])]))
    lg = need + S  # logical arena tokens: page p on rank p % cp at physical page p // cp
    page = lg // dsa.ARENA_PAGE
    mine = page % cp == rank
    phys = (page // cp) * dsa.ARENA_PAGE + lg % dsa.ARENA_PAGE
    buf = torch.zeros(len(need), dsa.KV_LORA)
    buf[mine] = post["lat"][phys[mine]].float()
    lat = total(buf)  # every row from exactly one owner (exact)
    at = {int(v): i for i, v in enumerate(need.tolist())}
    wo = w_cpu["o"]
    wo = dsa.dequant(wo.w, wo.s, torch.float32) if isinstance(wo, dsa.Fp8W) else wo.float()
    yr, sr, lr, exact = {}, {}, {}, True
    for t in sorted(set(chk_rows) | set(own_rows)):
        q, latent, q_idx, _, _, wts = dsa.project(x[0, t].view(1, -1), w_cpu)
        if t in own_rows:  # the selection: the exact top-512 of the device's own scores; the scores vs fp32
            j = own_rows.index(t)
            pt = torch.tensor([[pos_of[t]]], dtype=torch.int32)
            exact &= bool(torch.equal(dsa.select_pools(sc[j].view(1, 1, P), pt, tie="lift")[0, 0], sel_of[t]))
            nvis = min((pos_of[t] + 1) // dsa.KPOOL, P)
            s_ref = (F.relu(torch.matmul(q_idx.to(torch.bfloat16).float(), pk[:nvis].float().t())
                            * (dsa.IDX_DIM ** -0.5)) * wts[..., None]).sum(1)[0]
            sr[t] = _rel(sc[j][:nvis], s_ref)
        if t in chk_rows:  # y over the device's selection; the row's latent write
            lsel = lat[[at[int(v)] for v in toks[t].tolist()]]
            q_lat = torch.einsum("hd,hdr->hr", q[0].float(), w_cpu["w_uk"].float()) * dsa.SCALE
            o = torch.einsum("hr,hvr->hv", torch.softmax(q_lat @ lsel.t(), -1) @ lsel, w_cpu["w_uv"].float())
            yr[t] = _rel(y[t], F.linear(o.reshape(1, -1), wo)[0])
            lr[t] = _rel(lat[at[st + t]], latent[0].float())
    finite = bool(torch.isfinite(y[:nv]).all() and torch.isfinite(sc).all())
    err = max(max(yr.values()), max(sr.values()) * 2.0, max(lr.values()))  # as `arena_case_run`
    return dict(exact=exact, finite=finite, y=yr, scores=max(sr.values()), latent=max(lr.values()),
                value=err if exact and finite else float("inf"))


def t512_union_case_run(C: int, cp: int, rank: int, w, w_cpu, compile_fn, dev, log, ag, rs, gather, total,
                        seed: int = 35000) -> float:
    """Plan 1: the T 512 whole-block layout and the strided row split it replaces at bucket C on this TP rank (every
    rank of the TP group runs it: collectives), each against the fp32 reference (`t512_union_check`) -> the worse
    layout's value (<= TOL passes; inf on a non-exact selection or a non-finite row); new vs old reported. w: this
    rank's DSA layer weights on device, w_cpu its CPU shard; gather / total: `t512_union_cpu_colls`."""
    import torch

    from merlin.serving.glm5_flash.neuron.ops import dsa

    T, nv = 512, T512_UNION_NV
    inputs = t512_union_case_inputs(C, cp, rank, seed + C)
    seg = "segmented" if C > dsa.CP_SEG_FROM_TOKENS else "flat"
    ys, res = {}, {}
    for name, own in t512_union_layouts(cp, rank).items():
        oi = T512_UNION_OWN_IDX[name]
        f = compile_fn(functools.partial(_t512_union_region, C=C, ag=ag, rs=rs, rows=T512_UNION_ROWS, own_idx=oi))
        out, post = t512_union_run_layout(f, w, inputs, own, dev)
        r = res[name] = t512_union_check(inputs, w_cpu, out, post, own, oi, T512_UNION_ROWS, C, cp, rank, gather,
                                         total)
        ys[name] = out[0].float().view(T, -1)
        log(f"selftest dsa_t512_union_c{C} {name} ({seg}, start {int(inputs[4])}, {nv} valid rows, rank {rank}): "
            f"selection exact on its own scores {r['exact']}, finite {r['finite']}, y rel max "
            f"{max(r['y'].values()):.3e}, scores rel max {r['scores']:.3e}, latent write rel max {r['latent']:.3e}: "
            f"{r['value']:.3e} (<= {TOL:g})")
        if not r["value"] <= TOL:
            log(f"selftest dsa_t512_union_c{C} {name} FAIL rank {rank}: y rel per row {r['y']}")
    y_n, y_o = ys["blocks"], ys["rowsplit"]
    errs = [_rel(y_n[t], y_o[t]) for t in range(nv)]
    log(f"selftest dsa_t512_union_c{C} new vs old (reported, not gated) rank {rank}: y bitwise "
        f"{bool(torch.equal(y_n[:nv], y_o[:nv]))}, rows differing {sum(e > 0 for e in errs)} of {nv}, max row rel "
        f"{max(errs):.3e}")
    return max(r["value"] for r in res.values())


def union_t_cases(ecfg, tp: int) -> dict:
    """Integration plan 7: dsa_union_t's cases {name: (T, C)}: for every prefill chunk T >= 1024 warmed on this engine
    (`settings.warm_shapes`) that the TP row split takes (`dsa.split_ok(T, tp)`), the largest flat bucket C it is warmed
    at (C <= CP_SEG_FROM_TOKENS) whose prefill takes the row-packed union form (`dsa.union_t_on(C)`); none without a
    CP-striped arena at tp (arena_cp == tp > 1)."""
    from merlin.serving.glm5_flash.neuron.ops import dsa

    from . import settings as _S

    if not getattr(ecfg, "arena_tokens", 0) or tp <= 1 or int(getattr(ecfg, "arena_cp", 1) or 1) != tp:
        return {}
    best = {}
    for kind, T, C, *_ in _S.warm_shapes(ecfg):
        if (kind == "prefill" and T >= 1024 and dsa.split_ok(T, tp) and dsa.union_t_on(C)
                and C <= dsa.CP_SEG_FROM_TOKENS and C > best.get(T, 0)):
            best[T] = C
    return {f"dsa_union_t_t{T}_c{C}": (T, C) for T, C in sorted(best.items(), reverse=True)}


def union_t_case_rows(T: int, own: list[int]) -> tuple[tuple[int, ...], tuple[int, int]]:
    """Integration plan 7: (the chunk rows whose y is checked: the first and last valid row of each 128-row block, the
    own-row indices of the exact-selection / scores check: the rank's first own row and its last valid one) at n_valid
    T - UNION_T_PAD."""
    nv = T - UNION_T_PAD
    rows = sorted({t for b in range(T // 128) for t in (128 * b, min(128 * b + 127, nv - 1)) if t < nv})
    return tuple(rows), (0, max(i for i, t in enumerate(own) if t < nv))


def union_debug_on(prof=None) -> bool:
    """Plan 15: does this profile run the union self-tests' debug sub-runs (Profile.union_debug; off when served)?"""
    from . import settings as _S

    return bool(getattr(prof or _S.profile(), "union_debug", False))


def union_row_frac(F: float | None = None) -> float:
    """Plan 15: the served-only check's row-fraction bound: max(5%, 3 x the emulated selection-mismatch fraction),
    capped at 20% (so a whole-chunk error, >= 90% of the rows, always fails)."""
    f = UNION_SERVED_EMULATED_FRAC if F is None else F
    return min(0.20, max(0.05, 3.0 * float(f)))


def union_ref_selection(inputs, w_cpu, post, own, own_idx, rows, C: int, cp: int, gather):
    """Plan 15: the CPU fp32 reference's own selection for `union_served_check` (the served region exposes none):
    each row's index scores over the post-write pooled keys (as `t512_union_check` scores its own rows) and their exact
    top-512 (tie "lift") -> (the own rows' scores [n, P], the mask at `rows`, the mask at the own rows), in the debug
    outputs' places. The same on every rank (the chunk and the gathered keys are): the check's gathers stay aligned."""
    import torch
    import torch.nn.functional as F

    from merlin.serving.glm5_flash.neuron.ops import dsa

    x, _, _, _, start, _ = inputs
    st, P, S = int(start[0]), C // dsa.KPOOL, dsa.stripe(cp)
    pk = _stripes_logical(gather(post["pk"]), dsa.PK_PAGE, cp)[S // dsa.KPOOL:S // dsa.KPOOL + P].float()

    def scores(t):
        _, _, q_idx, _, _, wts = dsa.project(x[0, t].view(1, -1), w_cpu)
        nvis = min((st + t + 1) // dsa.KPOOL, P)
        s = torch.zeros(P)
        s[:nvis] = (F.relu(torch.matmul(q_idx.to(torch.bfloat16).float(), pk[:nvis].t()) * (dsa.IDX_DIM ** -0.5))
                    * wts[..., None]).sum(1)[0]
        return s

    def mask(t, s):
        return dsa.select_pools(s.view(1, 1, P), torch.tensor([[st + t]], dtype=torch.int32), tie="lift")[0, 0]

    so = [scores(own[i]) for i in own_idx]
    sel_own = [mask(own[i], s) for i, s in zip(own_idx, so)]
    return torch.stack(so), torch.stack([mask(t, scores(t)) for t in rows]).float(), torch.stack(sel_own).float()


def cross_group_agree(digests: list, tp: int) -> dict:
    """Plan 15: the served union check's primary gate: digests holds one y digest per rank of the replica in rank
    order (group-major: rank = g x tp + t; None or absent = a rank without one); every TP position's digests must be
    present and equal across the DP groups. -> {ok, positions (those that disagree or miss one), groups}."""
    groups = max(1, -(-len(digests) // tp))
    bad = []
    for t in range(tp):
        ds = [digests[g * tp + t] if g * tp + t < len(digests) else None for g in range(groups)]
        if any(d is None for d in ds) or len(set(ds)) > 1:
            bad.append(t)
    return dict(ok=not bad, positions=bad, groups=groups)


def _world_gather(value) -> list:
    """Every rank's `value` over the replica's gloo world (worker.replica_gather's collective; one rank alone)."""
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()):
        return [value]
    out = [None] * dist.get_world_size()
    dist.all_gather_object(out, value)
    return out


def union_served_check(name: str, inputs, w_cpu, y, post, own, own_idx, rows, C: int, cp: int, rank: int, gather,
                       total, log, world_gather=None) -> float:
    """Plan 15: the served region's check with the debug sub-runs off (see UNION_SERVED_ROW_FRAC): y bitwise equal
    across the DP groups at this TP position (every rank's digest over `world_gather`, default the replica's gloo
    world: every rank of the replica must call it); finite y over the valid rows; the latent writes against the CPU
    fp32 reference (rel <= TOL); at most union_row_frac() of the checked valid rows off the reference (over its own
    selection) by more than UNION_SERVED_ROW_GROSS. Every row's y rel is logged.
    -> the latent rel (inf on a cross-group difference, a non-finite row or too many off rows).
    Plan 30: no longer the startup gate (`union_strict_check` is); kept for the plan-30 probe's control and tests."""
    import hashlib

    T = y.shape[0]
    nv = int(inputs[5][0])
    yv = y.view(T, -1)
    d = hashlib.blake2b(yv[:nv].float().contiguous().numpy().tobytes(), digest_size=16).hexdigest()
    xg = cross_group_agree((world_gather or _world_gather)(d), cp)
    ref = union_ref_selection(inputs, w_cpu, post, own, own_idx, rows, C, cp, gather)
    r = t512_union_check(inputs, w_cpu, (yv,) + ref, post, own, own_idx, rows, C, cp, rank, gather, total)
    ys = sorted(r["y"].values())
    off = sum(1 for v in ys if not v <= UNION_SERVED_ROW_GROSS)
    F = union_row_frac()
    ok = xg["ok"] and r["finite"] and off <= F * len(ys)
    tol = sum(1 for v in ys if not v <= TOL)
    log(f"selftest {name} (served only: Profile.union_debug off; rank {rank}, {nv} valid rows): y bitwise equal "
        f"across {xg['groups']} DP groups at every TP position {xg['ok']} (positions off {xg['positions']}); finite "
        f"{r['finite']}, latent write rel max {r['latent']:.3e}; y rel over the fp32 reference's own selection on "
        f"{len(ys)} rows: {off} > {UNION_SERVED_ROW_GROSS:g} (bound {F:.0%}: "
        f"{'ok' if off <= F * len(ys) else 'FAIL'}), {tol} > {TOL:g} (near-tie swaps: reported), per row "
        f"{[round(v, 5) for v in ys]}")
    return r["latent"] if ok else float("inf")


def union_seg_rows(sel_t, rows, P: int, row_tp: int):
    """Plan 10 (84aa6695's host unpack; plan 30: both union paths): the pool masks [len(rows), P] bool of chunk rows
    `rows` from a gathered row-packed mask sel_t [nblk * P (+ pad rows), 16] (`dsa.pack_rows_t` blocks; row_tp > 1:
    the TP ranks' `split_rows` blocks in rank order, chunk block k * row_tp + r at r * nblk / row_tp + k) -> bitwise
    those rows of `dsa.unpack_rows_t` + `dsa.split_unpermute` (CPU)."""
    import torch

    nblk = sel_t.shape[0] // P
    v = sel_t[:nblk * P].to(torch.int32).view(nblk, P, 16)
    nk = nblk // row_tp
    out = []
    for t in rows:
        cb, i = divmod(int(t), 128)
        out.append((v[(cb % row_tp) * nk + cb // row_tp, :, i // 8] >> (i % 8)) & 1)
    return torch.stack(out) > 0


def _union_front_region(x, w, lat, pk, rik, rig, slots, base, start, n_valid, own_rows, C, ag, rs, own_idx=(0,),
                        debug: bool = True, end=None):
    """Plan 30: the front-only selection graph of a dsa_union_t / dsa_union_seg case: `dsa.arena_forward` of the chunk
    with this TP rank's own rows (as `_t512_union_region`) with front_only -> (the row-packed pool mask as the TP
    all-gather leaves it [T / 128 * P, 16] bf16, the own rows' scores at own-row indices own_idx [len(own_idx), P] fp32:
    the fused front's debug instantiation, whose debug flag only moves its scores to an output). debug False (the
    probe's front kernel debug=0 control): the mask alone. The gather must be the chunk in rank order (row_tp = tp, no
    duplicated blocks: the TP split of a T >= 1024 chunk; checked when traced)."""
    from merlin.serving.glm5_flash.neuron.ops import dsa

    out = dsa.arena_forward(x, w, lat, pk, rik, rig, slots, base, start, n_valid, C, own_rows=own_rows,
                            mask_gather=ag, debug=debug, coll=(ag, rs), front_only=True, end=end)
    nr = own_rows.shape[0]
    if out["row_tp"] * nr != x.shape[1]:
        raise ValueError(f"front-only region: the gather is not the chunk in rank order (row_tp {out['row_tp']}, nr "
                         f"{nr}, T {x.shape[1]})")
    if not debug:
        return out["sel_t"]
    return out["sel_t"], out["scores"].reshape(nr, -1)[list(own_idx)]


def union_strict_eval(inputs, w_cpu, y, post, front, post_f, own, own_idx, rows, C: int, cp: int, rank: int, gather,
                      total, world_gather=None) -> dict:
    """Plan 30: main's strict check of a dsa_union_t / dsa_union_seg case on the served run's y (`_t512_union_region`)
    and post-write caches `post`, with the selection the front-only run (`_union_front_region`, on fresh copies of the
    same inputs) returned: front = (sel_t, the own rows' scores at own_idx), post_f its post-write caches.
    `t512_union_check` on (y, those scores, the masks of `rows` and of the own rows unpacked on the host by
    `union_seg_rows`): the own rows' masks the exact top-512 of their own scores, the scores and the latent writes vs the
    CPU fp32 reference, y vs the fp32 reference over the device's selection; and a digest of y's valid rows and sel_t
    equal across the DP groups at this TP position (`cross_group_agree` over `world_gather`, default the replica's gloo
    world: every rank of the replica calls it, after the TP group's gather / total of the check). The two runs'
    post-write caches are compared bitwise as information only (UNION_STRICT_TESTS): post_equal, post_diff = the
    differing elements per cache. -> t512_union_check's dict with value inf on a cross-group difference (check_value:
    the check's own), post_equal, post_diff, post_numel, cross_group, digest, own_rows."""
    import hashlib

    import torch

    from merlin.serving.glm5_flash.neuron.ops import dsa

    T = inputs[0].shape[1]
    nv = int(inputs[5][0])
    P = C // dsa.KPOOL
    row_tp = T // len(own)  # the TP split's gather: the chunk in rank order (`_union_front_region` checks it)
    sel_t, sc = front[0], front[1].float()
    own_rows = [own[i] for i in own_idx]
    yv = y.float().reshape(T, -1)
    out = (yv, sc, union_seg_rows(sel_t, rows, P, row_tp), union_seg_rows(sel_t, own_rows, P, row_tp))
    r = t512_union_check(inputs, w_cpu, out, post, own, own_idx, rows, C, cp, rank, gather, total)
    post_diff = {k: elements_differ(post[k], post_f[k]) for k in ("lat", "pk")}
    h = hashlib.blake2b(digest_size=16)
    h.update(yv[:nv].contiguous().numpy().tobytes())
    h.update(sel_t.contiguous().view(torch.int16).numpy().tobytes())
    d = h.hexdigest()
    xg = cross_group_agree((world_gather or _world_gather)(d), cp)
    value = r["value"] if xg["ok"] else float("inf")
    return dict(r, value=value, check_value=r["value"], post_equal=not any(post_diff.values()), post_diff=post_diff,
                post_numel={k: post[k].numel() for k in post_diff}, cross_group=xg, digest=d, own_rows=own_rows)


def elements_differ(a, b) -> int:
    """The elements of two CPU tensors whose bits differ (a shape or dtype mismatch: every element)."""
    import torch

    if a.dtype != b.dtype or a.shape != b.shape:
        return max(a.numel(), b.numel())
    dt = {8: torch.int64, 4: torch.int32, 2: torch.int16, 1: torch.uint8}[a.element_size()]
    return int((a.contiguous().view(-1).view(dt) != b.contiguous().view(-1).view(dt)).sum())


def union_strict_check(name: str, inputs, w_cpu, y, post, front, post_f, own, own_idx, rows, C: int, cp: int,
                       rank: int, gather, total, log, world_gather=None, times: dict | None = None) -> float:
    """Plan 30: `union_strict_eval`, logged (every checked row's y rel when it fails) and recorded in
    UNION_STRICT_LOG -> its value (<= TOL passes)."""
    t0 = time.monotonic()
    r = union_strict_eval(inputs, w_cpu, y, post, front, post_f, own, own_idx, rows, C, cp, rank, gather, total,
                          world_gather)
    tm = dict(times or {}, check=time.monotonic() - t0)
    xg, ys, pd, pn = r["cross_group"], r["y"], r["post_diff"], r["post_numel"]
    log(f"selftest {name} (strict, the front-only run's selection: nr {len(own)}, start {int(inputs[4][0])}, "
        f"{int(inputs[5][0])} valid rows, own rows {r['own_rows']}, rank {rank}): selection exact on its own scores "
        f"{r['exact']}, finite {r['finite']}, y rel max {max(ys.values()):.3e}, scores rel max {r['scores']:.3e}, "
        f"latent write rel max {r['latent']:.3e}: {r['check_value']:.3e}; post-write caches bitwise the served run's "
        f"{r['post_equal']} (information, not gated: elements differing lat {pd['lat']} of {pn['lat']}, pk "
        f"{pd['pk']} of {pn['pk']}); y and selection bitwise equal across {xg['groups']} DP groups at every TP "
        f"position {xg['ok']} (positions off {xg['positions']}); "
        + ", ".join(f"{k} {v:.1f} s" for k, v in tm.items()) + f": {r['value']:.3e} (<= {TOL:g})")
    if not r["value"] <= TOL:
        log(f"selftest {name} FAIL rank {rank}: y rel per row {ys}; scores rel max {r['scores']:.3e}")
    UNION_STRICT_LOG.append(dict(name=name, rank=rank, value=r["value"], check_value=r["check_value"],
                                 exact=r["exact"], finite=r["finite"], y={int(k): v for k, v in ys.items()},
                                 scores=r["scores"], latent=r["latent"], post_equal=r["post_equal"], post_diff=pd,
                                 cross_group=xg, digest=r["digest"], own_rows=r["own_rows"], seconds=tm))
    return r["value"]


def union_strict_case(name: str, reg, front, w, w_cpu, compile_fn, dev, log, inputs, own, own_idx, rows, C: int,
                      cp: int, rank: int, gather, total) -> float:
    """Plan 30: one strict union case: the served region `reg` and the front-only region `front` (each compiled with
    compile_fn and run once on fresh device copies of the case's caches, `t512_union_run_layout`), then
    `union_strict_check` -> its value."""
    t0 = time.monotonic()
    y_s, post_s = t512_union_run_layout(compile_fn(reg), w, inputs, own, dev)
    t1 = time.monotonic()
    fo, post_f = t512_union_run_layout(compile_fn(front), w, inputs, own, dev)
    t2 = time.monotonic()
    return union_strict_check(name, inputs, w_cpu, y_s, post_s, fo, post_f, own, own_idx, rows, C, cp, rank, gather,
                              total, log, times=dict(served=t1 - t0, front_only=t2 - t1))


def union_t_case_run(T: int, C: int, cp: int, rank: int, own: list[int], w, w_cpu, compile_fn, dev, log, ag, rs,
                     gather, total, seed: int = 36000, debug: bool = False) -> float:
    """Integration plan 7: one dsa_union_t case (see UNION_T_TESTS) on this TP rank (every rank of the TP group runs it:
    collectives). own: this rank's rows of the chunk as the engine gives them (`Engine._own_rows(T, C)`). Plan 30
    (debug False, every profile): the served region and the front-only selection region, `union_strict_case` (see
    UNION_STRICT_TESTS). debug (Profile.union_debug): the debug region against the fp32 reference
    (`t512_union_check`), then the served region's y against the same reference -> the worse value (<= TOL passes; inf
    on a non-exact selection or a non-finite row)."""
    import torch

    from merlin.serving.glm5_flash.neuron.ops import dsa

    nv = T - UNION_T_PAD
    assert dsa.split_ok(T, cp) and len(own) == T // cp and dsa.union_t_on(C) and C <= dsa.CP_SEG_FROM_TOKENS, (T, C)
    rows, oi = union_t_case_rows(T, own)
    inputs = t512_union_case_inputs(C, cp, rank, seed + C + T, n_valid=nv, T=T)
    name = f"dsa_union_t_t{T}_c{C}"
    reg = functools.partial(_t512_union_region, C=C, ag=ag, rs=rs)
    if not debug:  # plan 30: the served region, the front-only selection, main's strict check
        front = functools.partial(_union_front_region, C=C, ag=ag, rs=rs, own_idx=oi)
        return union_strict_case(name, reg, front, w, w_cpu, compile_fn, dev, log, inputs, own, oi, rows, C, cp, rank,
                                 gather, total)
    out, post = t512_union_run_layout(compile_fn(functools.partial(reg, rows=rows, own_idx=oi)), w, inputs, own, dev)
    r = t512_union_check(inputs, w_cpu, out, post, own, oi, rows, C, cp, rank, gather, total)
    y_s, post_s = t512_union_run_layout(compile_fn(reg), w, inputs, own, dev)  # the served instantiation (no debug)
    y_s = y_s.float().view(T, -1)
    rs_ = t512_union_check(inputs, w_cpu, (y_s,) + tuple(out[1:]), post_s, own, oi, rows, C, cp, rank, gather, total)
    bitwise = bool(torch.equal(y_s[:nv], out[0].float().view(T, -1)[:nv]))
    log(f"selftest {name} (nr {len(own)}, start {int(inputs[4])}, {nv} valid rows, rank {rank}): debug: selection "
        f"exact on its own scores {r['exact']}, finite {r['finite']}, y rel max {max(r['y'].values()):.3e}, scores rel "
        f"max {r['scores']:.3e}, latent write rel max {r['latent']:.3e}: {r['value']:.3e}; served: y rel max "
        f"{max(rs_['y'].values()):.3e}, finite {rs_['finite']}, bitwise the debug run's y {bitwise}: {rs_['value']:.3e} "
        f"(<= {TOL:g})")
    value = max(r["value"], rs_["value"])
    if not value <= TOL:
        log(f"selftest {name} FAIL rank {rank}: debug y rel per row {r['y']}; served y rel per row {rs_['y']}")
    return value


def union_seg_cases(ecfg, tp: int) -> dict:
    """Plan 10: dsa_union_seg's cases {name: (T, C)}: for every prefill chunk T >= 1024 warmed on this engine that the
    TP row split takes, the largest SEGMENTED bucket (C > CP_SEG_FROM_TOKENS) it is warmed at whose prefill takes the
    row-packed union form; none without a CP-striped arena at tp (as `union_t_cases`)."""
    from merlin.serving.glm5_flash.neuron.ops import dsa

    from . import settings as _S

    if not getattr(ecfg, "arena_tokens", 0) or tp <= 1 or int(getattr(ecfg, "arena_cp", 1) or 1) != tp:
        return {}
    best = {}
    for kind, T, C, *_ in _S.warm_shapes(ecfg):
        if (kind == "prefill" and T >= 1024 and dsa.split_ok(T, tp) and dsa.union_t_on(C)
                and C > dsa.CP_SEG_FROM_TOKENS and C > best.get(T, 0)):
            best[T] = C
    return {f"dsa_union_seg_t{T}_c{C}": (T, C) for T, C in sorted(best.items(), reverse=True)}


def union_seg_own_idx(own: list[int], n_valid: int) -> tuple[int, ...]:
    """Plan 10: the own-row indices of dsa_union_seg's selection / scores checks: UNION_SEG_OWN_FRAC of the rank's own
    rows and its last valid one (n_valid rows)."""
    nr = len(own)
    last = max(i for i, t in enumerate(own) if t < n_valid)
    return tuple(sorted({min(int(f * nr), last) for f in UNION_SEG_OWN_FRAC} | {last}))


def union_seg_front_check(out_f, out_t, own: list[int], own_idx, start: int, C: int) -> dict:
    """Plan 10: the fused front's selection against the torch front's on the checked own rows (the debug outputs
    (y, own scores, mask at rows, mask at own rows) of the two runs): per row equal, or differing only in pools whose
    torch-front score is within UNION_SEG_TIE x the row's max |score| of its k-th largest visible score (a near tie);
    -> {rows, equal, near_tie, mismatch, ok}."""
    import torch

    from merlin.serving.glm5_flash.neuron.ops import dsa

    P = C // dsa.KPOOL
    m_f, m_t = out_f[3].float() > 0, out_t[3].float() > 0
    s_t = out_t[1].float()
    eq = tie = bad = 0
    for j, i in enumerate(own_idx):
        if torch.equal(m_f[j], m_t[j]):
            eq += 1
            continue
        nvis = min((start + own[i] + 1) // dsa.KPOOL, P)
        d = (m_f[j] ^ m_t[j]).nonzero().flatten()
        s = s_t[j][:nvis]
        if nvis <= dsa.TOPK_POOLS or int(d.max()) >= nvis:  # every visible pool is selected: no tie can explain it
            bad += 1
            continue
        kth = torch.topk(s, dsa.TOPK_POOLS).values[-1]
        near = (s_t[j][d] - kth).abs() <= UNION_SEG_TIE * s.abs().max()
        if bool(near.all()):
            tie += 1
        else:
            bad += 1
    return dict(rows=len(own_idx), equal=eq, near_tie=tie, mismatch=bad, ok=bad == 0)


def union_seg_case_run(T: int, C: int, cp: int, rank: int, own: list[int], w, w_cpu, compile_fn, dev, log, ag, rs,
                       gather, total, seed: int = 37000, debug: bool = False) -> float:
    """Plan 10: one dsa_union_seg case (see UNION_SEG_TESTS) on this TP rank (every rank of the TP group runs it:
    collectives); own: this rank's rows of the chunk as the engine gives them (`Engine._own_rows(T, C)`). Plan 30
    (debug False, every profile): the served region and the front-only selection region, `union_strict_case` (see
    UNION_STRICT_TESTS). debug (Profile.union_debug): the debug and served runs (the fused front) and the torch front's
    run, each against the fp32 reference (`t512_union_check`), and the two fronts' selections on the checked own rows
    (`union_seg_front_check`) -> the worst run's value (<= TOL passes; inf on a non-exact selection, a non-finite row or
    a front mismatch)."""
    import torch

    from merlin.serving.glm5_flash.neuron.ops import dsa

    nv = T - UNION_T_PAD
    assert dsa.split_ok(T, cp) and len(own) == T // cp and dsa.union_t_on(C) and C > dsa.CP_SEG_FROM_TOKENS, (T, C)
    prev = dsa.PREFILL_FRONT_LONG  # (read before the first collective: every rank of the group sees the served value)
    rows, _ = union_t_case_rows(T, own)
    oi = union_seg_own_idx(own, nv)
    inputs = t512_union_case_inputs(C, cp, rank, seed + C + T, n_valid=nv, T=T)
    st = int(inputs[4])
    name = f"dsa_union_seg_t{T}_c{C}"
    reg = functools.partial(_t512_union_region, C=C, ag=ag, rs=rs)
    head = f"selftest {name} (nr {len(own)}, start {st}, {nv} valid rows, own rows {[own[i] for i in oi]}, rank {rank})"

    if not debug:  # plan 30: the served region, the front-only selection (fused front), main's strict check
        front = functools.partial(_union_front_region, C=C, ag=ag, rs=rs, own_idx=oi)
        return union_strict_case(name, reg, front, w, w_cpu, compile_fn, dev, log, inputs, own, oi, rows, C, cp, rank,
                                 gather, total)

    def summary(r):
        return (f"selection exact on its own scores {r['exact']}, finite {r['finite']}, y rel max "
                f"{max(r['y'].values()):.3e}, scores rel max {r['scores']:.3e}, latent write rel max "
                f"{r['latent']:.3e}: {r['value']:.3e}")

    t0 = time.monotonic()
    out, post = t512_union_run_layout(compile_fn(functools.partial(reg, rows=rows, own_idx=oi)), w, inputs, own, dev)
    t1 = time.monotonic()
    r = t512_union_check(inputs, w_cpu, out, post, own, oi, rows, C, cp, rank, gather, total)
    log(f"{head}: fused front, debug ({t1 - t0:.0f} s on device): {summary(r)}")
    t0 = time.monotonic()
    y_s, post_s = t512_union_run_layout(compile_fn(reg), w, inputs, own, dev)  # the served instantiation (no debug)
    t1 = time.monotonic()
    y_s = y_s.float().view(T, -1)
    rs_ = t512_union_check(inputs, w_cpu, (y_s,) + tuple(out[1:]), post_s, own, oi, rows, C, cp, rank, gather, total)
    bitwise = bool(torch.equal(y_s[:nv], out[0].float().view(T, -1)[:nv]))
    log(f"{head}: served ({t1 - t0:.0f} s on device): y rel max {max(rs_['y'].values()):.3e}, finite {rs_['finite']}, "
        f"bitwise the debug run's y {bitwise}: {rs_['value']:.3e}")
    dsa.PREFILL_FRONT_LONG = False  # the torch front (traced with the flag off; dynamo guards on it)
    try:
        assert not dsa.front_long_t_ok(len(own), C)
        t0 = time.monotonic()
        out_t, post_t = t512_union_run_layout(compile_fn(functools.partial(reg, rows=rows, own_idx=oi)), w, inputs,
                                              own, dev)
        t1 = time.monotonic()
    finally:
        dsa.PREFILL_FRONT_LONG = prev
    r_t = t512_union_check(inputs, w_cpu, out_t, post_t, own, oi, rows, C, cp, rank, gather, total)
    fr = union_seg_front_check(out, out_t, own, oi, st, C)
    y_f, y_t = out[0].float().view(T, -1), out_t[0].float().view(T, -1)
    y_ft = max(_rel(y_f[t], y_t[t]) for t in rows if t < nv)
    log(f"{head}: torch front ({t1 - t0:.0f} s on device): {summary(r_t)}; fused vs torch front: selections on "
        f"{fr['rows']} own rows equal {fr['equal']}, near ties {fr['near_tie']}, mismatches {fr['mismatch']}; y rel "
        f"max (reported) {y_ft:.3e}")
    value = max(r["value"], rs_["value"], r_t["value"]) if fr["ok"] else float("inf")
    if not value <= TOL:
        log(f"selftest {name} FAIL rank {rank}: debug y rel per row {r['y']}; served {rs_['y']}; torch front "
            f"{r_t['y']}; front check {fr}")
    return value


def _arena_region(x, w, lat, pk, rik, rig, slots, base, start, n_valid, C, n=1):
    """AgentX stage 0: `dsa.arena_forward` (debug: y, scores, pool mask) as one compiled region (no TP split)."""
    from merlin.serving.glm5_flash.neuron.ops import dsa

    out = dsa.arena_forward(x, w, lat, pk, rik, rig, slots, base, start, n_valid, C, n=n, debug=True)
    return out["y"], out["scores"], out["poolsel"].to(x.dtype)


def arena_case_inputs(kind: str, C: int, seed: int):
    """The arena self-test case: (x [B, T, 4096], host caches {lat, pk, rik, rig}, slots, base, start, n_valid, rows
    [(b, t)] of valid rows). prefill: one request (slot 2, base 4096) chunk of 2048 rows at C - 2048 with 2000 valid;
    decode: B 16 = 4 blocks of 4 rows (n 4): requests at slot 1 / base 2048 (rows at C - 7 ..) and slot 3 / base
    2048 + C (rows at C / 2 + 1 ..), blocks 2 and 3 dead (slot 0, base 0, n_valid 0). Every cache holds garbage."""
    import torch

    from merlin.serving.glm5_flash.neuron.ops import dsa

    g = torch.Generator().manual_seed(seed)
    ntok = 2048 + 2 * C if kind == "decode" else 4096 + C
    c = dsa.new_arena(ntok, 5)
    for k in c:
        c[k] = (torch.randn(c[k].shape, generator=g) * (0.5 if k == "lat" else 1.0)).to(torch.bfloat16)
    i32 = lambda v: torch.tensor(v, dtype=torch.int32)  # noqa: E731
    if kind == "prefill":
        T, nv = 2048, 2000
        x = torch.randn(1, T, dsa.HIDDEN, generator=g)
        x = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True))).to(torch.bfloat16)
        return x, c, i32([2]), i32([4096]), i32([C - T]), i32([nv]), [(0, t) for t in range(nv)]
    pa, pb = C - 7, C // 2 + 1
    slots = [1] * 4 + [3] * 4 + [0] * 8
    base = [2048] * 4 + [2048 + C] * 4 + [0] * 8
    start = [pa + r for r in range(4)] + [pb + r for r in range(4)] + [0] * 8
    nv = [1] * 8 + [0] * 8
    x = torch.randn(16, 1, dsa.HIDDEN, generator=g)
    x = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True))).to(torch.bfloat16)
    return x, c, i32(slots), i32(base), i32(start), i32(nv), [(b, 0) for b in range(8)]


def arena_case_run(name, kind, C, f, wd, w_cpu, dev, log, seed) -> float:
    """Run one arena case on device and check it (see ARENA_TESTS) -> rel err (inf on an exact-check failure)."""
    import torch

    from merlin.serving.glm5_flash.neuron.ops import dsa

    x, c, slots, base, start, nv, rows = arena_case_inputs(kind, C, seed)
    cd = {k: v.to(dev, copy=True) for k, v in c.items()}
    y, sc, sel = f(x.to(dev), wd, cd["lat"], cd["pk"], cd["rik"], cd["rig"], slots.to(dev), base.to(dev),
                   start.to(dev), nv.to(dev))
    y, sc, sel = y.cpu().float(), sc.cpu().float(), sel.cpu().float() > 0
    post = {k: v.cpu() for k, v in cd.items()}
    del cd
    B, T = x.shape[:2]
    P = C // 4
    sc = sc.reshape(B * T, P)
    sel = sel.reshape(B * T, P)
    pos = (start[:, None] + torch.arange(T, dtype=torch.int32)[None, :]).reshape(B * T)
    ok_rows = [b * T + t for b, t in rows]
    # 1. the selection is the exact top-512 of the device's own scores (valid rows)
    own = dsa.select_pools(sc[ok_rows].view(1, len(ok_rows), P), pos[ok_rows].view(1, -1))[0]
    exact = bool(torch.equal(own, sel[ok_rows]))
    finite = bool(torch.isfinite(y).all() and torch.isfinite(sc[ok_rows]).all())
    # 2. scores and output vs the CPU fp32 reference on sampled rows (the device's selection for the attention)
    pick = sorted(set([ok_rows[0], ok_rows[-1]] + ok_rows[:: max(1, len(ok_rows) // ARENA_ROWS)]))
    errs, serrs, lerrs = [], [], []
    for r in pick:
        b, t = divmod(r, T)
        bs = int(base[b])
        q, latent, q_idx, _, _, wts = dsa.project(x[b, t].view(1, -1), w_cpu)
        lat_ctx = post["lat"][bs:bs + C]
        pk_ctx = post["pk"][bs // 4:bs // 4 + P]
        s_ref = (torch.nn.functional.relu(torch.matmul(q_idx.to(torch.bfloat16).float(), pk_ctx.float().t())
                                          * (dsa.IDX_DIM ** -0.5)) * wts[..., None]).sum(1)[0]
        serrs.append(_rel(sc[r], s_ref))
        tm = dsa.token_mask(sel[r].view(1, 1, P), pos[r].view(1, 1), C)[0, 0]
        q_lat = torch.einsum("hd,hdr->hr", q[0].float(), w_cpu["w_uk"].float()) * dsa.SCALE
        lg = (q_lat @ lat_ctx.float().t()).masked_fill(~tm[None], float("-inf"))
        o = torch.einsum("hr,hvr->hv", torch.softmax(lg, -1) @ lat_ctx.float(), w_cpu["w_uv"].float())
        wo = w_cpu["o"]
        wo = dsa.dequant(wo.w, wo.s, torch.float32) if isinstance(wo, dsa.Fp8W) else wo.float()
        y_ref = torch.nn.functional.linear(o.reshape(1, -1), wo)[0]
        errs.append(_rel(y.reshape(B * T, -1)[r], y_ref))
        lerrs.append(_rel(post["lat"][bs + int(pos[r])].float(), latent[0].float()))  # the latent write
    err = max(max(errs), max(serrs) * 2.0, max(lerrs))
    score = err if exact and finite else float("inf")
    log(f"selftest {name} ({kind}, C {C}, {len(ok_rows)} valid rows, {len(pick)} reference rows): selection exact on "
        f"its own scores {exact}, finite {finite}, y rel max {max(errs):.3e}, scores rel max {max(serrs):.3e}, latent "
        f"write rel max {max(lerrs):.3e}, selected per row {float(sel[ok_rows].sum(1).float().mean()):.0f}: "
        f"{score:.3e} (<= {TOL:g})")
    return score


# ---------------------------------------------------------------------------------------------- the latency layout


L64_MOE_LAYER, L64_KDA_LAYER = 3, 4
L64_ROWS_CASES = (2, 4)  # the multi-row latency decode's row buckets (every l64 profile runs them)
L64_MOE_SEEDS = (11, 12, 13)
L64_KDA_ROWS = (1, 2, 4, 8)
L64_KDA_SLOTS = 17
# l64_dsa: rows -> the steps of its case, each the positions of the step's rows (None: a padded row, slot 0, n_valid
# 0), grouped into one case per served shape (rows, the bucket `L64Decode.bucket` serves the step's last position at).
# One row at C 4096: C1's first decode after a 2930-token prefill (732 visible pools, the top 512: glm-8k1k-c1 j5's
# isolation prompts) and the pool it completes, exactly 512 / 513 visible pools, the bucket's last position; at C 9216
# (cmax): the first decode after a pool-aligned 8192-token chunk and mid-pool, a long row, the last position. 2 and 4
# rows (every l64 profile runs them, as l64_moe's R cases) at C 9216: rows at every pool phase, 512 visible
# pools, the first pool, a padded row.
L64_DSA_STEPS = {
    1: [[2930], [2931], [2048], [2051], [4095], [8192], [8195], [8999], [9215]],
    2: [[2930, 9215], [8194, 2047]],
    4: [[2930, 2931, 6146, 9215], [3, 4099, 8193, None]],
}


def l64_slice_fp32(ck, layer: int, e, rank: int):
    """The fp32 (gate [32, H], up [32, H], down [H, 32]) of k-64 slice `rank` (features [32 rank, 32 rank + 32)) of
    routed expert e (int) or the shared expert ("shared") of `layer`: the latency loader's checkpoint slices
    (`l64.slice64_weights`) dequantized by their block scales (no packed layout)."""
    from merlin.serving.glm5_flash.neuron.engine import l64 as L64M

    p = f"layers.{layer}.mlp." + ("shared_experts." if e == "shared" else f"experts.{e}.")
    g, u, d = L64M.slice64_weights(ck, p, 32 * rank)
    return (g.w.float() * g.s.repeat_interleave(128, 1), u.w.float() * u.s.repeat_interleave(128, 1),
            d.w.float() * d.s.repeat_interleave(128, 0))


def l64_moe_reference(x, slices: dict, wts, ids):
    """fp32 CPU reference of a rank's latency MoE partial [R, H]: per row its 8 routed experts' slices (weights wts
    [R, 8], expert ids [R, 8]) and the shared slice (weight 1): gate / up fp32 sums, the clamped SwiGLU x weight rounded
    once to bf16 (as the kernel), the down slice, fp32 accumulation. slices: expert (or "shared") -> l64_slice_fp32."""
    import torch

    xf = x.float()
    y = torch.zeros(x.shape[0], xf.shape[1])
    for r in range(x.shape[0]):
        items = [(int(e), float(w)) for e, w in zip(ids[r], wts[r])] + [("shared", 1.0)]
        for e, w in items:
            G, U, D = slices[e]
            h = torch.nn.functional.silu((xf[r:r + 1] @ G.t()).clamp(max=10.0)) * (xf[r:r + 1] @ U.t()).clamp(-10.0, 10.0)
            y[r:r + 1] += (h * w).to(torch.bfloat16).float() @ D.t()
    return y


def _l64_moe_region(x, gkp, bias, tab):
    """The 1-row latency MoE (`moe_slice.route_slice64_partial`: the router fused into the packed slice kernel)."""
    from merlin.serving.glm5_flash.neuron.ops import moe_slice as MS

    return MS.route_slice64_partial(x, gkp, bias, tab)


def _l64_moe_rows_region(x, gate, bias, tab):
    """The R-row latency MoE (`l64._ffn_partial`: the torch router, one (row, expert) item per routed pair + the shared
    slice, the packed slice kernel)."""
    from merlin.serving.glm5_flash.neuron.engine import l64 as L64M

    return L64M._ffn_partial(x, {"gate": gate, "bias": bias, "tab": tab})


def _l64_moe_route_rows_region(x, gkp, bias, tab):
    """An MTP decoder's R-row MoE (`moe_slice.route_rows_parts`: the fused router + packed slice kernel for R rows) ->
    the raw parts [2, 128, 32 R]."""
    from merlin.serving.glm5_flash.neuron.ops import moe_slice as MS

    return MS.route_rows_parts(x, gkp, bias, tab)


def _l64_moe_route_one_region(x, gkp, bias, tab):
    """The 1-row fused kernel's raw parts [2, 128, 32] (`moe_slice.route_parts`, the 1-row decode's MoE)."""
    from merlin.serving.glm5_flash.neuron.ops import moe_slice as MS

    return MS.route_parts(x, gkp, bias, tab)


L64_MOE_ROWS_CASES = ((2, 31), (4, 32), (4, 33), (4, None))  # (rows, seed; None: zero rows + one random row)


def l64_moe_rows_cases(w, dev, norm_w, log, compile_fn=None) -> list[Case]:
    """l64_moe (an MTP decoder): the fused router + slice kernel for R rows its verify and MTP layer run
    (`moe_slice.route_rows_parts`) against the 1-row fused kernel (`route_parts`) on each row alone, on this rank's
    layer-3 slice table: 0 if every row's raw parts are bitwise equal, else inf."""
    import torch

    from merlin.serving.glm5_flash.neuron import runtime as rt
    from merlin.serving.glm5_flash.neuron.ops import moe_slice as MS

    comp = compile_fn or rt.compile
    f_rows, f_one = comp(_l64_moe_route_rows_region), comp(_l64_moe_route_one_region)

    def case(R, seed):
        def fn():
            if seed is None:
                x = torch.cat([torch.zeros(R - 1, 4096, dtype=torch.bfloat16), _normed_rows(1, 4096, 34, norm_w)])
            else:
                x = _normed_rows(R, 4096, seed, norm_w)
            a = f_rows(x.to(dev), w["gkp"], w["bias"], w["tab"]).cpu().view(2, 128, 32, R)
            bad = [r for r in range(R)
                   if not bits_equal(a[..., r].contiguous(),
                                     f_one(x[r:r + 1].to(dev), w["gkp"], w["bias"], w["tab"]).cpu())]
            log(f"l64_moe rows R {R} seed {seed}: rows differing bitwise from the 1-row kernel {bad}")
            return 0.0 if not bad else float("inf")
        return fn

    return [Case(f"l64_moe_rows_r{R}_{s if s is not None else 'zero'}", "l64_moe", case(R, s))
            for R, s in L64_MOE_ROWS_CASES if MS.rows_ok(R)]


def _l64_kda_region(x, w, conv_pool, ssm_pool, slots):
    """The latency layout's KDA decode (`kda_hl2.ip_kernel`: stage A in place at Hl 2) as one region, + yin. CONTRACT as
    `kda.kda_decode_in_place`: the pools are not read after the kernel in this region. -> (partial, yin)."""
    import torch

    from merlin.serving.glm5_flash.neuron.ops import kda
    from merlin.serving.glm5_flash.neuron.ops.kda_hl2 import ip_kernel

    parts, yq, yinx = ip_kernel()[kda.DECODE_PROGS](*kda.decode_fused_args(x, w, conv_pool, ssm_pool, slots))
    return kda.sum_parts(parts).contiguous(), torch.cat([yq, yinx], dim=1).contiguous()


def l64_dsa_inputs(pos: list, S: int, cmax: int, seed: int, ape, pk_dtype=None):
    """Host inputs of an l64_dsa step (the contract of `dsa_case_inputs`): row i at position pos[i] in slot i + 1 (None:
    a padded row, slot 0 at position 0, n_valid 0), random bf16 caches lat / ik / ig [S, cmax, .] (stale data past each
    row's position), the pooled-key cache (pk_dtype, default the served `dsa.pk_dtype()`) holding pool_keys of every
    complete pool before the step and garbage elsewhere (the open pool included)."""
    import torch

    from merlin.serving.glm5_flash.neuron.ops import dsa

    g = torch.Generator().manual_seed(seed)
    c = dsa.new_cache(S, cmax, pooled=True)
    for k in ("lat", "ik", "ig"):
        c[k] = (torch.randn(c[k].shape, generator=g) * (2.0 if k == "ig" else 1.0)).to(torch.bfloat16)
    c["pk"] = (torch.randn(S, cmax // dsa.KPOOL, dsa.IDX_DIM, generator=g) * 50.0).to(pk_dtype or dsa.pk_dtype())
    slots, start, nval = [], [], []
    for i, p in enumerate(pos):
        s = 0 if p is None else i + 1
        slots.append(s)
        start.append(p or 0)
        nval.append(int(p is not None))
        nc = (p or 0) // dsa.KPOOL
        if nc:
            c["pk"][s, :nc] = dsa.pool_keys(c["ik"][s:s + 1, :nc * 4], c["ig"][s:s + 1, :nc * 4], ape)[0]
    B = len(pos)
    x = _normed_rows(B, dsa.HIDDEN, seed + 1).view(B, 1, dsa.HIDDEN)
    i32 = lambda v: torch.tensor(v, dtype=torch.int32)  # noqa: E731
    return x, c, i32(slots), i32(start), i32(nval)


def _l64_dsa_region(x, w, lat, ik, ig, pk, slots, start, n_valid, C):
    """The latency layout's DSA decode attention as `l64._dsa` runs it (`dsa_forward` with the pooled-key cache and the
    attention kernel `l64.dsa_decode_kernel` picks for the row count) + dsa_b8's debug outputs (scores, pool selection)."""
    from merlin.serving.glm5_flash.neuron.engine import l64 as L64M
    from merlin.serving.glm5_flash.neuron.ops import dsa

    out = dsa.dsa_forward(x, w, lat, ik, ig, slots, start, n_valid, C, debug=True, pk=pk,
                          decode_kernel=L64M.dsa_decode_kernel(x.shape[0]))
    return out["y"].contiguous(), out["scores"].contiguous(), out["poolsel"].to(x.dtype).contiguous()


def l64_cases(eng, log, compile_fn=None, ck=None) -> list[Case]:
    """The latency layout's kernels on this rank's latency shard (`eng.l64`), CPU references from the checkpoint:
      l64_moe  (layer 3) 1 row, 3 seeds: the router fused into the packed k-64 slice kernel vs the fp32 reference of the
               rank's slices of the fp32 router's 8 experts + the shared expert (`l64_moe_reference`); R 2 and 4: the
               multi-row path (`l64._ffn_partial`) vs the per-row reference, inf unless every row is bitwise the same
               with the rows rolled (another position) and with its batch mates replaced (row isolation); with MTP
               also the fused rows kernel the verify runs, every row bitwise the 1-row kernel's
               (`l64_moe_rows_cases`)
      l64_kda  (layer 4, B 1 / 2 / 4 / 8) the Hl-2 fused KDA decode kernel in place (`kda_hl2.ip_kernel`) vs the
               compiled torch decode block from its yin (`kda_decode_vs_torch_check`, score <= 1), on the rank's TP32
               shard; inf if a slot outside the batch changed. The kernel's pool writes are hidden from torch, so a
               read of the pools does not wait for the launch that writes them: the pools are read back only after
               `runtime.wait` on its output (glm-8k1k-c1 j4: read first, B 8 saw unwritten conv slots on 23 / 64 ranks)
      l64_dsa  (layer 3, 1 / 2 / 4 rows: `L64_DSA_STEPS`, one case per served shape) the latency DSA decode attention
               (`_l64_dsa_region`: the served pooled-key cache dtype, the NKI front it selects and the kernel l64
               serves the row count with) on the rank's TP32 shard (Hl 2) vs the fp32 reference
               (`dsa_check`, as dsa_b8: the selection the exact top 512 of the device's scores; scores and y rel
               err); the engine's dsa_b8 / dsa_b16 run the TP8 shard (Hl 8) at 8 / 16 rows only (glm-8k1k-c1 j5)
      l64_mhc  (1 row, the decode's in-kernel sums: `l64._gather`) the gather kernels at N 1 (`l64_mhc_cases`), a
               64-rank collective: every rank of the launch runs it after the same cases; with MTP also at the
               verify's N = k + 1 rows
      mtp_kda  (with MTP, layer 4, B = k + 1) the verify's KDA chain kernel (rows of one request from input slot 3,
               snapshots into slots 5, 9, 7, 11, ...) vs B sequential one-row in-place calls on a copy of the pools
               (the 1-row decode's kernel, slot 3): the rows whose partial, conv or ssm snapshot differs bitwise, + 1
               if the input slot changed (0 passes)
    compile_fn: how a region is compiled (default `runtime.compile`; CPU tests pass the identity)."""
    import torch

    from merlin.serving.glm5_flash.neuron import runtime as rt
    from merlin.serving.glm5_flash.neuron.engine import l64 as L64M
    from merlin.serving.glm5_flash.neuron.ops import dsa, kda
    from merlin.serving.glm5_flash.neuron.ops import moe_slice as MS
    from merlin.serving.glm5_flash.neuron.ops.common import to_device

    if compile_fn is None:
        compile_fn = rt.compile
    if ck is None:
        from merlin.serving.glm5_flash.reference.weights import Checkpoint

        ck = Checkpoint(eng.cfg.model_dir)
    L64 = eng.l64
    dev, rank = L64.dev, L64.rank
    w = L64.w[L64_MOE_LAYER]["ffn"]
    gate, bias = w["gate"].cpu().float(), w["bias"].cpu().float()
    norm_w = ck.get(f"layers.{L64_MOE_LAYER}.post_attention_layernorm.weight")
    f_one, f_rows = compile_fn(_l64_moe_region), compile_fn(_l64_moe_rows_region)
    slices = {}

    def reference(x):
        wts, ids = MS.route(x, gate, bias)
        for e in [int(e) for e in ids.flatten()] + ["shared"]:
            if e not in slices:
                slices[e] = l64_slice_fp32(ck, L64_MOE_LAYER, e, rank)
        return l64_moe_reference(x, slices, wts, ids)

    def moe_case(seed):
        def fn():
            x = _normed_rows(1, 4096, seed, norm_w)
            y = f_one(x.to(dev), w["gkp"], w["bias"], w["tab"]).cpu()
            rel = _rel(y, reference(x))
            log(f"l64_moe 1 row seed {seed}: rel {rel:.3e}")
            return rel
        return fn

    def moe_rows_case(R, seed):
        def fn():
            x = _normed_rows(R, 4096, seed, norm_w)
            run = lambda xx: f_rows(xx.to(dev), w["gate"], w["bias"], w["tab"]).cpu()  # noqa: E731
            y, y_roll = run(x), run(torch.roll(x, 1, 0))
            y_mates = run(torch.cat([x[:1], _normed_rows(R - 1, 4096, seed + 100, norm_w)]))
            iso = all(bits_equal(y_roll[(r + 1) % R], y[r]) for r in range(R)) and bits_equal(y_mates[0], y[0])
            rel = _rel(y, reference(x))
            log(f"l64_moe R {R}: rel {rel:.3e}, rows isolated (rolled, mates replaced): {iso}")
            return rel if iso else float("inf")
        return fn

    cases = [Case(f"l64_moe_s{s}", "l64_moe", moe_case(s)) for s in L64_MOE_SEEDS]
    cases += [Case(f"l64_moe_r{R}", "l64_moe", moe_rows_case(R, 20 + R)) for R in L64_ROWS_CASES]
    if L64.mtp:  # the fused rows kernel an MTP decoder's verify runs (`l64._ffn_partial`)
        cases += l64_moe_rows_cases(w, dev, norm_w, log, compile_fn)

    w_kda = kda.shard_kda(ck, L64_KDA_LAYER, rank % L64M.TP, L64M.TP)
    wd = to_device(w_kda, dev)
    norm_k = ck.get(f"layers.{L64_KDA_LAYER}.input_layernorm.weight")
    f_kda, f_ref = compile_fn(_l64_kda_region), compile_fn(_kda_decode_torch_region)

    def kda_case(B):
        def fn():
            x, cp, sp, sl = kda_decode_vs_torch_inputs(B, 2, L64_KDA_SLOTS, seed=600 + B, norm_w=norm_k)
            cpd, spd = cp.to(dev, copy=True), sp.to(dev, copy=True)
            part, yin = f_kda(x.to(dev), wd, cpd, spd, sl.to(dev))
            rt.wait(part)  # the launch done before its (hidden) pool writes are read back
            cpi, spi = cpd.cpu(), spd.cpu()
            idx = sl.long()
            nk = [part.cpu(), cpi[idx], spi[idx], yin.cpu()]
            rest = torch.ones(L64_KDA_SLOTS, dtype=torch.bool)
            rest[idx] = False
            untouched = bits_equal(cpi[rest], cp[rest]) and bits_equal(spi[rest], sp[rest])
            r = f_ref(x.to(dev), yin, wd, cp.to(dev, copy=True), sp.to(dev, copy=True), sl.to(dev))
            rf = [t.cpu() for t in r]
            inproj = inproj_check(nk[3], rf[3], x, w_kda["w_in"])
            score, d = kda_decode_vs_torch_check([t.float() for t in nk[:3]], [t.float() for t in rf[:3]], inproj)
            if not d["conv_equal"]:  # which rows, and did they keep the slot's old taps (an unwritten slot)
                bad = [b for b in range(B) if not torch.equal(nk[1][b], rf[1][b])]
                d["conv_rows_differ"] = bad
                d["conv_rows_old"] = [b for b in bad if torch.equal(nk[1][b], cp[idx[b]])]
            log(f"l64_kda B {B}: {d}, slots outside the batch unchanged {untouched}")
            return score if untouched else float("inf")
        return fn

    cases += [Case(f"l64_kda_b{B}", "l64_kda", kda_case(B)) for B in L64_KDA_ROWS]

    w_dsa = dsa.shard_dsa(ck, LAYER, rank % L64M.TP, L64M.TP)  # CPU copy of exactly this rank's latency shard
    wd_dsa = L64.w[LAYER]["attn"]
    f_dsa = {}

    def dsa_case(B, C, steps):
        def fn():
            if (B, C) not in f_dsa:
                f_dsa[B, C] = compile_fn(functools.partial(_l64_dsa_region, C=C))
            worst = 0.0
            for i, pos in enumerate(steps):
                x, c, sl, st, nv = l64_dsa_inputs(pos, max(L64.S, B + 1), L64.cmax, 7000 + 97 * B + 13 * i,
                                                  w_dsa["idx_ape"])
                cd = {k: v.to(dev) for k, v in c.items()}
                y, sc, sel = f_dsa[B, C](x.to(dev), wd_dsa, cd["lat"], cd["ik"], cd["ig"], cd["pk"], sl.to(dev),
                                         st.to(dev), nv.to(dev))
                y, sc, sel = y.cpu().float(), sc.cpu().float(), sel.cpu().float()
                del cd
                err = dsa_check(x, c, sl, st, nv, C, y, sc, sel, w_dsa)
                log(f"l64_dsa B {B} C {C} positions {pos}: selected pools {sel.view(B, -1).sum(1).int().tolist()}, "
                    f"{err:.3e}")
                worst = max(worst, err)
            return worst
        return fn

    shapes = {}  # (rows, bucket) -> steps
    for B, steps in L64_DSA_STEPS.items():
        for pos in steps:
            last = max(p for p in pos if p is not None)
            if last < L64.cmax:
                shapes.setdefault((B, L64.bucket(last)), []).append(pos)
    cases += [Case(f"l64_dsa_b{B}_c{C}", "l64_dsa", dsa_case(B, C, st)) for (B, C), st in shapes.items()]
    if L64.mtp:  # the MTP verify's KDA chain kernel at its k + 1 rows
        cases.append(Case(f"mtp_kda_chain_b{L64.k + 1}", "mtp_kda",
                          mtp_kda_case(wd, norm_k, L64.k + 1, dev, log, compile_fn)))
    if L64M.gather_on() and eng.ecfg.l64_rows == 1:  # the R > 1 decode runs the fused20 kernels (mhc_norm_vs_torch)
        ns = (1, L64.k + 1) if L64.mtp else (1,)  # (MTP: the verify's k + 1 rows run the gather kernels too)
        cases += l64_mhc_cases(L64.w[LAYER]["hc"], log, compile_fn=compile_fn, rank=rank, ns=ns)
    return cases


def _l64_kda_chain_region(x, w, conv, ssm, slot_in, slots_out):
    """The MTP verify's chain-mode KDA kernel (in place: nothing reads the pools after it) -> the rank's fp32 partial."""
    from merlin.serving.glm5_flash.neuron.ops import kda
    from merlin.serving.glm5_flash.neuron.ops.kda_hl2 import chain_args, chain_kernel

    parts, _yq, _yx = chain_kernel()[kda.DECODE_PROGS](*chain_args(x, w, conv, ssm, slot_in, slots_out))
    return kda.sum_parts(parts)


def _l64_kda_ip1_region(x, w, conv, ssm, slots):
    """The 1-row latency decode's in-place KDA kernel (stage A, Hl 2) -> the rank's fp32 partial."""
    from merlin.serving.glm5_flash.neuron.ops import kda
    from merlin.serving.glm5_flash.neuron.ops.kda_hl2 import ip_kernel

    parts, _yq, _yx = ip_kernel()[kda.DECODE_PROGS](*kda.decode_fused_args(x, w, conv, ssm, slots))
    return kda.sum_parts(parts)


MTP_KDA_SLOTS, MTP_KDA_IN = 16, 3  # the case's pool slots and input slot
MTP_KDA_OUTS = (5, 9, 7, 11, 13, 15, 4, 6)  # row b's snapshot slot (non-monotone: a misordered store shows)


def mtp_kda_case(wd, norm_w, B: int, dev, log, compile_fn=None):
    """mtp_kda (see `l64_cases`): -> the number of rows whose partial, conv snapshot or ssm snapshot differs bitwise
    from B sequential one-row calls, + 1 if the chain changed its input slot."""
    def fn():
        import torch

        from merlin.serving.glm5_flash.neuron import runtime as rt

        comp = compile_fn or rt.compile
        outs = list(MTP_KDA_OUTS[:B])
        x, cp, sp, _ = kda_decode_vs_torch_inputs(B, 2, MTP_KDA_SLOTS, seed=900 + B, norm_w=norm_w)
        f1, fc = comp(_l64_kda_ip1_region), comp(_l64_kda_chain_region)
        cs, ss = cp.to(dev, copy=True), sp.to(dev, copy=True)
        sl = torch.tensor([MTP_KDA_IN], dtype=torch.int32).to(dev)
        ref_p, snaps = [], []
        for b in range(B):  # row b continues row b - 1's state in slot MTP_KDA_IN
            p1 = f1(x[b:b + 1].to(dev), wd, cs, ss, sl)
            rt.wait(p1)  # (the kernel's pool writes are hidden from torch: read the pools after its output)
            ref_p.append(p1.cpu())
            snaps.append((cs.cpu()[MTP_KDA_IN].clone(), ss.cpu()[MTP_KDA_IN].clone()))
        cc, sc = cp.to(dev, copy=True), sp.to(dev, copy=True)
        p = fc(x.to(dev), wd, cc, sc, sl, torch.tensor(outs, dtype=torch.int32).to(dev))
        rt.wait(p)
        p, cch, sch = p.cpu(), cc.cpu(), sc.cpu()
        bad = [b for b in range(B) if not (bits_equal(p[b:b + 1], ref_p[b]) and bits_equal(cch[outs[b]], snaps[b][0])
                                           and bits_equal(sch[outs[b]], snaps[b][1]))]
        kept = bits_equal(cch[MTP_KDA_IN], cp[MTP_KDA_IN]) and bits_equal(sch[MTP_KDA_IN], sp[MTP_KDA_IN])
        rel = max(float((p[b:b + 1] - ref_p[b]).norm() / ref_p[b].norm()) for b in range(B))
        log(f"mtp_kda B {B}: rows differing bitwise {bad}, max partial rel {rel:.3e}, input slot kept {kept}")
        return float(len(bad) + (0 if kept else 1))
    return fn


def _l64_mhc_region(streams, y, y3, w_a, nw_a, w_b, nw_b, own, n_b: int):
    """`_mhc_norm_region` with the latency decode's 1-row mHC kernels: the entry (block a's hc_pre_norm, its Sinkhorn
    deferred), the boundary kernel (its in-kernel sum over ranks 0..n_b-1, block a's Sinkhorn and hc_post, block b's
    hc_pre_norm), the block end (sum over all 64 ranks, block b's Sinkhorn and hc_post). One rank per summed group
    contributes y / y3 and every other rank zeros (own [2]: 1.0 where rank % n_b == 0, and on rank 0), so every
    in-kernel sum is y exactly; the coefficients returned are `comb20` of the z kernels' logits (the Sinkhorn the
    kernels run in-kernel must match them: the streams are checked bitwise against hc_post on these coefficients)."""
    import torch

    from merlin.serving.glm5_flash.neuron.ops import mhc_l64_nki as ML

    zero = torch.zeros((), dtype=y.dtype, device=y.device)
    py, py3 = torch.where(own[0:1] > 0, y, zero), torch.where(own[1:2] > 0, y3, zero)
    h, cfz = ML.pre_norm_z(streams, w_a, nw_a, MHC_NORM_EPS)
    s2, h2, cfz2 = ML.gpost_pre_norm_z(py, streams, cfz, w_b, nw_b, n_b, MHC_NORM_EPS)
    s3 = ML.gpost(py3, s2, cfz2, ML.WORLD)
    cf, cf2 = ML.comb20(cfz), ML.comb20(cfz2)
    return h.contiguous(), cf.contiguous(), s2.contiguous(), h2.contiguous(), cf2.contiguous(), s3.contiguous()


def l64_mhc_cases(hcd, log, compile_fn=None, w_cpu=None, dev=None, rank: int = 0, ns=(1,)) -> list[Case]:
    """l64_mhc (N in ns: 1, and the MTP verify's k + 1; attn -> ffn and ffn -> attn): the latency decode's mHC kernels
    with their in-kernel sums (N > 1: the column-block-major all-reduce buffer, the spread Sinkhorn)
    (`_l64_mhc_region`; the attention site sums ranks 0..31, the FFN site all 64) checked as mhc_norm_vs_torch checks
    the engine's (`mhc_norm_check` against the round-4 kernels on the production's intermediate inputs and the fp32
    reference; inf on any exact check), on layer LAYER's mHC weights (`hcd`: the device set; `w_cpu`: its CPU copy,
    else from the checkpoint). A 64-rank collective: every rank of the launch runs the same cases in the same order."""
    import functools

    import torch

    from merlin.serving.glm5_flash.neuron.engine import l64 as L64M
    from merlin.serving.glm5_flash.neuron.ops import mhc
    from merlin.serving.glm5_flash.neuron.ops import mhc_l64_nki as ML

    if compile_fn is None:
        from merlin.serving.glm5_flash.neuron import runtime as rt

        compile_fn = rt.compile
    ML.pre_norm_z_kernel()  # every wrap_nki caller outside the traced regions
    ML.comb20_kernel()
    for n in (L64M.TP, L64M.WORLD):
        ML.gather_kernels(n)
    if w_cpu is None:
        from merlin.serving.glm5_flash.reference.config import TextConfig
        from merlin.serving.glm5_flash.reference.weights import Checkpoint

        w_cpu = mhc.shard_hc(Checkpoint(TextConfig.from_model_dir().model_dir), LAYER)
    if dev is None:
        dev = hcd["in_norm"].device
    fns = {}

    def case(which: str, N: int = 1):
        def fn():
            a, b = ("attn", "ffn") if which == "attn" else ("ffn", "attn")
            na, nb = ("in_norm", "post_norm") if which == "attn" else ("post_norm", "in_norm")
            off = 0 if N == 1 else 31 * N  # (N 1: the seeds before the MTP cases)
            streams, y = mhc_case_inputs(N, seed=21031 + off + (which == "ffn"))
            _, y3 = mhc_case_inputs(N, seed=23031 + off + (which == "ffn"))
            n_b = L64M.TP if which == "attn" else L64M.WORLD
            if n_b not in fns:
                fns[n_b] = (compile_fn(functools.partial(_l64_mhc_region, n_b=n_b)), compile_fn(_mhc_norm_torch_region))
            prod, ref = fns[n_b]
            sd, yd, y3d = streams.to(dev), y.to(dev), y3.to(dev)
            own = torch.tensor([1.0 if rank % n_b == 0 else 0.0, 1.0 if rank == 0 else 0.0]).to(dev)
            o = prod(sd, yd, y3d, hcd[a], hcd[na], hcd[b], hcd[nb], own)
            o_t = ref(sd, yd, y3d, o[1], o[2], o[4], hcd[a], hcd[na], hcd[b], hcd[nb])
            val, d = mhc_norm_check(streams, y, y3, w_cpu[a], w_cpu[na], w_cpu[b], w_cpu[nb], [t.cpu() for t in o],
                                    [t.cpu() for t in o_t], coef2_fp32=True)
            log(f"selftest l64_mhc N {N} {which} ({a} -> {b}, sums over {n_b} / {L64M.WORLD} ranks): coef vs round 4 "
                f"{d['coef_vs_round4']:.2e}, coef2 vs fp32 {d['coef2_vs_fp32']:.2e} (round 4 "
                f"{d['coef2_round4_vs_fp32']:.2e}, <= {MHC_COEF_FP32_LIMIT:g}), partitions equal {d['programs_equal']}, "
                f"streams bitwise "
                f"{d['streams_bitwise']}, h vs torch norm {d['h_vs_torch']:.2e} / {d['h2_vs_torch']:.2e}, finite "
                f"{d['finite']}; vs fp32 " + ", ".join(f"{k} {v:.2e}" for k, v in d["vs_fp32"].items())
                + f": {val:.3e} (<= {TOL:g})")
            return val

        return fn

    return [Case(f"l64_mhc_n{N}_{which}", "l64_mhc", case(which, N)) for N in ns for which in ("attn", "ffn")]


def run_engine(eng, rank: int, world: int, log, progress=None, stub: bool = False, release=None) -> list[dict]:
    """The rank's startup self-test (exits the process with the case's code on any failure)."""
    if stub:
        cases = stub_cases()
    else:
        try:
            cases = device_cases(eng, rank, world, log)
            if getattr(eng, "l64", None) is not None:  # the latency decode layout's kernels (every rank of the launch)
                cases += l64_cases(eng, log)
        except BaseException as exc:  # noqa: BLE001
            log(f"SELFTEST FAIL setup error {type(exc).__name__}: {str(exc)[:500]}")
            _exit(SETUP_CODE, log, True)
    t0 = time.time()
    out = run(cases, log, progress, release=release)
    log(f"SELFTEST all {len(out)} cases passed in {time.time() - t0:.0f} s")
    return out


# ---------------------------------------------------------------------------------------------- determinism (round 13)


def det_chunk(T: int) -> list[int]:
    """The determinism test's fixed synthetic prefill chunk: T token ids (a stride-7919 walk over [1000, 151000))."""
    return [1000 + (7919 * i + 104729) % 150000 for i in range(T)]


def det_token(g: int, slot: int) -> int:
    """The decode token of (DP group g, slot): distinct over every (group, slot) of the test (7919 is prime to
    150000)."""
    return 1000 + (7919 * (64 * g + slot) + 1299709) % 150000


def det_step_outputs(eng, h):
    """A launched step's outputs: (this rank's final residual streams of its rows, read back to the CPU from
    `StepHandle.streams` (a sync), the step's ids from `collect`)."""
    if getattr(h, "streams", None) is None:
        raise RuntimeError("the step handle carries no final streams (StepHandle.streams)")
    streams = h.streams.detach().cpu()
    return streams, eng.collect(h)


def valid_local_rows(rank: int, tp: int, B: int, m: int) -> int:
    """i15 plan 4: how many of this rank's B / tp local decode rows (rows [t * B / tp, (t + 1) * B / tp) of its group,
    t = rank % tp) are among the group's m valid rows; the rest are padding rows, which read and write the scratch slot
    0 (their streams depend on whatever earlier steps left there and are never used)."""
    n = B // tp
    return max(0, min(n, m - (rank % tp) * n))


def det_same(a, b) -> bool:
    """Two step outputs are equal: the streams bit for bit and the ids."""
    return bits_equal(a[0], b[0]) and a[1] == b[1]


def determinism_cases(eng, ecfg, rank: int, log, gather, admit=None, fb=None) -> list[tuple]:
    """The three determinism cases as (test, fn) in run order; fn() -> (local failure 0 / 1, detail dict). Every rank
    of the replica runs the same launches in the same order (they carry the engine's collectives). gather(value) ->
    every rank's value over the replica (the worker's gloo all_gather); admit(g, slot, prompt): the CPU stub's prompt
    registration (None on device). Plan 4: with fb (the pipelined decode launch fb(batches, prev, src_rows)), a fourth
    case `determinism_pipeline`: PIPE_DET_STEPS decode steps from identical prefilled states, synchronous (each step's
    ids fed back through the host) and pipelined (step n+1 launched before step n is collected, its tokens gathered on
    device), rows 1..8 then 1..7 (the last row's request ends after step 2, as a finished row leaves the batch); every
    step's streams and ids must be bitwise equal between the two runs."""
    if getattr(eng, "l64", None) is not None:  # the latency decode layout: its own cases
        return determinism_cases_l64(eng, ecfg, rank, log, gather, fb=fb)
    import hashlib

    import torch

    from .scheduler import DecodeRow, PrefillChunk

    T = ecfg.prefill_buckets[-1]  # the served prefill chunk (8192; was 4096): its warmed (T, T) prefill shape
    dp, tp = ecfg.dp, ecfg.tp
    arena = int(getattr(ecfg, "arena_tokens", 0) or 0)
    # AgentX stage 0 (a token arena): the profile's request slots (4) instead of 16; slot s's request owns the arena
    # pages [det_base(s), + DET_REGION) (the prefill chunk at 0 and the decode / verify rows after it)
    nslots = min(DET_SLOTS, ecfg.slots - 1) if arena else DET_SLOTS
    # AgentX stage 3a: on a CP-striped arena the bases are whole stripes of the logical arena (cp x the physical)
    gran = 2048 * int(getattr(ecfg, "arena_cp", 1) or 1)
    arena *= gran // 2048
    region = -(-(T + 256) // gran) * gran

    def det_base(s_: int) -> int:
        return gran + (s_ - 1) * region if arena else 0

    if arena:
        assert det_base(nslots + 1) <= arena, (nslots, region, arena)
    elif ecfg.slots - 1 < DET_SLOTS:
        raise ValueError(f"the determinism test needs {DET_SLOTS} request slots per group, the engine has "
                         f"{ecfg.slots - 1}")
    chunk = det_chunk(T)
    from . import settings as _S

    host_tier = bool(arena and getattr(ecfg, "kda_snaps", 0) and _S.host_tier_bytes())  # plan 2
    ref = {}  # the prefill reference output (the first prefill of the test)
    clean = set()  # slots holding exactly the chunk's prefill state

    def prefill(slots) -> int:
        """One prefill step per slot (the chunk at start 0 into that slot of every group); -> outputs differing from
        the reference."""
        diff = 0
        for s in slots:
            if admit is not None:
                for g in range(dp):
                    admit(g, s, chunk + [det_token(g, s)])
            h = eng.prefill_launch([PrefillChunk(s, 0, chunk, 0, det_base(s)) for _ in range(dp)])
            want = ("prefill",) + ecfg.prefill_shape([(0, T)])
            if tuple(h.shape) != want:
                raise RuntimeError(f"determinism prefill launched {h.shape}, expected {want}")
            out = det_step_outputs(eng, h)
            if "prefill" not in ref:
                ref["prefill"] = out
            elif not det_same(out, ref["prefill"]):
                diff += 1
            clean.add(s)
        return diff

    def decode(B: int):
        rows = [[DecodeRow(s, T, det_token(g, s), det_base(s)) for s in range(1, B + 1)] for g in range(dp)]
        h = eng.decode_launch(rows)
        want = ("decode",) + ecfg.decode_shape(B, T)
        if tuple(h.shape) != want:
            raise RuntimeError(f"determinism decode launched {h.shape}, expected {want}")
        clean.difference_update(range(1, B + 1))
        return det_step_outputs(eng, h)

    def case_prefill():
        diff = prefill(range(1, nslots + 1))
        streams, ids = ref["prefill"]
        # informational (no verdict): the same chunk ran in every DP group; do the groups' outputs agree bit for bit?
        digest = hashlib.sha256(streams.contiguous().view(-1).view(torch.uint8).numpy().tobytes()).hexdigest()[:16]
        rows = gather((rank // tp, rank % tp, digest))
        by_t = {}
        for g, t, d in rows:
            by_t.setdefault(t, set()).add(d)
        agree = sum(1 for v in by_t.values() if len(v) == 1)
        detail = dict(steps=nslots, differing=diff, streams=f"{tuple(streams.shape)} {streams.dtype}", ids=ids,
                      groups_agree=f"{agree} of {len(by_t)} row slices" if len(rows) > 1 else "n/a")
        return int(diff > 0), detail

    E = None  # plan 7: the device engine module (its DECODE_BLOCKS flag); None for the CPU stub engine
    if type(eng).__name__ == "Engine" and type(eng).__module__ == "merlin.serving.glm5_flash.neuron.engine.engine":
        from merlin.serving.glm5_flash.neuron.engine import engine as E

    def case_decode(B: int):
        B = min(B, nslots)  # AgentX stage 0: rows over the profile's request slots (padded to the bucket)

        Bb = ecfg.decode_shape(B, T)[0]  # the row bucket (AgentX stage 0: 4 rows in bucket 8 -> padding rows)
        v = valid_local_rows(rank, tp, Bb, B)

        def same_valid(a, b):  # this rank's VALID rows only: a padding row reads / writes the scratch (slot 0 / the
            # arena's scratch tokens), whose contents earlier steps change (as `case_pipeline`); ids are the valid rows'
            return bits_equal(a[0][:v], b[0][:v]) and a[1] == b[1]

        def fn():
            restore = prefill([s for s in range(1, B + 1) if s not in clean])  # identical non-zero states
            a = decode(B)
            restore += prefill(range(1, B + 1))  # the same states again: re-prefill the slots
            b = decode(B)
            same = same_valid(a, b)
            detail = dict(rows=B, pos=T, streams_equal=bits_equal(a[0][:v], b[0][:v]), ids_equal=a[1] == b[1],
                          restored_differing=restore, streams=f"{tuple(a[0].shape)} {a[0].dtype}")
            if E is not None and E.DECODE_BLOCKS:
                # plan 7: the decode block regions against the per-layer decode regions (DECODE_BLOCKS False: the
                # parent revision's decode) from the same states: bitwise equal (per-layer regions of one shape per B)
                restore += prefill(range(1, B + 1))
                E.DECODE_BLOCKS = False
                try:
                    c = decode(B)
                finally:
                    E.DECODE_BLOCKS = True
                vs_layers = same_valid(a, c)
                same = same and vs_layers
                detail.update(blocks_vs_layers_equal=vs_layers)
            return int(not same or restore > 0), detail

        return fn

    def case_pipeline():
        B, n = min(PIPE_DET_ROWS, nslots), PIPE_DET_STEPS

        def rows_of(k, toks):  # step k: rows 1..B for the first two steps, then 1..B-1; position T + k
            m = B if k < 2 else B - 1
            return [[DecodeRow(s, T + k, toks[g][s - 1] if toks else -1, det_base(s)) for s in range(1, m + 1)]
                    for g in range(dp)]

        restore = prefill([s for s in range(1, B + 1) if s not in clean])  # identical non-zero states
        sync, toks = [], [[det_token(g, s) for s in range(1, B + 1)] for g in range(dp)]
        for k in range(n):
            h = eng.decode_launch(rows_of(k, toks))
            out = det_step_outputs(eng, h)
            sync.append(out)
            toks = [list(ids) + [0] * (B - len(ids)) for ids in out[1]]
        restore += prefill(range(1, B + 1))  # the same states again
        clean.difference_update(range(1, B + 1))
        pipe = []
        h = eng.decode_launch(rows_of(0, [[det_token(g, s) for s in range(1, B + 1)] for g in range(dp)]))
        for k in range(n):
            h2 = None
            if k + 1 < n:
                nxt = rows_of(k + 1, None)
                h2 = fb(nxt, h, [list(range(len(r))) for r in nxt])
                want = ("decode",) + ecfg.decode_shape(len(nxt[0]), T + k + 1)
                if tuple(h2.shape) != want:
                    raise RuntimeError(f"determinism pipelined decode launched {h2.shape}, expected {want}")
            pipe.append(det_step_outputs(eng, h))  # read while step k+1 is in flight
            h = h2
        # compare this rank's VALID rows only: a padding row (steps 2-3, row B) reads the scratch slot 0, which the
        # synchronous run's own padding rows wrote in between (j15: only tp rank 7's pad-row streams differed)
        same = []
        for k, (a, b) in enumerate(zip(sync, pipe)):
            v = valid_local_rows(rank, tp, B, B if k < 2 else B - 1)
            same.append(bits_equal(a[0][:v], b[0][:v]) and a[1] == b[1])
        detail = dict(rows=B, steps=n, pos=T, steps_equal=same, ids=[x[1] for x in pipe],
                      restored_differing=restore)
        return int(not all(same) or restore > 0), detail

    def case_spec(B: int | None = None, live: int | None = None, solo_vs: bool = False):
        """gpu-mtp plan 4: SPEC_DET_ITERS MTP iterations (the widest verify bucket: slots 1 .. P x (k + 1) rows; C 128
        k = 1: 32 rows, slots 1..16; c8-mtp plan 1: 8 rows, k = 3: slots 1, 2), a fresh launch then pipelined ones fed
        on device, from identical prefilled states, twice: every iteration's info (a, toks) and this rank's verify
        streams bitwise equal; each info consistent with the verify's greedy ids (toks[r] = g_r for r <= a (accepted
        drafts equal the greedy ids, then the bonus g_a), g_a after). uc-c1 plan 3: B (default the widest bucket) and
        live (the first `live` blocks live, the others dead as the scheduler plans them: slot 0, scratch KDA slots;
        default all), so the smallest bucket also runs in its served solo form (one live block, a dead one).
        uc-c1 plan 4 (solo_vs, live 1): the first run in the full form, the second in the SOLO form (shape ("spec", B,
        C, "solo"): the attention sites on block 0's rows only): every iteration's live info (a, toks) and next drafts
        must be equal; the live rows' verify streams are compared bit for bit (reported: streams_bitwise)."""
        from .scheduler import Plan

        n = SPEC_DET_ITERS
        N = ecfg.spec_n
        B = B or max(ecfg.spec_rows)
        P = min(B // N, nslots, ecfg.spec_slots)
        assert P * N == B, (P, N, B)
        L = P if live is None else live
        sl = tuple(s_ if s_ <= L else 0 for s_ in range(1, P + 1))  # dead blocks: slot 0 (scheduler.plan_spec)

        def plan(fresh: bool, solo: bool = False):
            sp = {"live": [tuple(1 if s_ else 0 for s_ in sl)] * dp, "slots": [sl] * dp,
                  "kall": [tuple(tuple(ecfg.kslot(s_, j) for j in range(ecfg.kda_ring)) for s_ in sl)]
                  * dp, "a_in": [(0,) * P] * dp, "use": [(0,) * P] * dp, "tail": [(0,) * P] * dp, "planned": [0, 0],
                  "base": [tuple(det_base(s_) if s_ else 0 for s_ in sl)] * dp,
                  "fresh": [tuple((T,) + tuple(det_token(g, s_ + r * P) for r in range(N)) + (0,) if s_ else
                                  (0,) * (N + 2) for s_ in sl) for g in range(dp)] if fresh else None}
            return Plan("spec", [[None] * P for _ in range(dp)], None, ("spec", B, ecfg.bucket(
                ecfg.spec_buckets, min(T + N * (n + 1) + 1, ecfg.cmax))) + (("solo",) if solo else ()), spec=sp)

        def run(solo: bool = False):
            outs = []
            h = eng.spec_launch(plan(True, solo))
            for k in range(n):
                h2 = eng.spec_launch(plan(False, solo), h) if k + 1 < n else None
                want = ("spec", B) + (("solo",) if solo else ())
                if (h.shape[:2] + tuple(h.shape[3:])) != want:
                    raise RuntimeError(f"determinism_spec launched {h.shape}, expected {want}")
                nxt = h.state[0].detach().cpu()[:L * N].tolist()  # the live blocks' next ids (g_a, drafts)
                info = eng.spec_read(h)
                g_all = h.g_all.cpu().view(eng.world, B)[:: tp].tolist()
                outs.append((h.streams.detach().cpu(), info, g_all, nxt))
                h = h2
            clean.difference_update(range(1, P + 1))
            return outs

        restore = prefill([s_ for s_ in range(1, P + 1) if s_ not in clean])
        a = run()
        restore += prefill(range(1, P + 1))
        b = run(solo=solo_vs)
        # a dead block's rows read and write the scratch (slot 0 / the arena's scratch tokens), whose contents the
        # first run changes: compare this rank's live rows and the live blocks' info only (all of them by default)
        v = valid_local_rows(rank, tp, B, L * N)
        toks_same = [[i_[:L] for i_ in x[1]] == [i_[:L] for i_ in y[1]] and x[3] == y[3] for x, y in zip(a, b)]
        bits_same = [bits_equal(x[0][:v], y[0][:v]) for x, y in zip(a, b)]
        if solo_vs:  # uc-c1 plan 4: the verdict rests on the live tokens / drafts; the streams' bits are reported
            same = toks_same
        else:
            same = [t_ and b_ for t_, b_ in zip(toks_same, bits_same)]
        cons = True
        hist = [0] * N
        for _st, info, g_all, _nx in a + (b if solo_vs else []):
            for g in range(dp):
                for i in range(L):  # (the live blocks; a dead block's info is not read by the service)
                    acc, toks = info[g][i][0], info[g][i][1:]
                    gs = g_all[g][N * i:N * i + N]
                    cons = cons and 0 <= acc < N and tuple(toks) == tuple(gs[r] if r <= acc else gs[acc]
                                                                          for r in range(N))
                    hist[min(max(acc, 0), N - 1)] += 1
        detail = dict(rows=B, live=L, k=N - 1, iterations=n, pos=T, iterations_equal=same, accept_consistent=cons,
                      accept_hist=hist, restored_differing=restore)
        if solo_vs:
            detail.update(solo_vs_full=True, streams_bitwise=bits_same)
            # glm-8k1k-c1 plan 5 (j26: one group's next drafts differed with the live info equal): the live info's
            # equality per iteration and this group's next ids (g_a, drafts) of every differing iteration, full vs solo
            detail["info_equal"] = [[i_[:L] for i_ in x[1]] == [i_[:L] for i_ in y[1]] for x, y in zip(a, b)]
            nd = [(it, x[3], y[3]) for it, (x, y) in enumerate(zip(a, b)) if x[3] != y[3]]
            if nd:
                detail["next_differ"] = nd
        return int(not all(same) or not cons or restore > 0), detail

    def case_reuse():
        """AgentX stage 1: prompt A + B (two T-token chunks) prefilled into slot 1 (reference); A into slot 2, then
        the prefix-cache ops (snapshot slot 2's KDA state into snapshot slot 1, copy slot 2's arena pages of A to slot
        3's, restore the snapshot into slot 3) and B at start T in slot 3, then B in slot 2 itself: both B steps'
        streams and ids bitwise the reference's."""
        B_ = [1000 + (7919 * i + 31337) % 150000 for i in range(T)]
        full = chunk + B_ + [det_token(0, 3)]
        want = ("prefill",) + ecfg.prefill_shape([(T, T)])

        def pf(s_, start, ids, nxt):
            if admit is not None and start == 0:
                for g in range(dp):
                    admit(g, s_, full)
            h = eng.prefill_launch([PrefillChunk(s_, start, ids, nxt, det_base(s_)) for _ in range(dp)])
            return h

        det_step_outputs(eng, pf(1, 0, chunk, B_[0]))
        h = pf(1, T, B_, 0)
        if tuple(h.shape) != want:
            raise RuntimeError(f"determinism_reuse prefill launched {h.shape}, expected {want}")
        ref_out = det_step_outputs(eng, h)
        det_step_outputs(eng, pf(2, 0, chunk, B_[0]))
        n = -(-T // 2048)
        src = tuple(det_base(2) // 2048 + i for i in range(n))
        dst = tuple(det_base(3) // 2048 + i for i in range(n))
        ops = [("snap", ecfg.kslot(2, 0), 1)] + [("copy", src[i:i + 4], dst[i:i + 4]) for i in range(0, n, 4)] + [
            ("restore", 1, ecfg.kslot(3, 0))]
        eng.run_ops([list(ops) for _ in range(dp)])
        if admit is not None:
            for g in range(dp):
                admit(g, 3, full, T)
        out = det_step_outputs(eng, pf(3, T, B_, 0))
        # c1 j10: the request whose state was snapshotted goes on in its own slot: B in slot 2 must equal the
        # reference too (a snapshot op must leave its source untouched)
        src_out = det_step_outputs(eng, pf(2, T, B_, 0))
        clean.difference_update({1, 2, 3})
        same = det_same(ref_out, out) and det_same(ref_out, src_out)
        detail = dict(T=T, slots=(1, 2, 3), pages=n, streams_equal=bits_equal(ref_out[0], out[0]),
                      ids_equal=ref_out[1] == out[1], source_equal=det_same(ref_out, src_out), ids=out[1])
        if host_tier and nslots >= 4:
            same = case_host(n, src, B_, full, ref_out, detail) and same
        return int(not same), detail

    def host_same(a, b) -> bool:
        if isinstance(a, tuple):
            return len(a) == len(b) and all(bits_equal(x, y) for x, y in zip(a, b))
        return a == b

    def case_host(n, src, B_, full, ref_out, detail) -> bool:
        """glm-agentx-uc-c32 plan 2 (host tier), in determinism_reuse: (1) A's pages (slot 2) and its KDA snapshot
        (snapshot slot 1) spilled to the host and filled into slot 4's pages and KDA slot (the reload path of a host
        hit), then B at start T in slot 4: streams and ids bitwise the reference's; plan 8 (a reload keeps the host
        entry): slot 4 overwritten (B prefilled at 0), filled again from the same host entry, then B at start T again:
        bitwise the reference's too, and the entry freed by its hdrop; (2) at the largest page count per launch
        (HOST_PAGES physical pages per rank), HOST_RT_CHUNKS chunks in one run_ops (j10: a many-chunk reload ran out
        of HBM): slots 1-4's pages -> host -> the arena's last pages -> host again, bitwise equal to the first copy
        (the last pages are restored)."""
        H = -11
        dst = tuple(det_base(4) // 2048 + i for i in range(n))
        fill = ([("fill", H, c, dst[i:i + 4]) for c, i in enumerate(range(0, n, 4))]
                + [("fill_snap", H, ecfg.kslot(4, 0))])
        ops = ([("spill", H, c, src[i:i + 4]) for c, i in enumerate(range(0, n, 4))] + [("spill_snap", H, 1)]
               + fill)
        eng.run_ops([list(ops) for _ in range(dp)])
        if admit is not None:
            for g in range(dp):
                admit(g, 4, full, T)
        host_out = det_step_outputs(eng, pf_host(4, T, B_, full))
        clean.discard(4)
        ok = det_same(ref_out, host_out)
        # plan 8: the second reload of the kept entry, into slot 4 overwritten first (its pages [0, T) and KDA state
        # then hold B's prefix, not A's: only the fill restores A)
        other = B_ + [det_token(0, 4)]
        if admit is not None:
            for g in range(dp):
                admit(g, 4, other)
        det_step_outputs(eng, pf_host(4, 0, B_, other))
        eng.run_ops([list(fill) for _ in range(dp)])
        eng.run_ops([[("hdrop", H)] for _ in range(dp)])  # (its own run_ops: the CPU stub keeps one store for all groups)
        if admit is not None:
            for g in range(dp):
                admit(g, 4, full, T)
        refill_out = det_step_outputs(eng, pf_host(4, T, B_, full))
        refill_ok = det_same(ref_out, refill_out)
        kept_left = H in getattr(eng, "host", {})
        detail.update(host_reload_equal=ok, host_ids=host_out[1], host_refill_equal=refill_ok,
                      host_refill_ids=refill_out[1], host_kept_freed=not kept_left)
        ok = ok and refill_ok and not kept_left
        cp = gran // 2048
        tot = arena // 2048
        from .prefix_cache import HOST_PAGES

        k = HOST_PAGES * cp  # logical pages per chunk (HOST_PAGES physical pages per rank)
        n_ch = HOST_RT_CHUNKS
        X = tuple(range(cp, cp + n_ch * k))
        Y = tuple(range(tot - n_ch * k, tot))
        if Y[0] * 2048 >= det_base(nslots + 1):
            hx, hy, hz = -12, -13, -14

            def chunks(kind, hid, pages):
                return [(kind, hid, c, pages[c * k:(c + 1) * k]) for c in range(n_ch)]

            # one run_ops: n_ch-chunk spills and fills back to back (a reload of a 16-page-per-rank entry)
            eng.run_ops([chunks("spill", hx, X) + chunks("spill", hy, Y) + chunks("fill", hx, Y)
                         + chunks("spill", hz, Y) + chunks("fill", hy, Y) for _ in range(dp)])
            store = getattr(eng, "host", {})
            mine = [h for h in (hx, hz) if h in store]
            rt_ok = len(mine) in (0, 2) and all(host_same(store[hx][c], store[hz][c]) for c in range(n_ch)
                                                if mine)
            eng.run_ops([[("hdrop", hx), ("hdrop", hy), ("hdrop", hz)] for _ in range(dp)])
            detail.update(host_roundtrip_equal=rt_ok, host_roundtrip_chunks=n_ch,
                          host_left=len(getattr(eng, "host", {})))
            ok = ok and rt_ok and not getattr(eng, "host", {})
        return ok

    def pf_host(s_, start, ids, full):
        return eng.prefill_launch([PrefillChunk(s_, start, ids, 0, det_base(s_)) for _ in range(dp)])

    # plan 27: only the decode buckets the profile serves (a C<N> profile without bucket 16 skips _decode_b16)
    cases = [("determinism_prefill", case_prefill)] + [(t, case_decode(B)) for t, B in DET_DECODE_ROWS.items()
                                                        if B in ecfg.decode_buckets]
    if fb is not None:
        cases.append(("determinism_pipeline", case_pipeline))
    if E is not None and getattr(ecfg, "dp_spec", False):
        cases.append(("determinism_spec", case_spec))
        if min(ecfg.spec_rows) != max(ecfg.spec_rows):  # uc-c1 plan 3: the smallest bucket, one live block (solo)
            cases.append(("determinism_spec", functools.partial(case_spec, min(ecfg.spec_rows), 1)))
        if getattr(ecfg, "spec_solo_rows", 0):  # uc-c1 plan 4: the solo form against the full form, one live block
            cases.append(("determinism_spec", functools.partial(case_spec, ecfg.spec_solo_rows, 1, True)))
    if arena and getattr(ecfg, "kda_snaps", 0) and hasattr(eng, "run_ops") and nslots >= 3:
        cases.append(("determinism_reuse", case_reuse))
    return cases


L64_DET_STEPS = 4
L64_AR_REL = 1e-5  # l64_ar's bound on max |all_reduce sum - float64 sum| / max |float64 sum| (fp32 sums of 32 / 64
#   randn partials)


def determinism_cases_l64(eng, ecfg, rank: int, log, gather, fb=None) -> list[tuple]:
    """The determinism cases of a latency-decode profile (decode_layout "l64"), every rank of the launch running the
    same launches (their collectives span a prefill half or the whole launch):
      determinism_prefill   the served chunk into slots 1..slots-1 of every scheduler group (both prefill halves, each
                            its own groups' chunks, the ids exchanged over the launch): bitwise equal outputs (streams,
                            ids) every time
      determinism_decode_b8 the latency decode: L64_DET_STEPS steps of one row from group 0's slot 1 (the handoff of
                            the prefilled state, then decode), twice from the same handed-off state: streams and ids
                            bitwise equal; informational: the ids agree on every rank (gather). With the latency
                            layout's MTP a step is one speculative iteration (its committed token list; the next step
                            feeds the list's last token at the position after it; the synthetic accounting restarts
                            with each run)
      determinism_pipeline  (with fb) the same steps synchronous vs pipelined (each step launched before the previous
                            one is collected, its token fed on device): bitwise equal
      l64_ar                (R > 1) the all_reduce cross-rank sum `l64._rsum` on random fp32 partials [R', 4096] (one
                            case per R' in 2, 4 and R and n = 64 / the TP32-masked 32): every row bitwise equal to the
                            same row at row 0 with random mates, the call deterministic, the result's digest equal on
                            every rank (gather), and within L64_AR_REL of the float64 sum of every rank's partial
                            (rebuilt on the CPU from the rank seeds). With the latency layout's MTP (1 row): the verify's
                            in-kernel sums instead (`mhc_l64_nki.gsum` on k + 1 rows, n = 64 / 32, rank r's partial =
                            rank r % n's): the same checks
      xhalf_prefill         (`EngineConfig.prefill_xhalf`, C1) the cross-half wavefront prefill vs the sequential two-step
                            prefill (`xhalf_check`): first token, prefill-layout state, latency state after each handoff
      l64_rows              (R > 1) row isolation of the multi-row decode: R rows (row i = scheduler group i's slot 1,
                            alternating prefill halves, every slot prefilled with the same chunk, distinct first tokens)
                            L64_DET_STEPS synchronous steps together, then each row alone (it then runs at row 0 with
                            padding mates): every row's streams and ids bitwise equal to its rows in the joint run; and
                            the joint run pipelined (with fb): bitwise equal
    Only the real rows' decode streams are compared (padding rows read and write the scratch slot 0). `rank` is the
    Engine's (its prefill half's)."""
    import hashlib

    import torch

    from .scheduler import DecodeRow, PrefillChunk

    T = ecfg.prefill_buckets[-1]
    pg = ecfg.pgroups
    n = ecfg.slots - 1
    chunk = det_chunk(T)
    ref = {}
    R = ecfg.l64_rows

    def outs(h, k: int = 1):
        streams, ids = det_step_outputs(eng, h)
        return streams[:k], ids

    def prefill(slots) -> int:
        diff = 0
        for s in slots:
            h = eng.prefill_launch([PrefillChunk(s, 0, chunk) for _ in range(pg)])
            want = ("prefill",) + ecfg.prefill_shape([(0, T)])
            if tuple(h.shape) != want:
                raise RuntimeError(f"determinism prefill launched {h.shape}, expected {want}")
            out = det_step_outputs(eng, h)
            if "prefill" not in ref:
                ref["prefill"] = out
            elif not det_same(out, ref["prefill"]):
                diff += 1
        return diff

    def case_prefill():
        diff = prefill([1 + i % n for i in range(max(n, 2))])  # at least two runs
        streams, ids = ref["prefill"]
        return int(diff > 0), dict(steps=max(n, 2), differing=diff, streams=f"{tuple(streams.shape)} {streams.dtype}",
                                   ids=ids)

    def rows(k, tok):
        return [[DecodeRow(1, T + k, tok)]] + [[] for _ in range(pg - 1)]

    def run_sync():
        eng._l64_dirty.add((0, 1))  # (re)take the prefilled state of group 0's slot 1
        spec = getattr(eng, "l64spec", None)
        if spec is not None:  # the synthetic acceptance decides from the run's totals
            spec.reset_accounting()
        out, tok, k = [], det_token(0, 1), 0
        for _ in range(L64_DET_STEPS):
            o = outs(eng.decode_launch(rows(k, tok)))
            out.append(o)
            tok = o[1][0][0]
            k += 1
            if isinstance(tok, list):  # the latency layout's MTP: one speculative iteration's committed ids
                tok, k = tok[-1], k - 1 + len(tok)
        return out

    def case_decode():
        a = run_sync()
        b = run_sync()
        same = all(det_same(x, y) for x, y in zip(a, b))
        ids = [x[1][0][0] for x in a]
        ranks = gather(hashlib.sha256(str(ids).encode()).hexdigest()[:16])  # (MTP: lists of committed ids)
        return int(not same), dict(steps=L64_DET_STEPS, pos=T, ids=ids, ranks_agree=len(set(ranks)) == 1,
                                   streams=f"{tuple(a[0][0].shape)} {a[0][0].dtype}")

    def case_pipeline():
        a = run_sync()
        eng._l64_dirty.add((0, 1))
        h = eng.decode_launch(rows(0, det_token(0, 1)))
        pipe = []
        for k in range(L64_DET_STEPS):
            h2 = fb(rows(k + 1, -1), h, [[0]] + [[] for _ in range(pg - 1)]) if k + 1 < L64_DET_STEPS else None
            pipe.append(outs(h))
            h = h2
        same = [det_same(x, y) for x, y in zip(a, pipe)]
        return int(not all(same)), dict(steps=L64_DET_STEPS, steps_equal=same, ids=[x[1][0][0] for x in pipe])

    prefill_done = {}

    def ensure(fn):
        def call():
            if not prefill_done:  # the decode cases need slot 1 prefilled
                prefill([1])
                prefill_done[1] = True
            return fn()
        return call

    # ---- row isolation of the R-row decode
    places = [(i % pg, 1 + i // pg) for i in range(R)]  # row i -> (scheduler group, slot): both prefill halves

    def rows_batch(which, k, toks):
        b = [[] for _ in range(pg)]
        for i in which:
            g, s = places[i]
            b[g].append(DecodeRow(s, T + k, toks[i]))
        return b

    def flat_rows(which, st, ids):
        order = sorted(which, key=lambda i: places[i])  # the launch's flattened row order (group order)
        flat = [t for grp in ids for t in grp]
        return {i: (st[j:j + 1], flat[j]) for j, i in enumerate(order)}

    def run_rows(which, pipelined: bool = False):
        """Rows `which` together for L64_DET_STEPS steps -> per step {row: (streams [1, hc, D], id)}."""
        for i in which:
            eng._l64_dirty.add(places[i])  # (re)take the prefilled state
        toks = {i: det_token(*places[i]) for i in which}
        res = []
        if not pipelined:
            for k in range(L64_DET_STEPS):
                res.append(flat_rows(which, *outs(eng.decode_launch(rows_batch(which, k, toks)), len(which))))
                toks = {i: res[-1][i][1] for i in which}
            return res
        h = eng.decode_launch(rows_batch(which, 0, toks))
        src = [list(range(len(b))) for b in rows_batch(which, 0, toks)]
        for k in range(L64_DET_STEPS):
            h2 = fb(rows_batch(which, k + 1, {i: -1 for i in which}), h, src) if k + 1 < L64_DET_STEPS else None
            res.append(flat_rows(which, *outs(h, len(which))))
            h = h2
        return res

    def same_rows(a, b, which) -> bool:
        return all(bits_equal(x[i][0], y[i][0]) and x[i][1] == y[i][1] for x, y in zip(a, b) for i in which)

    def case_rows():
        allr = list(range(R))
        joint = run_rows(allr)
        alone = {i: same_rows(joint, run_rows([i]), [i]) for i in allr}
        piped = same_rows(joint, run_rows(allr, pipelined=True), allr) if fb is not None else None
        ok = all(alone.values()) and piped is not False
        ids = [[st[i][1] for i in allr] for st in joint]
        return int(not ok), dict(rows=R, steps=L64_DET_STEPS, alone_equal=alone, pipelined_equal=piped, ids=ids)

    def ensure_rows(fn):
        def call():
            if not prefill_done.get("rows"):  # every place's slot prefilled with the same chunk (all groups)
                prefill(sorted({s for _, s in places}))
                prefill_done["rows"] = True
            return fn()
        return call

    def case_ar(Rp: int, nr: int, gsum: bool = False):
        """One (R', n) case: compiles one small all_reduce region (within the case's watchdog). gsum (the MTP verify's
        sums): the in-kernel all-reduce over groups of nr contiguous ranks, rank r's partial = rank r % nr's (as the
        TP32 attention sites' halves)."""
        def fn():
            from merlin.serving.glm5_flash.neuron import runtime as rt
            from merlin.serving.glm5_flash.neuron.engine import l64 as L64M
            from merlin.serving.glm5_flash.neuron.ops import mhc_l64_nki as ML

            L = eng.l64
            f = rt.compile((lambda p, m: ML.gsum(p, nr)) if gsum else (lambda p, m: L64M._rsum(p, nr, m)))

            def part(r: int, k: int):  # rank r's k-th random partial (every rank can rebuild every rank's)
                r = r % nr if gsum else r
                g = torch.Generator().manual_seed(81000 + 1000 * Rp + 100 * k + r + (0 if nr == L64M.WORLD else 50000))
                return torch.randn(Rp, L64M.D, generator=g)

            P, Mt = part(L.rank, 0), part(L.rank, 1)
            joint = f(P.to(L.dev), L.tpm).cpu()
            again = f(P.to(L.dev), L.tpm).cpu()
            rows_ok = []
            for j in range(Rp):
                x = Mt.clone()
                x[0] = P[j]
                rows_ok.append(bits_equal(f(x.to(L.dev), L.tpm).cpu()[0], joint[j]))
            want = sum(part(r, 0).double() for r in range(nr))  # ranks nr.. contribute 0 (the TP32 mask)
            rel = float((joint.double() - want).abs().max() / want.abs().max())
            det = bits_equal(joint, again)
            ranks = gather(hashlib.sha256(joint.numpy().tobytes()).hexdigest()[:16])
            agree = len(set(ranks)) == 1
            bad = not (all(rows_ok) and det and agree and rel <= L64_AR_REL)
            return int(bad), dict(sum="in-kernel" if gsum else "all_reduce", rows=Rp, n=nr,
                                  rows_equal_at_row0_with_mates=rows_ok, deterministic=det, ranks_agree=agree,
                                  rel_vs_fp64=f"{rel:.2e}")
        return fn

    cases = [("determinism_prefill", case_prefill), ("determinism_decode_b8", ensure(case_decode))]
    if fb is not None:
        cases.append(("determinism_pipeline", ensure(case_pipeline)))
    kv = ecfg.mtp_k
    if kv:  # the MTP verify's k + 1 rows: the in-kernel sums of the mHC boundary kernels
        from merlin.serving.glm5_flash.neuron.engine import l64 as L64M

        cases += [("l64_ar", case_ar(kv + 1, nr, gsum=True)) for nr in (L64M.WORLD, L64M.TP)]
    if R > 1:
        from merlin.serving.glm5_flash.neuron.engine import l64 as L64M

        if R > pg * n:
            raise ValueError(f"l64_rows {R} needs {R} request slots, the scheduler has {pg} x {n}")
        cases += [("l64_ar", case_ar(Rp, nr)) for Rp in sorted({2, 4, R}) for nr in (L64M.WORLD, L64M.TP)]
        cases.append(("l64_rows", ensure(ensure_rows(case_rows))))
    if ecfg.prefill_xhalf:  # the cross-half wavefront prefill vs the sequential one
        cases.append(("xhalf_prefill", lambda: xhalf_check(eng, ecfg, gather, log)))
    return cases


XHALF_TIMEOUT_S = 900.0  # xhalf_prefill: three prefills, two handoffs and the pools' read-back on every rank
XHALF_N = 2 * 4096 - 293  # its prefilled tokens (two chunks, as an 8k1k prompt[:L - 1])


def _digest(tensors) -> tuple[str, str]:
    """(value digest with -0.0 folded into +0.0, raw-bits digest) of CPU tensors."""
    import hashlib

    import torch

    hv, hr = hashlib.sha256(), hashlib.sha256()
    for t in tensors:
        t = t.detach().contiguous()
        hr.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
        v = t.float() + 0.0 if t.is_floating_point() else t
        hv.update(v.numpy().tobytes())
    return hv.hexdigest()[:16], hr.hexdigest()[:16]


def xhalf_engine_state(eng, slot: int, n: int):
    """This rank's prefill-layout state of `slot` after an n-token prefill, read to the CPU one pool at a time (a
    generator): every KDA layer's conv taps and recurrent state, every DSA layer's latent / indexer key / compress gate
    rows [0, n) and pooled keys [0, n // 4), the latency MTP layer's prompt caches over the same ranges and its
    hidden."""
    for L in eng.layers:
        if eng.cfg.is_dsa(L):
            for p, m in ((eng.lat[L], n), (eng.ik[L], n), (eng.ig[L], n), (eng.pk[L], n // 4)):
                yield p.cpu()[slot, :m]
        else:
            yield eng.conv[L].cpu()[slot]
            yield eng.ssm[L].cpu()[slot]
    mp = getattr(eng, "mtp_pre", None)
    if mp is not None:
        for p, m in zip(mp["pools"], (n, n, n, n // 4)):
            yield p.cpu()[slot, :m]
        yield mp["hb"].cpu()[slot]


def xhalf_l64_state(L64, slot: int, n: int):
    """This rank's latency-layout state of `slot` (after a handoff), as `xhalf_engine_state` (KDA: the request's KDA
    slot j 0)."""
    for L in L64.layers:
        p = L64.pools[L]
        if L64.cfg.is_dsa(L):
            for t, m in zip(p, (n, n, n, n // 4)):
                yield t.cpu()[slot, :m]
        else:
            ks = L64.kslot(slot, 0)
            yield p[0].cpu()[ks]
            yield p[1].cpu()[ks]
    if getattr(L64, "pool_mtp", None) is not None:
        for t, m in zip(L64.pool_mtp, (n, n, n, n // 4)):
            yield t.cpu()[slot, :m]
        yield L64.mtp_h.cpu()[slot]


def xhalf_check(eng, ecfg, gather, log=None, n: int = XHALF_N, slots=(1, 2), timing: dict | None = None):
    """xhalf_prefill (`determinism_cases_l64`): one n-token prefill (two chunks) of a synthetic prompt (A)
    sequentially on scheduler group 0 (half 0) at slots[0], two steps, and (B) as one cross-half wavefront step
    (chunk 2 on half 1's group 0) at slots[1]. Equal bitwise (values; -0.0 folded): the first token after the prefill
    (A's second step on half 0 vs B's chunk-2 head on half 1), the prefill-layout state of DP group 0 (every layer's
    KDA state, DSA caches over [0, n), the MTP prompt caches and hidden) of TP rank t of half 0 (A) and of half 1 (B),
    and the latency layout's state after the handoff of A (from half 0) and of B (from half 1) into latency slot 1, on
    every rank. Also both halves hold the same MoE expert placement (rank r and r + 32: equal digests).
    -> (local failure 0 / 1, detail)."""
    from collections import deque

    from merlin.serving.glm5_flash.neuron import runtime as rt

    from .scheduler import xhalf_items

    sa, sb = slots
    W, half = eng.world, getattr(eng, "half", 0)
    ids = [1000 + (7919 * i + 15485863) % 150000 for i in range(n + 1)]
    t0 = time.perf_counter()
    a1, a2 = xhalf_items(ecfg, sa, n, ids, paired=False)
    eng.collect(eng.prefill_launch(a1))
    id_a = eng.collect(eng.prefill_launch(a2))[0]
    t1 = time.perf_counter()
    id_b = eng.collect(eng.prefill_launch(xhalf_items(ecfg, sb, n, ids)))[1]
    t2 = time.perf_counter()
    if timing is not None:
        timing.update(seq_ms=round((t1 - t0) * 1e3, 2), xhalf_ms=round((t2 - t1) * 1e3, 2))
    d_eng = _digest(xhalf_engine_state(eng, sa if half == 0 else sb, n)) if eng.group == 0 else ("-", "-")
    d_plc = _digest(eng.w[L]["ffn"]["slot_ids"].cpu() for L in eng.layers if "slot_ids" in eng.w[L]["ffn"])[1]
    L64 = eng.l64  # the handoff of each into latency slot 1 (every rank of the launch), then this rank's latency state
    pools = {L: (eng.lat[L], eng.ik[L], eng.ig[L], eng.pk[L]) if eng.cfg.is_dsa(L) else (eng.conv[L], eng.ssm[L])
             for L in eng.layers}
    d_l64 = []
    for src_half, sl in ((0, sa), (1, sb)):
        pend: deque = deque()
        L64.handoff(pools, src_half * W, 0, sl, 1, pend)
        if getattr(eng, "mtp_pre", None) is not None:
            L64.handoff_mtp(eng.mtp_pre["pools"], eng.mtp_pre["hb"], src_half * W, 0, sl, 1, pend)
        while pend:
            rt.wait(pend.popleft())
        d_l64.append(_digest(xhalf_l64_state(L64, 1, n)))
    for v, sl in ((0, sa), (0, sb), (1, sb)):  # (the serving loop re-takes any slot it prefills)
        eng._l64_dirty.discard((v, sl))
        eng.__dict__.get("_l64_src", {}).pop((v, sl), None)
    allv = gather((eng.group, eng.tp_rank, half, d_eng, d_plc))
    peer = allv[(1 - half) * W + eng.rank]
    in_g0 = eng.group == 0
    eng_eq = (not in_g0) or peer[3][0] == d_eng[0]
    eng_raw = (not in_g0) or peer[3][1] == d_eng[1]
    plc_eq = peer[4] == d_plc
    l64_eq = d_l64[0][0] == d_l64[1][0]
    l64_raw = d_l64[0][1] == d_l64[1][1]
    ok = id_a == id_b and eng_eq and plc_eq and l64_eq
    detail = dict(n=n, first_token_seq=id_a, first_token_xhalf=id_b, engine_state_equal=eng_eq,
                  engine_state_raw_bits_equal=eng_raw, placement_equal=plc_eq, l64_state_equal=l64_eq,
                  l64_state_raw_bits_equal=l64_raw, rank=half * W + eng.rank, **(timing or {}))
    return int(not ok), detail


def run_determinism(eng, ecfg, rank: int, log, progress=None, *, combine, gather, admit=None, exit: bool = True,
                    timeout_s: float = DET_TIMEOUT_S, stub: bool = False, fb=None) -> list[dict]:
    """Round 13: the determinism test (module docstring), run by every rank of a replica after warm-up and before the
    cap probe. Each case runs its production steps, then the local verdicts are summed over the replica:
    combine(local 0 / 1) -> the number of ranks whose bits differ (the worker's gloo all_reduce; this module itself
    runs no collective); the case passes iff 0; `SELFTEST PASS|FAIL <case>` is logged on every rank, and on a failure
    every rank exits with the case's code (os._exit, or SelfTestExit when exit=False). An exception exits with the
    case's error code, its watchdog (timeout_s) with its timeout code; a failed combine / gather (a dead peer) raises
    ReplicaCommError to the caller instead. gather: see `determinism_cases`. stub=True honours the TEST-ONLY
    GLM_SELFTEST_INJECT=<case>:error|timeout (":fail" is the CPU stub engine's)."""
    inject = os.environ.get(INJECT_ENV, "") if stub else ""
    bad_test, _, bad_kind = inject.partition(":")

    def replica(fn):  # a failed replica collective is a ReplicaCommError, not a case error
        def call(*a):
            try:
                return fn(*a)
            except BaseException as exc:  # noqa: BLE001
                raise ReplicaCommError(f"replica collective failed: {type(exc).__name__}: {exc}") from exc
        return call

    combine, gather = replica(combine), replica(gather)
    cases = determinism_cases(eng, ecfg, rank, log, gather, admit=admit, fb=fb)
    out = []
    dog = _Watchdog(log, exit)
    t_all = time.monotonic()
    try:
        for test, fn in cases:
            dog.arm(test, max(timeout_s, XHALF_TIMEOUT_S) if test in XHALF_TESTS else timeout_s)
            t0 = time.monotonic()
            try:
                if test == bad_test and bad_kind == "error":
                    raise RuntimeError(f"{INJECT_ENV}={inject}: injected error")
                if test == bad_test and bad_kind == "timeout":
                    time.sleep(3600)
                local, detail = fn()
                n_fail = combine(int(local))
            except (SelfTestExit, ReplicaCommError):
                raise
            except BaseException as exc:  # noqa: BLE001 - an NRT fault surfaces as a RuntimeError here
                dog.cancel()
                log(f"SELFTEST FAIL {test} error {type(exc).__name__}: {str(exc)[:500]}")
                _exit(exit_code(test, "error"), log, exit)
            if dog.fired is not None:  # exit=False: the watchdog fired while the case ran
                _exit(dog.fired, log, exit)
            dog.cancel()
            secs = time.monotonic() - t0
            err = float(n_fail)
            ok = err <= tol_of(test)
            log(f"SELFTEST {'PASS' if ok else 'FAIL'} {test} {err:.3e} ({secs:.1f} s): {n_fail} rank(s) of the replica "
                f"differ; this rank: {'differs' if local else 'bitwise equal'} {detail}")
            rec = dict(name=test, test=test, rel_err=err, ok=ok, seconds=round(secs, 1), local_differs=bool(local))
            if progress is not None:
                progress(rec)
            if not ok:
                _exit(exit_code(test, "fail"), log, exit)
            out.append(rec)
    finally:
        dog.cancel()
    log(f"SELFTEST determinism: all {len(out)} cases passed in {time.monotonic() - t_all:.0f} s")
    return out


# ---- glm-agentx-uc-c64 plan 5: the start-up cases of the C32 plans 53 + 56 (after every function above, whose traced
# lines keep their numbers and so their graphs' NEFF cache keys). TEST_TIMEOUT_SCALE["dsa_arena"] = 3.0 re-checked,
# unchanged: at level 4 plan 9's 14 cases compile level 4's site instead of level 3's, `cp_site_r2_cases` adds its
# shapes x (level 4 + two debug site) regions and `cp_combine_cases` AGENTX_UC_C64_PD_D's 6 cases of 2 regions each;
# j110's whole dsa_arena group (cold site regions, 12-18 s per case) took ~370 s of the 2,700 s watchdog.


def cp_r2_combine_cases(eng, cpw: int, wd_attn, compile_fn, dev, log, E) -> list:
    """`device_cases`' cases of C32 plans 53 and 56 (none below level 4 / without the NKI combine): the re-pipelined
    site against level 3 (o bit for bit; the kernels' sel / cand / keep / stats bit for bit, o_lat where a key is live),
    and the NKI combine against the XLA ops (o and o_lat bit for bit) at every verify row count, on the decode calls'
    pieces (level 0) and on the level-3 / 4 sites' outputs, at a bucket the program serves where its form has one."""
    env = (cpw, eng.tp_rank, wd_attn, compile_fn, dev, log, E._tp_gather, E._tp_rs)
    out = [Case(cp_site_r2_case_name(B, C), "dsa_arena", lambda B=B, C=C: cp_site_r2_case_run(*env, C, B))
           for B, C in cp_site_r2_cases(eng.ecfg)]
    return out + [Case(cp_combine_case_name(B, lv), "dsa_arena",
                       lambda B=B, lv=lv, C=C: cp_combine_case_run(*env, C, B, lv))
                  for B, lv, C in cp_combine_cases(eng.ecfg)]


def cp_site_r2_cases(ecfg) -> tuple[tuple[int, int], ...]:
    """glm-agentx-uc-c32 plan 53: the re-pipelined site's self-test shapes: none below level 4; else `cp_site_cases`'
    (every multi-request row count the profile fuses at its smallest and largest site bucket) and every served (B, C)
    whose schedule is an exception (`dsa_cp_site_r2_nki.SCHED_R2_AT`), so the level 4 vs 3 check covers each schedule
    the site serves (sorted)."""
    cp = int(getattr(ecfg, "arena_cp", 1) or 1)
    if int(getattr(ecfg, "dsa_cp_fuse", 0) or 0) < 4 or cp <= 1:
        return ()
    from merlin.serving.glm5_flash.neuron.ops import dsa
    from merlin.serving.glm5_flash.neuron.ops.dsa_cp_site_r2_nki import SCHED_R2_AT

    out = set(cp_site_cases(ecfg))
    for B in tuple(getattr(ecfg, "dsa_cp_fuse_rows", ()) or ()):
        for C in sorted(set(ecfg.spec_buckets)):
            Pl = dsa.cp_local_pages(C, cp) * dsa.PK_PAGE
            if (B, Pl) in SCHED_R2_AT and dsa._qk_ok(B, 4, Pl) and dsa._site_ok(B, 4, Pl):
                out.add((B, C))
    return tuple(sorted(out))


def cp_site_r2_case_name(B: int, C: int) -> str:
    return f"dsa_cp_site_r2_b{B}_{C}"


def _cp_site_raw_region(q, q_idx, wts, w, lat, pk, base_r, start, C, cp, ag, rev):
    """Plan 53: `dsa.cp_decode`'s level 3 / 4 q path and its site kernel (rev 1 / 2) with the debug outputs, no
    combine -> (o_lat, stats, sel, keep, cand, scores), the kernel's raw outputs on this rank."""
    import torch

    from merlin.serving.glm5_flash.neuron.ops import dsa

    B, Hl, _ = q.shape
    Pl = dsa.cp_local_pages(C, cp) * dsa.PK_PAGE
    q_lat = torch.einsum("bhd,hdr->bhr", q, w["w_uk"]) * dsa.SCALE
    qa = ag(q_lat.contiguous()).view(cp, B, Hl, dsa.KV_LORA).permute(1, 0, 2, 3).reshape(B, cp * Hl, dsa.KV_LORA)
    return dsa.cp_site_call(q_idx.to(torch.bfloat16), wts, pk.view(-1, dsa.PK_SITE_ROW), base_r, start, qa,
                            lat.view(lat.shape[0] // dsa.KPOOL, dsa.KPOOL * dsa.KV_LORA), cp=cp, n=4, Pl=Pl, rev=rev,
                            debug=1)


CP_SITE_LIVE = 1e29  # plan 53: a (row, head) whose stats -max is below this has a live key on the rank (dead: 1e30)


def cp_site_r2_compare(raw1, raw2) -> dict:
    """Plan 53: the re-pipelined site's raw outputs `raw2` against level 3's `raw1` (CPU tensors (o_lat [B, H, 512],
    stats [2, B H], sel, keep, cand, scores)) -> {sel, cand, keep, stats, scores: bit for bit; o_lat_live: o_lat bit for
    bit on every (row, head) where the rank holds a live key (stats -max < CP_SITE_LIVE); dead_diff: the number of
    (row, head) cells that differ where it holds none (allowed: `dsa._cp_combine` weights them by exactly 0)}."""
    import torch

    o1, st1, s1, k1, c1, sc1 = raw1
    o2, st2, s2, k2, c2, sc2 = raw2
    res = dict(sel=bits_equal(s1, s2), cand=bits_equal(c1, c2), keep=bits_equal(k1, k2), stats=bits_equal(st1, st2),
               scores=bits_equal(sc1, sc2))
    B = s1.shape[0]
    if o1.dtype != o2.dtype or o1.shape != o2.shape:
        return dict(res, o_lat_live=False, dead_diff=-1)
    cells = o1.contiguous().view(torch.uint8).view(B, -1, o1.shape[-1] * o1.element_size()) != \
        o2.contiguous().view(torch.uint8).view(B, -1, o2.shape[-1] * o2.element_size())
    diff = cells.any(-1)  # [B, H]
    live = st1.reshape(2, B, -1)[0] < CP_SITE_LIVE
    res.update(o_lat_live=not bool((diff & live).any()), dead_diff=int((diff & ~live).sum()))
    return res


def cp_site_r2_case_run(cp: int, rank: int, w, compile_fn, dev, log, ag, rs, C: int, B: int,
                        seed: int = 36000) -> float:
    """glm-agentx-uc-c32 plan 53: level 4 (the re-pipelined site, its two in-kernel TP all-gathers per request)
    against level 3 in compiled graphs with the real TP collectives, B rows of B / 4 requests deep in bucket C, on
    CP_SITE_KINDS' inputs ("ties": exact ties across the ranks at every row's 512th; "equal": rows where most ranks hold
    no live key): `dsa.cp_decode`'s o bit for bit (and finite), and the two site kernels' raw outputs
    (`cp_site_r2_compare`: sel, cand, keep, stats, scores bit for bit, o_lat bit for bit on every live cell). 0.0 when
    every check holds, else inf (fails closed). Every rank of the TP group runs it."""
    import functools

    import torch

    from merlin.serving.glm5_flash.neuron.ops import dsa

    Pl = dsa.cp_local_pages(C, cp) * dsa.PK_PAGE
    lv = {lvl: dsa._fuse_level(lvl, dsa.cp_select_uses_kernel(B, Pl, cp), B, 4, Pl) for lvl in (3, 4)}
    if lv != {3: 3, 4: 4}:  # the shape must run both sites (`dsa.CP_FUSE_ROWS`, `_site_ok`)
        log(f"selftest {cp_site_r2_case_name(B, C)} SETUP: B {B} n 4 at Pl {Pl} runs levels {lv} (CP_FUSE_ROWS "
            f"{sorted(dsa.CP_FUSE_ROWS)}, rank {rank})")
        return float("inf")
    fns = {lvl: compile_fn(functools.partial(_cp_decode_fuse_region, C=C, cp=cp, ag=ag, rs=rs, fuse=lvl))
           for lvl in (3, 4)}
    raws = {rev: compile_fn(functools.partial(_cp_site_raw_region, C=C, cp=cp, ag=ag, rev=rev)) for rev in (1, 2)}
    res, ok = {}, True
    for kind in CP_SITE_KINDS:
        ins = cp_site_case_inputs(cp, w["w_uk"].shape[0], rank, seed, C, B, kind)
        args = [t.to(dev) for t in ins[:3]] + [w] + [t.to(dev) for t in ins[3:]]
        a, b = (fns[lvl](*args).cpu() for lvl in (3, 4))
        r = dict(o=bool(bits_equal(a, b)) and bool(torch.isfinite(a.float()).all()))
        out = {rev: tuple(t.cpu() for t in raws[rev](*args)) for rev in (1, 2)}
        r.update(cp_site_r2_compare(out[1], out[2]))
        res[kind] = r
        ok = ok and all(bool(v) for k, v in r.items() if k != "dead_diff") and r["dead_diff"] >= 0
    log(f"selftest {cp_site_r2_case_name(B, C)} (level 4 vs 3, B {B} n 4, rank {rank}; bitwise o, sel / cand / keep / "
        f"stats / scores, o_lat where a key is live; dead_diff = differing cells without one): {res}")
    return 0.0 if ok else float("inf")


# glm-agentx-uc-c32 plan 56: the inputs of `cp_combine_case_run` (CP_SITE_KINDS' plus "short": rows at the first
# positions of their extents, the MTP passes' masked rows read position 0, so most ranks hold no live key for them)
CP_COMBINE_KINDS = CP_SITE_KINDS + ("short",)
CP_COMBINE_SHORT = (0, 37, 2040, 2050, 6141, 16380)  # request j's first verify row's position in the "short" inputs


def cp_combine_cases(ecfg) -> tuple[tuple[int, int, int], ...]:
    """glm-agentx-uc-c32 plan 56: the NKI combine's self-test cases ((rows B, site level, context bucket C), ...): none
    unless the engine runs it (EngineConfig.dsa_cp_combine "nki" at some bucket of dsa_cp_combine_buckets, on a striped
    arena, with the MTP verify); else every verify row count (spec_rows; 4 rows per request) at level 0 (the decode
    calls' 4-row pieces) and, for the rows the profile fuses, at levels 3 and 4 up to the profile's level (the
    one-program site's o_lat / stats). Each case's bucket: the smallest bucket of its form (level 0: no fused site;
    3 / 4: the site, `cp_site_cases`' rule) that the program serves (dsa_cp_combine_buckets), else that form's smallest
    bucket. The program's shape depends on (B, its pieces) only, so each served bucket's form has its case."""
    from merlin.serving.glm5_flash.neuron.ops import dsa

    cp = int(getattr(ecfg, "arena_cp", 1) or 1)
    served = {(int(B), int(C)) for B, C in (getattr(ecfg, "dsa_cp_combine_buckets", ()) or ())}
    if (getattr(ecfg, "dsa_cp_combine", "xla") != "nki" or not served or cp <= 1
            or not getattr(ecfg, "dp_spec", False)):
        return ()
    assert ecfg.spec_n == 4, ("the combine cases' inputs are blocks of 4 verify rows", ecfg.spec_n)
    level = int(getattr(ecfg, "dsa_cp_fuse", 0) or 0)
    fused = tuple(getattr(ecfg, "dsa_cp_fuse_rows", ()) or ()) if level >= 2 else ()
    bk = sorted(set(ecfg.spec_buckets))
    pl = {C: dsa.cp_local_pages(C, cp) * dsa.PK_PAGE for C in bk}
    out = []
    for B in ecfg.spec_rows:
        pick = lambda cs, B=B: next((C for C in cs if (B, C) in served), cs[0])  # noqa: E731
        unfused = [C for C in bk if not (B in fused and dsa._qk_ok(B, 4, pl[C]))]
        if unfused:
            out.append((B, 0, pick(unfused)))
        site = [C for C in bk if B in fused and dsa._qk_ok(B, 4, pl[C]) and dsa._site_ok(B, 4, pl[C])]
        out += [(B, lvl, pick(site)) for lvl in (3, 4) if site and level >= lvl]
    return tuple(out)


def cp_combine_case_name(B: int, level: int) -> str:
    return f"dsa_cp_combine_b{B}_l{level}"


def cp_combine_case_inputs(cp: int, Hl: int, rank: int, seed: int, C: int, B: int, kind: str):
    """Plan 56: `cp_site_case_inputs`' (B rows of B / 4 requests, this rank's random arena; deep / ties / equal), and
    "short": the deep inputs with request j's 4 rows at CP_COMBINE_SHORT[j] + 0 .. 3 (position 0: one visible token;
    < 2048: rank 0's page alone) -> (q, q_idx, wts, lat, pk, base_r, start)."""
    import torch

    if kind != "short":
        return cp_site_case_inputs(cp, Hl, rank, seed, C, B, kind)
    q, q_idx, wts, lat, pk, base_r, _ = cp_site_case_inputs(cp, Hl, rank, seed, C, B, "deep")
    start = torch.tensor([CP_COMBINE_SHORT[(b // 4) % len(CP_COMBINE_SHORT)] + b % 4 for b in range(B)],
                         dtype=torch.int32)
    return q, q_idx, wts, lat, pk, base_r, start


def _cp_combine_region(q, q_idx, wts, w, lat, pk, base_r, start, C, cp, ag, rs, fuse, combine):
    """Plan 56: `dsa.cp_decode` (n 4) at site level `fuse` with the combine `combine` ("xla" | "nki", explicit: at any
    bucket) -> (o [B, Hl, 256], o_lat [B, Hl, 512] fp32)."""
    from merlin.serving.glm5_flash.neuron.ops import dsa

    return dsa.cp_decode(q, q, q_idx, wts, w, lat, pk, base_r, start, C, 4, ag, rs, cp, fuse=fuse, combine=combine,
                         ret_lat=True)


def _first_diffs(a, b, n: int = 4) -> list:
    """The first n elements where a and b (same dtype and shape) differ bitwise: (index, a, b, a bits, b bits)."""
    import torch

    ai, bi = a.contiguous().view(-1), b.contiguous().view(-1)
    iv = torch.int32 if a.element_size() == 4 else torch.int16
    au, bu = ai.view(iv), bi.view(iv)
    mask = (1 << (8 * a.element_size())) - 1
    idx = (au != bu).nonzero().view(-1)[:n].tolist()
    return [(tuple(int(x) for x in torch.unravel_index(torch.tensor(i), a.shape)), float(ai[i]), float(bi[i]),
             hex(int(au[i]) & mask), hex(int(bu[i]) & mask)) for i in idx]


def cp_combine_case_run(cp: int, rank: int, w, compile_fn, dev, log, ag, rs, C: int, B: int, level: int,
                        seed: int = 37000) -> float:
    """glm-agentx-uc-c32 plan 56: `dsa.cp_decode` with the NKI combine against the XLA combine in compiled graphs with
    the real TP collectives, B rows of B / 4 requests in bucket C at site level `level` (0: the decode calls' 4-row
    pieces; 3 / 4: the one-program site's o_lat / stats), on CP_COMBINE_KINDS' inputs (exact ties across the ranks,
    rows where most ranks hold no live key, the short rows of the MTP passes): o and o_lat bit for bit, and finite ->
    0.0, else inf (fails closed; the first differing values of both are logged). Every rank of the TP group runs it."""
    import functools

    import torch

    from merlin.serving.glm5_flash.neuron.ops import dsa

    Hl = w["w_uk"].shape[0]
    Pl = dsa.cp_local_pages(C, cp) * dsa.PK_PAGE
    eff = dsa._fuse_level(level, dsa.cp_select_uses_kernel(B, Pl, cp), B, 4, Pl)
    pieces = 1 if level >= 3 else -(-B // dsa.CP_DECODE_ROWS)
    if eff != level or not dsa.cp_combine_nki_ok(B, Hl, cp, pieces):  # the shape must run that site and the program
        log(f"selftest {cp_combine_case_name(B, level)} SETUP: B {B} n 4 at Pl {Pl} runs level {eff}, not {level}, or "
            f"the NKI combine does not fit ({pieces} pieces; CP_FUSE_ROWS {sorted(dsa.CP_FUSE_ROWS)}, rank {rank})")
        return float("inf")
    fns = {impl: compile_fn(functools.partial(_cp_combine_region, C=C, cp=cp, ag=ag, rs=rs, fuse=level, combine=impl))
           for impl in dsa.CP_COMBINES}
    res, ok = {}, True
    for kind in CP_COMBINE_KINDS:
        ins = cp_combine_case_inputs(cp, Hl, rank, seed, C, B, kind)
        args = [t.to(dev) for t in ins[:3]] + [w] + [t.to(dev) for t in ins[3:]]
        (o_x, l_x), (o_n, l_n) = (tuple(t.cpu() for t in fns[impl](*args)) for impl in ("xla", "nki"))
        r = dict(o=bits_equal(o_x, o_n), o_lat=bits_equal(l_x, l_n),
                 finite=bool(torch.isfinite(o_x.float()).all()) and bool(torch.isfinite(l_x).all()))
        if not all(r.values()):
            ok = False
            for tag, a, b in (("o", o_x, o_n), ("o_lat", l_x, l_n)):
                if a.dtype == b.dtype and a.shape == b.shape and not bits_equal(a, b):
                    nd = int((a.contiguous().view(-1).view(torch.uint8) != b.contiguous().view(-1).view(torch.uint8))
                             .view(-1, a.element_size()).any(-1).sum())
                    log(f"selftest {cp_combine_case_name(B, level)} MISMATCH {kind} {tag} (rank {rank}): {nd} of "
                        f"{a.numel()} differ; first (index, xla, nki, xla bits, nki bits): {_first_diffs(a, b)}")
                elif a.dtype != b.dtype or a.shape != b.shape:
                    log(f"selftest {cp_combine_case_name(B, level)} MISMATCH {kind} {tag} (rank {rank}): xla "
                        f"{a.dtype} {tuple(a.shape)} vs nki {b.dtype} {tuple(b.shape)}")
        res[kind] = r
    log(f"selftest {cp_combine_case_name(B, level)} (cp_decode level {level}, B {B} n 4, C {C}, rank {rank}; the NKI "
        f"combine vs the XLA ops, bitwise o and o_lat): {res}")
    return 0.0 if ok else float("inf")


from merlin.serving.glm5_flash.service.selftest_mhc_prefill import install as _install_mhc_prefill; _install_mhc_prefill(globals())  # plan 15
from merlin.serving.glm5_flash.service.selftest_pd import install as _install_pd; _install_pd(globals())  # glm-agentx-uc-c32 plan 15
from merlin.serving.glm5_flash.service.selftest_hostmem import install as _install_hostmem; _install_hostmem(globals())  # glm-agentx-uc-c64 plan 2
from merlin.serving.glm5_flash.service.selftest_moe_m8192 import install as _install_m8192; _install_m8192(globals())  # glm-agentx-uc-c64 plan 7
from merlin.serving.glm5_flash.service.selftest_vp import install as _install_vp; _install_vp(globals())  # glm-agentx-uc-c64 plan 6 (LM head)
from merlin.serving.glm5_flash.service.selftest_scan_cp import install as _install_scan_cp; _install_scan_cp(globals())  # glm-agentx-uc-c64 plan 11
from merlin.serving.glm5_flash.service.selftest_k1 import install as _install_k1; _install_k1(globals())  # glm-agentx-uc-c64 plan 1
from merlin.serving.glm5_flash.service.selftest_k2 import install as _install_k2; _install_k2(globals())  # glm-agentx-uc-c64 plan 14
from merlin.serving.glm5_flash.service.selftest_pad import install as _install_pad; _install_pad(globals())  # glm-agentx-uc-c64 plan 15
