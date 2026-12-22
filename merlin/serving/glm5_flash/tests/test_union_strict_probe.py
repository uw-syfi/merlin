"""glm-agentx-uc-c32 plan 30: the strict union probe's (bench/union_strict_probe.py) pure helpers on CPU: the runtime's
memory table as j60's P check printed it (pc_r00.log), the outside-load window over the 1 s samples, the union
regions' labels for the NEFF map, the NEFF member classes the served-NEFF compare reads, the frozen lines' constants."""

from __future__ import annotations

import functools

import pytest

from merlin.serving.glm5_flash.bench import union_strict_probe as U

J60_TABLE = """\
(NOTE: the lines are LONG, and NEFF id to name mapping is printed after)

              |          |  Model   |  Model   |          |  Shared  |          |          |DMA Rings |DMA Rings |
              |  TOTAL   |   Code   |Constants | Tensors  |Scratchpad|Scratchpad| Runtime  |    IO    |  Spill   |
ND 8 HBM 2    | 23.623GB |420.007MB | 25.925MB | 21.502GB | 1.375GB  |  0.000B  | 42.301MB | 3.038MB  | 10.205MB |
\\_NC 4        | 23.382GB |212.331MB | 13.041MB | 21.502GB | 1.375GB  |  0.000B  | 21.311MB | 1.930MB  | 5.990MB  |
  \\_NEFF 1024 |252.695KB | 58.688KB |  0.000B  |   n/a    |896.000KB*|  0.000B  |190.008KB |  0.000B  |  0.000B  |
  \\_NEFF 1041 | 29.253MB | 16.857MB | 4.156MB  |   n/a    |1022.055MB|  0.000B  |272.258KB |178.000KB |388.250KB |
  \\_NEFF 1043 | 29.873MB | 21.333MB |186.191KB |   n/a    | 1.319GB* |  0.000B  |272.016KB | 32.000KB | 32.000KB |
  \\_NEFF 1046 |203.883KB | 59.875KB |  0.000B  |   n/a    | 0.000B*  |  0.000B  |108.008KB | 32.000KB |  0.000B  |
"""


def test_mem_table_parse():
    t = U.parse_mem_table(J60_TABLE)
    assert t["hbm"] == [dict(name="ND 8 HBM 2", total=pytest.approx(23.623e9), shared_scratch=pytest.approx(1.375e9))]
    assert sorted(t["neffs"]) == [1024, 1041, 1043, 1046]
    assert t["neffs"][1043] == dict(total=pytest.approx(29.873e6), code=pytest.approx(21.333e6),
                                    shared_scratch_need=pytest.approx(1.319e9), runtime=pytest.approx(272.016e3))
    assert t["neffs"][1041]["shared_scratch_need"] == pytest.approx(1022.055e6)  # (no star)
    assert t["neffs"][1046]["shared_scratch_need"] == 0.0 and t["names"] == {}
    assert U.parse_size("n/a") is None and U.parse_size(" 896.000KB* ") == pytest.approx(896e3)


J81_TWO_NC = """\
ND 8 HBM 0    | 23.866GB |434.068MB | 26.550MB | 21.758GB | 1.375GB  |  0.000B  | 42.723MB | 3.294MB  | 10.393MB |
\\_NC 0        | 23.617GB |219.461MB | 13.354MB | 21.758GB | 1.375GB  |  0.000B  | 21.522MB | 2.058MB  | 6.116MB  |
  \\_NEFF 1043 | 2.765MB  | 1.877MB  |160.000KB |   n/a    |262.285MB*|  0.000B  |108.008KB | 32.000KB | 64.000KB |
  \\_NEFF 1044 | 31.092MB | 21.333MB |186.191KB |   n/a    | 1.319GB* |  0.000B  |272.016KB | 32.000KB | 32.000KB |
\\_NC 1        |254.937MB |214.608MB | 13.196MB |  0.000B  |  0.000B  |  0.000B  | 21.201MB | 1.236MB  | 4.277MB  |
  \\_NEFF 1043 | 2.015MB  | 1.687MB  |160.000KB |   n/a    | 0.000B*  |  0.000B  |108.008KB | 32.000KB | 32.000KB |
  \\_NEFF 1044 | 21.642MB | 21.128MB |186.066KB |   n/a    | 0.000B*  |  0.000B  |272.008KB | 32.000KB | 32.000KB |
"""


def test_mem_table_two_nc_sections():
    """j81's tables list every NEFF once per physical NC of the LNC2 core (the reservation on NC 0, 0 on NC 1): a NEFF's
    residency is the sum of its rows, its scratchpad need the larger (the last section must not overwrite it)."""
    t = U.parse_mem_table(J81_TWO_NC)
    assert [h["shared_scratch"] for h in t["hbm"]] == [pytest.approx(1.375e9)]
    assert t["neffs"][1044]["shared_scratch_need"] == pytest.approx(1.319e9)
    assert t["neffs"][1044]["total"] == pytest.approx(31.092e6 + 21.642e6)
    assert t["neffs"][1043]["total"] == pytest.approx(2.765e6 + 2.015e6)
    assert t["neffs"][1043]["shared_scratch_need"] == pytest.approx(262.285e6)


def test_outside_load_window():
    s = [dict(t=100.0 + i, host_s=10.0 * i, job_s=8.0 * i) for i in range(11)]  # 10 CPUs busy, 8 of them the job's
    assert U.outside_pct(s, 100.0, 110.0) == 200.0 and U.outside_pct(s, 102.2, 105.9) == 200.0
    assert U.outside_pct(s, 105.0, 105.2) is None and U.outside_pct([], 0, 1) is None
    assert U.outside_pct([dict(s[0], job_s=None), s[5]], 100.0, 105.0) is None


def test_region_labels():
    from merlin.serving.glm5_flash.service import selftest as ST

    p = functools.partial
    assert U.region_label(p(ST._t512_union_region, C=262144, ag=None, rs=None)) == "served_c262144"
    assert U.region_label(p(ST._t512_union_region, C=8, ag=None, rs=None, rows=(1,), own_idx=(0,))) == "debug_c8"
    assert U.region_label(p(ST._union_front_region, C=1048576, ag=None, rs=None, own_idx=(0,))) == "front_c1048576"
    assert U.region_label(p(ST._union_front_region, C=4, ag=None, rs=None, own_idx=(0,), debug=False)) == \
        "front_dbg0_c4"
    assert U.region_label(lambda x: x) is None and U.region_label(p(max, 1)) is None


def test_neff_member_kinds_and_lines():
    assert U._member_kind("sg00/PE0.bin") == "instr" and U._member_kind("sg01/Activation12.bin") == "instr"
    assert U._member_kind("sg00/weights.npy") == "data" and U._member_kind("sg00/def.json") == "meta"
    assert U._member_kind("sg00/debug_info.json") == "debug"
    assert U.shape_of("dsa_union_seg_t2048_c1048576") == (2048, 1048576) and U.test_of("dsa_union_t_t1024_c262144") == \
        "dsa_union_t"
    assert len(U.J40_UNION_T_Y) == len(U.J40_UNION_SEG_Y) == 8 and max(U.J40_UNION_SEG_Y) == U.GO_SEG_Y_MAX
    assert max(U.J40_UNION_SEG_VALUE + U.J40_UNION_T_VALUE) == U.GO_VALUE_MAX
    assert [U.sig4(v) for v in U.J40_UNION_T_Y] == ["3.736e-03", "3.773e-03", "4.321e-03", "3.791e-03", "3.902e-03",
                                                     "4.120e-03", "3.824e-03", "6.131e-03"]
    assert set(U.REF_NEFF) == {"dsa_union_t_t2048_c262144", "dsa_union_seg_t2048_c1048576"}
    assert (U.GO_FREE_GIB, U.GO_SHARED_SCRATCH_GB, U.GO_FRONT_NEFF_MB, U.GO_ADDED_COLD_S) == (3.29, 1.375, 60.0, 350.0)
    assert U.GO_WARM_S == {"dsa_union_t": 15.1, "dsa_union_seg": 23.2} and U.KILL_FRONT_SCRATCH_GB == 1.319
