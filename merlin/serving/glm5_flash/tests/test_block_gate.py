"""Plan 54 (after j117): bench/block_gate.py's log scan on synthetic neuronx-cc debug lines (the gate itself compiles
on the task image; its NKI / compiler runs are not CPU unit tests)."""

import subprocess
import sys

import pytest

from merlin.serving.glm5_flash.bench import block_gate as BG

HEAD = "2026-12-23T20:26:31Z INFO 462 ({c}/sg00) [SB_Allocator]: "


def _log(tmp_path, lines):
    f = tmp_path / "log-neuron-cc.txt"
    f.write_text("\n".join(lines) + "\n")
    return f


def _alloc(c, name, lo, hi, p0=0, p1=128):
    return HEAD.format(c=c) + f"Allocating {name} to [{lo},{hi})x[{p0},{p1})"


def _start(c, kind="new"):
    return HEAD.format(c=c) + f"Start a {kind} allocation iteration, state:"


def test_j117_failure_mode(tmp_path):
    """j117's: the coloring iteration put kernel memlocs on the dynamic-DMA scratch (bottom) and the reserved top bytes;
    XLA tensors there and kernel memlocs inside the valid range do not count."""
    f = _log(tmp_path, [
        "INFO walrus_driver --dynamic-dma-scratch-size-per-partition=16384 --other",
        HEAD.format(c="nc00") + "  Available free byte per partition:229376",
        HEAD.format(c="nc00") + "        2 pinned tensors will require about 16392 bytes/partition",
        _start("nc00"),
        _alloc("nc00", "inst__I-1556-0:_mem_18_5", 215296, 223488),
        HEAD.format(c="nc00") + "No candidates found, spilling: inst__I-1556-0:_mem_75_62",
        _start("nc00"),
        _alloc("nc00", "inst__I-1556-0:_mem_144_97", 0, 1024),
        _alloc("nc00", "inst__I-3300-0:_mem_75_62", 163840, 229376),
        _alloc("nc00", "inst__I-1556-0:_mem_75_62", 130304, 195840),
        _alloc("nc00", "split_reload_dst_21", 0, 512),
        HEAD.format(c="nc00") + "No candidates found, spilling: input35_pftranspose_12306_i15",
        HEAD.format(c="nc00") + "          SB spills = 80 tensors",
        _start("nc00", "incremental"),
        _alloc("nc00", "inst__I-1556-0:_mem_76_63", 16392, 16648),
        "ERROR [ModuleForkPass]: Module 0 failed with error [INTERNAL_ERROR] [NCC_INLA001] Unhandled exception with "
        "message: inst__I-1556-0:_mem_144_97 is overlapping with must-pinned memloc DynamicDMAScratchLoc",
    ])
    r = BG.scan_log(f)
    assert r["codes"] == ["NCC_INLA001"] and r["dma_scratch"] == 16384 and r["sb_spills"] == {"nc00": 80}
    assert r["kernel_spills_total"] == 0 and r["kernel_in_pinned_total"] == 2
    assert [it["kernel_in_pinned"] for it in r["iterations"]["nc00"]] == [0, 2, 0]
    assert [it["spill_decisions"] for it in r["iterations"]["nc00"]] == [1, 1, 0]
    assert {(h["memloc"], h["lo"], h["hi"], h["iteration"]) for h in r["pinned_hits"]} == {
        ("inst__I-1556-0:_mem_144_97", 0, 1024, 2), ("inst__I-3300-0:_mem_75_62", 163840, 229376, 2)}
    assert r["pinned_hits"][0]["valid"] == [16384, 229368]


def test_clean_module_and_kernel_spills(tmp_path):
    f = _log(tmp_path, [
        "INFO walrus_driver --dynamic-dma-scratch-size-per-partition=16384",
        HEAD.format(c="nc01") + "  Available free byte per partition:229376",
        HEAD.format(c="nc01") + "        2 pinned tensors will require about 16392 bytes/partition",
        _start("nc01"),
        _alloc("nc01", "inst__I-1050-0:_mem_144_97", 16920, 17944),
        _alloc("nc01", "inst__I-1050-0:_mem_75_62", 163832, 229368),
        "DEBUG spill inst__I-1050-0:_mem_75_62_SpillSave3 = dma ...",
        "DEBUG reload inst__I-1050-0:_mem_75_62_Reload3 = dma ...",
    ])
    r = BG.scan_log(f)
    assert r["codes"] == [] and r["kernel_in_pinned_total"] == 0 and r["pinned_hits"] == []
    assert r["kernel_spills"] == {"I-1050-0:_mem_75_62": 2} and r["kernel_spills_total"] == 2


def test_cli(tmp_path):
    out = subprocess.run([sys.executable, "-m", BG.MODULE, "--help"], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0 and "NCC_INLA001" in out.stdout and "--workdir" in out.stdout
    with pytest.raises(SystemExit):
        BG.main(["--cases", "k1:24:786432:0"])  # no --workdir
    assert BG.ARMS == ("k3", "k1", "k1s") and BG.LAYERS == (0, 1, 2, 3, 4, 5, 6, 43, 44)


def test_level4_arms():
    """The level-4 arms: each its base arm's config with dsa_cp_fuse 4 and the named combine buckets, nothing else."""
    import dataclasses

    @dataclasses.dataclass
    class Cfg:
        mtp_k: int = 1
        dsa_cp_fuse: int = 2
        dsa_cp_combine: str = "xla"
        dsa_cp_combine_buckets: tuple = ()

    assert set(BG.L4) == {"k3l4", "k3l4n", "k3l4x", "k1l4", "k1l4n", "k1l4x",
                          "k2l4", "k2l4n", "k2l4x"} and not set(BG.L4) & set(BG.ARMS)
    served = ((24, 786432), (16, 524288))
    got = {c: BG.l4_config(Cfg(), c, 24, 262144, served) for c in ("", "n", "x")}
    assert {(g.mtp_k, g.dsa_cp_fuse, g.dsa_cp_combine) for g in got.values()} == {(1, 4, "nki")}
    assert {c: g.dsa_cp_combine_buckets for c, g in got.items()} == {"": served, "n": ((24, 262144),), "x": ()}
