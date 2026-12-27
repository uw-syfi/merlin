"""The served profiles' device memory adds up to less than the HBM bar (`service/hbm.py`), so an over-full profile
fails here and not at warm-up on the device."""

import pytest

from merlin.serving.ergo.config import ErgoConfig
from merlin.serving.ergo.service import hbm
from merlin.serving.ergo.service import settings as S


def _kv(name):
    """(KV dtype, global pages, local pages, tracks, drafter window) of a profile as served."""
    p = S.get(name)
    env = dict(i.split("=", 1) for i in filter(None, p.env.split(";")))
    batched = p.dspark_batch > 0
    return ("fp8" if batched else "bf16", p.global_pages, p.local_pages, p.dspark_track_per_group if batched else 1,
            int(env.get("ERGO_DSPARK_WINDOW", "32768")))


@pytest.mark.parametrize("name,rest", [("C32", "C32"), ("C32S16", "C32"), ("C32S4", "C32"), ("C1", "C1")])
def test_profile_fits_the_bar(name, rest):
    from merlin.serving.ergo.neuron.engine.layout import PRESETS

    kv = _kv(name)
    assert kv[0] == (PRESETS[S.get(name).layout].global_kv_dtype or "bf16")
    peak = hbm.peak_gib(rest, *kv)
    print(name, kv, round(peak, 3))
    assert peak <= hbm.BAR_GIB, (name, kv, peak)


@pytest.mark.parametrize("name", ["C32", "C32S4"])
def test_c32_page_count_is_the_largest_that_fits(name):
    dt, pages, local, tracks, window = _kv(name)
    room = hbm.BAR_GIB - hbm.SPREAD_GIB
    assert hbm.peak_gib("C32", dt, pages, local, tracks, window) <= room
    assert hbm.peak_gib("C32", dt, pages + 1, local, tracks, window) > room
    # The page count that failed on the device (9,525 pages) is over the bar.
    assert hbm.peak_gib("C32", dt, 9525, local, tracks, window) > hbm.BAR_GIB


@pytest.mark.parametrize("name", ["C32", "C32S4"])
def test_c32_leaves_the_start_up_probe_its_margin(name):
    """That launch held 23.322 GiB after warm-up at 9,525 pages, on its highest rank."""
    dt, pages, local, tracks, window = _kv(name)
    failed = hbm.kv_bytes(dt, 9525, 256, 16, 4096)
    after_warmup = 23.322 + (hbm.kv_bytes(dt, pages, local, tracks, window) - failed) / hbm.GIB
    assert after_warmup + hbm.PROBE_GIB + hbm.SPREAD_GIB <= hbm.BAR_GIB, after_warmup


def test_page_costs_match_the_model():
    c = ErgoConfig()
    n_global = sum(c.is_global(i) for i in range(c.num_hidden_layers))
    assert (hbm.GLOBAL_LAYERS, hbm.LOCAL_LAYERS) == (n_global, c.num_hidden_layers - n_global)
    assert hbm.GLOBAL_PAGE == {"fp8": 540672, "bf16": 2**20} and hbm.LOCAL_PAGE == 3 * 2**20
    assert hbm.ring_bytes(4096) == 10813440 and hbm.ring_bytes(32768) == 84213760
