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


# The served page counts come from hbm.py's own sum, so these numbers are written out here and not taken from it: the
# highest rank's peak in a one-hour run (GiB), that run's (global pages, local pages, tracks, drafter window), and what
# the served programs hold on top of that run's (GiB: C32's drafter programs 0.143, fp32 prefill scratch 0.0625).
MEASURED = {
    "C32": (23.426, (9655, 256, 10, 4096), 0.143 + 0.0625),
    "C1": (23.382, (1870, 64, 1, 32768), 0.0625),
}


def _peak(run, kv_dtype, pages, local, tracks, window):
    """The run's peak moved to another KV configuration, in GiB."""
    page = 16 * 2 * 128 * {"fp8": 128 + 4, "bf16": 256}[kv_dtype]
    size = lambda p, l, t, w: p * page + l * 48 * 2 * 128 * 256 + t * 5 * 2 * 256 * (w + 128)  # noqa: E731
    peak, ran, programs = MEASURED[run]
    return peak + programs + (size(pages, local, tracks, window) - size(*ran)) / 2**30


@pytest.mark.parametrize("name,run", [("C32", "C32"), ("C32S16", "C32"), ("C32S4", "C32"), ("C1", "C1")])
def test_profile_fits_the_bar(name, run):
    from merlin.serving.ergo.neuron.engine.layout import PRESETS

    dt, pages, *rest = _kv(name)
    assert dt == (PRESETS[S.get(name).layout].global_kv_dtype or "bf16")
    assert _peak(run, dt, pages, *rest) <= 23.44, (name, pages)
    # The bound is sharp: 0.05 GiB of further pages does not fit.
    assert _peak(run, dt, pages + int(0.05 * 2**30 / hbm.GLOBAL_PAGE[dt]), *rest) > 23.44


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
