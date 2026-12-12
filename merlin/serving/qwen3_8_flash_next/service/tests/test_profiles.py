"""Service-profile invariants (moved from reference/tests/test_ops_weightless_cpu.py, where it sat in the protected
reference scope and pinned the profile set). Every profile is checked against its own SPMD world size, so a profile
with another world (e.g. a 2-chip, 8-rank replica) is allowed."""

import pytest

from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES


def profile_world(p) -> int:
    """The profile's own SPMD world size: the `world` its EngineConfig is built with (and its `world` attribute, when
    it declares one, must say the same)."""
    world = p.engine_kwargs()["world"]
    declared = getattr(p, "world", None)
    assert declared is None or declared == world, (p.name, declared, world)
    return world


@pytest.mark.parametrize("name", sorted(PROFILES))
def test_service_profile_invariants(name):
    p = PROFILES[name]
    assert p.attn_dp * p.attn_tp == profile_world(p), name
    cfg = p.config_json()
    assert cfg["profile"] == name
