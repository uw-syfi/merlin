"""CPU checks for the FLUX 3 Action serving stack (no Trainium, no weights needed)."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MK = ROOT / "megakernel"


def test_megakernel_files_and_syntax() -> None:
    for name in ("submission.py", "case.json", "TASK.md", "flux3_step.py", "flux3_block.py", "flux3_kernel.py",
                 "flux3_consts.py"):
        assert (MK / name).is_file(), name
    case = json.loads((MK / "case.json").read_text())
    assert case["id"] == "wam-chunk-step-flux3-action-7b-droid-trn2-nc1"
    assert case["params"]["text_tokens"] == 80 and case["params"]["denoise_steps"] == 4
    tree = ast.parse((MK / "submission.py").read_text())
    assert "build" in {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    for p in sorted(ROOT.rglob("*.py")):
        ast.parse(p.read_text(), filename=str(p))


def test_softmax_offset_cap_present() -> None:
    """Real DROID weights need the capped softmax offset (joint layer 23 would give 0/0 = NaN)."""
    src = (MK / "flux3_block.py").read_text()
    assert "SOFTMAX_OFFSET_CAP" in src and "op0=nl.maximum, operand0=-SOFTMAX_OFFSET_CAP" in src


torch = pytest.importorskip("torch")
sys.path.insert(0, str(ROOT / "bench" / "natten_stub"))


@pytest.mark.parametrize("shape", [(17, 23, 2, 16), (12, 9, 1, 8), (6, 5, 2, 8)])
def test_neighborhood_attention_matches_natten_rule(shape) -> None:
    """Gather and banded NA vs the brute-force NATTEN-rule stand-in (independent implementation)."""
    from natten.functional import na2d

    from merlin.serving.flux3_action.engine import vae as V

    torch.manual_seed(0)
    q, k, v = (torch.randn(*shape) for _ in range(3))
    ref = na2d(q[None], k[None], v[None], kernel_size=[5, 5])[0]
    for impl in (V.neighborhood_attention_2d, V.neighborhood_attention_2d_banded):
        out = impl(q, k, v)
        assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5), impl.__name__


def test_request_noise_layout_and_determinism() -> None:
    from merlin.serving.flux3_action.engine import engine as E

    v1, a1 = E.request_noise(7)
    v2, a2 = E.request_noise(7)
    assert v1.shape == (8 * 17 * 20, 96) and a1.shape == (32, 8)
    assert torch.equal(v1, v2) and torch.equal(a1, a2)
    # BFL policy._sample: one generator, video noise (1, 96, 8, 17, 20) then action noise (1, 8, 32)
    g = torch.Generator().manual_seed(7)
    video = torch.randn(1, 96, 8, 17, 20, generator=g)
    action = torch.randn(1, 8, 32, generator=g)
    assert torch.equal(v1, video[0].reshape(96, -1).T) and torch.equal(a1, action[0].T)


def test_pad_composite_matches_reflect_canvas() -> None:
    import numpy as np

    from merlin.serving.flux3_action.engine import engine as E

    img = (np.arange(540 * 640 * 3) % 251).astype(np.uint8).reshape(540, 640, 3)
    canvas = E.pad_composite(img)
    assert canvas.shape == (3, 544, 736) and canvas.dtype == torch.bfloat16
    x = torch.from_numpy(img).permute(2, 0, 1).float() / 255
    ref = torch.nn.functional.pad(x[None], (0, 96, 0, 4), mode="reflect")[0] * 2 - 1
    assert torch.allclose(canvas.float(), ref, atol=1e-2)


def test_server_observation_parsing() -> None:
    import numpy as np

    from merlin.serving.flux3_action.engine import server as S

    obs = {"observation/image": np.zeros((540, 640, 3), np.uint8),
           "observation/joint_position": np.ones((2, 7), np.float32),
           "observation/gripper_position": np.float32(0.25), "prompt": "pick up the cup"}
    image, state, prompt = S.observation(S.unpackb(S.packb(obs)))
    assert image.shape == (540, 640, 3) and state.tolist() == [1.0] * 7 + [0.25] and prompt == "pick up the cup"
    views = {k: np.zeros((360, 640, 3), np.uint8) for k in S.VIEW_KEYS}
    image, _, _ = S.observation({**views, "observation/joint_position": np.zeros(7, np.float32),
                                 "observation/gripper_position": np.zeros(1, np.float32)})
    assert image.shape == (540, 640, 3)


def test_server_weight_paths_and_prompt_preencode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from merlin.serving.flux3_action.engine import server as S

    monkeypatch.setenv("FLUX3_WEIGHTS", str(tmp_path))
    dit, vae, txt = S.resolve_weight_paths()
    assert dit == str(tmp_path / "flux-3-action-droid" / "model.safetensors")
    assert vae == str(tmp_path / "flux-3-action-base" / "video_vae.safetensors")
    assert txt == str(tmp_path / "flux-3-action-base" / "text_encoder")
    dit2, vae2, txt2 = S.resolve_weight_paths("/alt", dit_path="/custom.safetensors")
    assert dit2 == "/custom.safetensors" and vae2.startswith("/alt/") and txt2.startswith("/alt/")

    seen: list[str] = []
    fake_eng = SimpleNamespace(text=SimpleNamespace(get=lambda c: (seen.append(c), False)))
    pfile = tmp_path / "prompts.txt"
    pfile.write_text("pick up the cup\n\n  pour into bowl  \n", encoding="utf-8")
    assert S.preencode_prompts(fake_eng, str(pfile)) == 2
    assert seen == ["pick up the cup", "pour into bowl"]
    assert S.preencode_prompts(fake_eng, "") == 0


def test_selftest_load_case_standalone() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("selftest_flux3_mod", MK / "selftest_flux3.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    case, raw = mod.load_case(mode_depth=1, single_depth=2, steps=1)
    assert case.id == "wam-chunk-step-flux3-action-7b-droid-trn2-nc1"
    assert case.params["mode_depth"] == 1 and case.params["single_depth"] == 2 and case.params["denoise_steps"] == 1
    assert raw["params"] == case.params and case.noise_factor == 2.0


@pytest.mark.parametrize("tp", [2, 4])
def test_tensor_parallel_shards_sum_to_the_block(tp) -> None:
    """flux3_step.shard_weight (the TP megakernel's per-rank weights): the ranks' blocks on their slices
    (heads / MLP features), each contributing gate * its out-projection partial, sum to the whole block,
    which is what the kernel's all-reduce computes. FP32, the reference task's block function."""
    pytest.importorskip("nki")
    sys.path.insert(0, str(MK))
    sys.path.insert(1, str(MK / "reference"))
    import flux3_step
    from megabench.tasks import flux3_action as ref

    g = torch.Generator().manual_seed(tp)
    D, heads, hd, mlp, L = 512, 8, 64, 1024, 48
    w = {nm: torch.randn(*shape, generator=g) * 0.05
         for nm, shape in (("wq", (D, D)), ("wk", (D, D)), ("wv", (D, D)), ("wo", (D, D)),
                           ("mlp_in", (2 * mlp, D)), ("mlp_out", (D, mlp)))}
    w["q_norm"], w["k_norm"] = 1 + 0.1 * torch.randn(hd, generator=g), 1 + 0.1 * torch.randn(hd, generator=g)
    x = torch.randn(L, D, generator=g)
    mods = [tuple(0.1 * torch.randn(D, generator=g) for _ in range(3)) for _ in range(2)]
    lengths = [20, 28]
    table = ref.rope_table(torch.randint(0, 9, (L, 4), generator=g), hd)
    full = ref.block(x, mods, lengths, table, w, heads) - x
    parts = 0
    for r in range(tp):
        wr = {k: flux3_step.shard_weight(f"single_{k}", v, r, tp) for k, v in w.items()}
        assert wr["wq"].shape == (D // tp, D) and wr["wo"].shape == (D, D // tp)
        assert wr["mlp_in"].shape == (2 * mlp // tp, D) and wr["mlp_out"].shape == (D, mlp // tp)
        assert wr["q_norm"] is w["q_norm"]
        parts = parts + (ref.block(x, mods, lengths, table, wr, heads // tp) - x)
    assert torch.allclose(parts, full, rtol=1e-4, atol=1e-5), float((parts - full).abs().max())
    assert flux3_step.shard_weight("txt_in", w["wq"], 1, tp) is w["wq"]
