"""tools/determinism_probe.py: the verdict rules on synthetic step records, and the hook's scheduling override."""
import copy
import importlib.util
from pathlib import Path

from merlin.serving.ergo.tools import determinism_probe as P

L, IDS = 4, [11, 12, 13, 14, 15]


def _run(ids=IDS, bump_step=None, rel=1e-4, gap=0.25, draft=None):
    """A plain-decode run: step t feeds position L-1+t; layer and head values change by `rel` from step bump_step on."""
    steps = []
    for t, tok in enumerate(ids):
        f = 1.0 + (rel if bump_step is not None and t >= bump_step else 0.0)
        fed = [0] if t == 0 else [ids[t - 1]]
        rows = [[1, 0, L - 1 + t, fed]] + ([[1, 0, L + t, [draft]]] if draft and t == 2 else [])
        steps.append(dict(rows=rows, layers=[dict(i=0, kind="local", attn=1, x=[f], rel=[f - 1.0], peak=[f - 1.0])],
                          head=[[1, L - 1 + t, tok, 40.0 * f, 7, 40.0 * f - gap, f]]))
    return dict(ids=list(ids), steps=steps)


def _S(**arms):
    base = {n: [_run(), _run()] for n in ("fresh", "used", "reset")}
    return {n: P.arm_summary(r, L) for n, r in {**base, **arms}.items()}


def test_same_everywhere_settles_nothing():
    assert P.verdict(_S())["verdict"].startswith("not reproduced")


def test_reset_arm_differs_small_and_large():
    v = P.verdict(_S(reset=[_run(), _run([11, 12, 99, 14, 15], bump_step=1)]))
    assert v == dict(verdict="device rounding differs on equal inputs and state", size="small")
    assert P.verdict(_S(reset=[_run(), _run(bump_step=1, rel=0.5)]))["size"] == "large"
    assert P.verdict(_S(reset=[_run(gap=6.0), _run([11, 12, 99, 14, 15], bump_step=1, gap=6.0)]))["size"] == "large"


def test_leftover_state_is_a_bug_even_when_small():
    v = P.verdict(_S(used=[_run(), _run(bump_step=2)]))
    assert v["verdict"].startswith("BUG") and v["where"] == "stale content or slot reuse" and v["size"] == "small"
    assert P.verdict(_S(fresh=[_run(), _run(bump_step=2)]))["where"] == "page or slot ids"


def test_drafter_origin_and_first_flip():
    s = P.arm_summary([_run(draft=5), _run(draft=6)], L)
    assert s["drafts_first"] == 1 and s["bits"] == 0
    a, b = _run(), _run([11, 12, 99, 14, 15], bump_step=1)
    f = P.flip(a["ids"], b["ids"], a["steps"], b["steps"], L)
    assert f["output_index"] == 2 and f["tokens"] == [13, 99] and f["gap"] == [0.25, 0.25]
    assert P.compare(a["steps"], b["steps"])["bits"]["step"] == 1


def test_hook_forces_alignment(tmp_path, monkeypatch):
    monkeypatch.delenv("ERGO_DET_DIR", raising=False)
    spec = importlib.util.spec_from_file_location("det_hook", Path(P.__file__).parent / "determinism_hook/sitecustomize.py")
    hook = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hook)
    from merlin.serving.ergo.service import settings, spec_batch
    monkeypatch.setattr(spec_batch.BatchSpecScheduler, "_adaptive", spec_batch.BatchSpecScheduler._adaptive)
    hook.DIR = str(tmp_path)
    hook.wrap_sched(spec_batch)
    from merlin.serving.ergo.dspark.accept import SpecOut
    from merlin.serving.ergo.service.scheduler import make_scheduler
    for how, rows in (("served", 7), ("n3", 4), ("plain", 1)):
        (tmp_path / "ctl.json").write_text('{"tag": "x", "sched": "%s"}' % how)
        prof = settings.get("C32")
        s = make_scheduler(prof, 4, 512, 64, max_seqs=16, cp=8, split_from=2048, split_rep=-100)
        s.add(1, list(range(3, 74)), 40, True, None)
        b = s.schedule()
        s.complete(b, {1: SpecOut([5], [6] * 6)})
        b = s.schedule()
        assert len(b.seqs) == rows, (how, len(b.seqs))
    assert copy.copy(b.spec[1])["drafts"] is None
