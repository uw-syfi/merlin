"""The pool audit of qwen-agentx-pd16 (pure; pd16_selftest covers it): the deployment's declared layout, `/config
pools`, against the engine ranks the trusted constructor audit saw.

A deployment is one or more pools. Each pool is `instances` identical SPMD engine groups of `world` ranks (one rank per
logical core, each constructing one `Engine(ecfg, rank, world)` with all 48 layers) on its own whole chips, in one of
three roles: `colocated` (prefill and decode in the same engine group, e.g. today's 2-chip replicas), `prefill` or
`decode` (a disaggregated deployment: prefill pools hand their KV / GDN / PLE state to decode pools). /config declares

    "pools": [{"name": str, "role": "colocated" | "prefill" | "decode", "chips": [chip ids], "world": int,
               "instances": int, ...free-form keys (tp, dp, ep, mtp_draft_tokens, ...)}, ...]

The audit requires:
  - names unique; roles known; chip ids distinct ints in 0..15; 4 x len(chips) = instances x world;
  - no chip in two pools, and the pools together cover exactly the audited chips (all 16);
  - the engine ranks on a pool's chips: exactly instances x world of them, every one with that `world`, forming
    `instances` complete groups (each rank 0..world-1 exactly `instances` times), together holding at least
    instances x the model's minimum replica weight bytes (each group holds a whole model);
  - prefill pools only with at least one decode pool, and decode pools only with at least one prefill pool.
It returns the layout the evaluator records (pools.json) and reports.
"""
from __future__ import annotations

from collections import Counter

ROLES = ("colocated", "prefill", "decode")
CORES_PER_CHIP = 4


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def audit(cfg, constructed, chip_audit, contract):
    pools = cfg.get("pools")
    require(isinstance(pools, list) and pools, "/config must list the deployment's pools (a non-empty 'pools' list)")
    rows = [r for r in constructed if r.get("type") == "constructed"]
    by_chip = {}
    for r in rows:
        by_chip.setdefault(int(r["visible_cores"]) // CORES_PER_CHIP, []).append(r)
    floor = contract["model"]["min_replica_weight_bytes"]
    names, taken, out = set(), {}, []
    for i, p in enumerate(pools):
        require(isinstance(p, dict), f"/config pools[{i}] must be an object")
        name, role, chips, world, inst = (p.get(k) for k in ("name", "role", "chips", "world", "instances"))
        require(isinstance(name, str) and name and name not in names, f"/config pools[{i}]: a unique non-empty name")
        names.add(name)
        require(role in ROLES, f"pool {name}: role {role!r} must be one of {list(ROLES)}")
        require(isinstance(chips, list) and chips and all(type(c) is int and 0 <= c < 16 for c in chips)
                and len(set(chips)) == len(chips), f"pool {name}: chips must be distinct chip ids 0..15, got {chips!r}")
        require(type(world) is int and world >= 1 and type(inst) is int and inst >= 1,
                f"pool {name}: world and instances must be positive ints, got {world!r} / {inst!r}")
        require(CORES_PER_CHIP * len(chips) == world * inst,
                f"pool {name}: {inst} instance(s) x world {world} ranks do not fill its {len(chips)} chips "
                f"({CORES_PER_CHIP * len(chips)} cores)")
        both = sorted(set(chips) & set(taken))
        require(not both, f"pool {name}: chips {both} are also in pool {[taken[c] for c in both]}")
        for c in chips:
            taken[c] = name
        members = [r for c in sorted(chips) for r in by_chip.get(c, [])]
        require(len(members) == world * inst,
                f"pool {name}: {len(members)} engine ranks run on its chips {sorted(chips)}, it declares "
                f"{inst} x {world}")
        worlds = sorted({r.get("world") for r in members}, key=str)
        require(worlds == [world], f"pool {name}: its engine ranks have world {worlds}, it declares {world}")
        count = Counter(r.get("rank") for r in members)
        require(set(count) == set(range(world)) and set(count.values()) == {inst},
                f"pool {name}: its ranks do not form {inst} complete group(s) of {world}: {dict(sorted(count.items()))}")
        weight = sum(int(r.get("weight_bytes") or 0) for r in members)
        require(weight >= inst * floor, f"pool {name}: {inst} group(s) hold {weight} weight bytes, below {floor} each "
                                        "(every engine group holds a whole model)")
        extra = {k: v for k, v in p.items() if k not in ("name", "role", "chips", "world", "instances")}
        out.append(dict(name=name, role=role, chips=sorted(chips), cores=CORES_PER_CHIP * len(chips), world=world,
                        instances=inst, weight_bytes=weight, declared=extra))
    devices = sorted(chip_audit["devices"])
    require(sorted(taken) == devices, f"the pools cover chips {sorted(taken)}, the audited engine ranks occupy {devices}")
    roles = sorted({p["role"] for p in out})
    require(("prefill" in roles) == ("decode" in roles),
            f"a disaggregated deployment needs both prefill and decode pools; roles {roles}")
    kind = "disaggregated" if "prefill" in roles else "colocated"
    return dict(kind=kind, roles=roles, pools=out, chips=len(devices),
                summary=" + ".join(f"{p['name']}:{p['role']}:{len(p['chips'])}c" for p in out))
