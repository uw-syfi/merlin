"""The AgentX harness's prompt-content pool, dumped from its own generator (run with the harness's interpreter, e.g.
/opt/agentx/venv/bin/python -I agentx_pool.py MODEL_DIR OUT.npz; no merlin imports).

agentx profile --public-dataset semianalysis_cc_traces_weka_062126_256k --random-seed 42 builds its prompts with
aiperf's CodingContentGenerator (the loader's default_prompt_corpus "coding"): each trace hash id is a 64-token block
of the generator's tokenized pool at offset Random(sha256(f"{base_seed}:{trace_id}:{hash_id}")[:8]).randrange(pool)
(WekaTraceLoader._decode_block_tokens; HashIdRandomGenerator.reseed_for_hash_id). This writes that pool and
base_seed, with the harness version, so agentx_text.py rebuilds the same blocks outside the harness.
"""

import sys


def main(model_dir: str, out: str, seed: int = 42) -> None:
    import importlib.metadata as md

    import numpy as np
    from aiperf.common import random_generator as rng

    rng.init(seed)
    from aiperf.common.tokenizer import Tokenizer
    from aiperf.dataset.generator.corpus import resolve_prompt_generator

    tok = Tokenizer.from_pretrained(model_dir)
    g = resolve_prompt_generator(corpus="coding", default_corpus=None, tokenizer=tok)
    pool = np.asarray(g._tokenized_corpus, dtype=np.int32)
    base_seed = int(g._hash_id_corpus_rng.seed)
    g._hash_id_corpus_rng.set_trace_id("probe")  # a check value for the re-implementation
    g._hash_id_corpus_rng.reseed_for_hash_id(7)
    probe = int(g._hash_id_corpus_rng.randrange(len(pool)))
    vers = {}
    for p in ("agentx-harness", "aiperf"):
        try:
            vers[p] = md.version(p)
        except md.PackageNotFoundError:
            pass
    np.savez_compressed(out, pool=pool, base_seed=np.array([str(base_seed)]), probe=np.array([probe]),
                        versions=np.array([repr(vers)]), seed=np.array([seed]))
    print(f"agentx pool: {len(pool)} tokens, base_seed {base_seed}, probe {probe}, {vers}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *(int(x) for x in sys.argv[3:4]))
