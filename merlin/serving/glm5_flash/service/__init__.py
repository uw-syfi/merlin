"""Live OpenAI-compatible 8k1k service around the seed engine (round 1, profile R1).

`python -m merlin.serving.glm5_flash.service --profile R1 --host H --port P --log-dir D`: an asyncio frontend (`frontend`) spawning two
data-parallel replicas of 32 engine ranks each (`worker`), each replica driven by a replicated deterministic scheduler
(`scheduler`) whose event batches the replica leader broadcasts once per step.
"""
