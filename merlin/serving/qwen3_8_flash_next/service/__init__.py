"""Live HTTP service around the flashnext-neuron SPMD engine (profiles A, B and the AgentX profile X).

Entry point: ``python -m flashnext.service --profile A|B|X --host H --port P --log-dir DIR``; see README.md.
Importing this package is cheap: torch and the engine are imported only inside the rank processes.
"""
