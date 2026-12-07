"""Live HTTP service around the frozen flashnext-neuron SPMD engine (round 1).

Entry point: ``python -m flashnext.service --profile A|B --host H --port P --log-dir DIR``; see README.md.
Importing this package is cheap: torch and the engine are imported only inside the rank processes.
"""
