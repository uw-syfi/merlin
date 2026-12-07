from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from merlin.serving.flux3_action.engine.server import main  # noqa: E402

main()
