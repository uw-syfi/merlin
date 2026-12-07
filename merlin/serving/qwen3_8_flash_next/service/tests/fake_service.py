"""Test-only launcher: the real supervisor and frontend with the fake rank target.

    FLASHNEXT_FAKE_OPTIONS='{"ranks": 4, "step_s": 0.01}' python -m flashnext.service.tests.fake_service \
        --profile A --host 127.0.0.1 --port PORT --log-dir DIR --gloo-port-base G --comm-port-base C

Not reachable from `python -m flashnext.service` (which always runs the production rank target).
"""

import json
import os
import sys

from merlin.serving.qwen3_8_flash_next.service.supervisor import main
from merlin.serving.qwen3_8_flash_next.service.tests.fake_rank import fake_rank_entry

if __name__ == "__main__":
    options = json.loads(os.environ.get("FLASHNEXT_FAKE_OPTIONS", "{}"))
    main(sys.argv[1:], rank_target=fake_rank_entry, ranks_per_replica=int(options.get("ranks", 4)),
         target_options=options)
