"""Keep the unit tests offline. This fixture is never used for experiment runs."""
import unittest
from unittest.mock import patch

from common.env_resolver import REPO_ROOT


def use_test_replay():
    if (REPO_ROOT / "configs/mec_trace.json").is_file():
        return
    services = [
        {"relative_rate": [1 + 0.025 * ((t + i) % 9) for t in range(40)]}
        for i in range(8)
    ]
    stub = patch("v17.mec.trace_services", return_value=services)
    stub.start()
    unittest.addModuleCleanup(stub.stop)
