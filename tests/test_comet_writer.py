import io
import logging
import os
import sys
import types
import unittest
from contextlib import redirect_stdout, redirect_stderr
from unittest.mock import patch

from src.logger.cometml import CometMLWriter


class CometWriterTests(unittest.TestCase):
    def test_api_key_only_passed_to_client(self):
        calls = []

        class FakeExperiment:
            def __init__(self, **kwargs):
                calls.append(kwargs)

            def set_name(self, name):
                pass

            def log_parameters(self, parameters):
                calls.append(parameters)

            def get_key(self):
                return "test-run"

        fake_module = types.SimpleNamespace(Experiment=FakeExperiment)
        config = {"trainer": {"resume_from": None}}
        output = io.StringIO()
        with patch.dict(sys.modules, {"comet_ml": fake_module}), \
             patch.dict(os.environ, {"COMET_API_KEY": "secret-for-test"}), \
             redirect_stdout(output), redirect_stderr(output):
            writer = CometMLWriter(logging.getLogger("test"), config, "test-project",
                                   api_key_env="COMET_API_KEY")
        self.assertEqual(writer.run_id, "test-run")
        self.assertEqual(calls[0]["api_key"], "secret-for-test")
        self.assertNotIn("secret-for-test", str(calls[1]))
        self.assertNotIn("secret-for-test", output.getvalue())
        self.assertFalse(calls[0]["log_env_details"])


if __name__ == "__main__":
    unittest.main()
