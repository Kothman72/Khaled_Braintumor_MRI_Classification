import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import kaggle_config


def fake_kaggle(api):
    module = types.ModuleType("kaggle.api.kaggle_api_extended")
    module.KaggleApi = lambda: api
    return {
        "kaggle": types.ModuleType("kaggle"),
        "kaggle.api": types.ModuleType("kaggle.api"),
        "kaggle.api.kaggle_api_extended": module,
    }


class GetModelPathTests(unittest.TestCase):
    def patched(self, directory):
        output = Path(directory) / "artifacts"
        return patch.multiple(
            kaggle_config, OUTPUT_DIR=output, MODEL_PATH=output / kaggle_config.MODEL_FILENAME
        )

    def test_existing_model_is_reused_without_kaggle(self):
        with tempfile.TemporaryDirectory() as directory, self.patched(directory):
            kaggle_config.OUTPUT_DIR.mkdir()
            kaggle_config.MODEL_PATH.write_bytes(b"model")
            with patch.dict(sys.modules, {"kaggle": None}):
                self.assertEqual(kaggle_config.get_model_path(), kaggle_config.MODEL_PATH)

    def test_downloads_model_once(self):
        api = MagicMock()

        def kernels_output(slug, path, file_pattern):
            (Path(path) / kaggle_config.MODEL_FILENAME).write_bytes(b"model")

        api.kernels_output.side_effect = kernels_output
        with tempfile.TemporaryDirectory() as directory, self.patched(directory):
            with patch.dict(sys.modules, fake_kaggle(api)):
                path = kaggle_config.get_model_path()
                kaggle_config.get_model_path()
            self.assertEqual(path.read_bytes(), b"model")
            api.authenticate.assert_called_once()
            api.kernels_output.assert_called_once()

    def test_missing_output_file_is_an_error(self):
        with tempfile.TemporaryDirectory() as directory, self.patched(directory):
            with patch.dict(sys.modules, fake_kaggle(MagicMock())):
                with self.assertRaises(FileNotFoundError):
                    kaggle_config.get_model_path()
            self.assertFalse(kaggle_config.MODEL_PATH.exists())

    def test_authentication_failure_is_reported(self):
        api = MagicMock()
        api.authenticate.side_effect = SystemExit(1)
        with tempfile.TemporaryDirectory() as directory, self.patched(directory):
            with patch.dict(sys.modules, fake_kaggle(api)):
                with self.assertRaisesRegex(RuntimeError, "authentication"):
                    kaggle_config.get_model_path()


if __name__ == "__main__":
    unittest.main()
