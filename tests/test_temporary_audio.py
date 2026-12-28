import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from qwen3_asr_toolkit import call_api


class TemporaryAudioTest(unittest.TestCase):
    def test_each_run_owns_and_cleans_its_chunks_even_on_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "shared cache"
            original = cache / "demo"
            original.mkdir(parents=True)
            sentinel = original / "keep.txt"
            sentinel.write_text("existing")
            source = root / "demo.wav"
            sf.write(source, np.zeros(1600), 16000)
            seen = []

            def recognize(path, context):
                self.assertEqual(sf.info(path).frames, 1600)
                seen.append(Path(path).parent)
                if len(seen) == 2:
                    raise RuntimeError("test failure")
                return "English", "hello"

            argv = ["qwen3-asr", "-i", str(source), "-t", str(cache), "-srt", "--silence"]
            with patch.object(sys, "argv", argv), patch.dict(os.environ, DASHSCOPE_API_KEY="unused"), \
                    patch.object(call_api, "load_audio", return_value=np.zeros(1600)), \
                    patch.object(call_api.QwenASR, "asr", side_effect=recognize), \
                    patch.object(os, "system") as shell:
                messages = io.StringIO()
                with redirect_stdout(messages):
                    call_api.main()
                subtitles = source.with_suffix(".srt")
                self.assertIn(str(subtitles), messages.getvalue())
                self.assertIn("hello", subtitles.read_text())
                with self.assertRaisesRegex(RuntimeError, "test failure"):
                    call_api.main()
                shell.assert_not_called()

            self.assertNotEqual(seen[0], seen[1])
            self.assertTrue(all(not path.exists() for path in seen))
            self.assertEqual(sentinel.read_text(), "existing")
            self.assertEqual(source.with_suffix(".txt").read_text(), "English\nhello\n")
