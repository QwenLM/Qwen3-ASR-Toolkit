import sys
import unittest
from unittest.mock import patch

import numpy as np

from qwen3_asr_toolkit import audio_tools, call_api


class SegmentLimitsTests(unittest.TestCase):
    def test_cli_rejects_nonpositive_threshold(self):
        for value in ("0", "-1"):
            with patch.object(sys, "argv", ["qwen3-asr", "-i", "input.wav", "-d", value]):
                with self.assertRaises(SystemExit) as error:
                    call_api.parse_args()
                self.assertEqual(error.exception.code, 2)

    def test_invalid_limits_fail_before_vad_or_fallback(self):
        with patch.object(audio_tools, "get_speech_timestamps", return_value=[]) as detect:
            for threshold, maximum in [(0, 1), (-1, 1), (1, 0), (1, -1)]:
                with self.subTest(threshold=threshold, maximum=maximum):
                    with self.assertRaisesRegex(ValueError, "positive"):
                        audio_tools.process_vad(np.zeros(8), None, threshold, maximum)
            detect.assert_not_called()

    def test_valid_limits_still_cover_the_complete_waveform(self):
        wav = np.arange(2 * audio_tools.WAV_SAMPLE_RATE + 3)
        with patch.object(audio_tools, "get_speech_timestamps", return_value=[{"start": 0}]):
            chunks = audio_tools.process_vad(wav, None, 1, 1)
        self.assertEqual(len(chunks), 3)
        np.testing.assert_array_equal(np.concatenate([x[2] for x in chunks]), wav)
