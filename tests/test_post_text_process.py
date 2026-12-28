import unittest

from qwen3_asr_toolkit.qwen3asr import QwenASR


class CleanTranscriptTests(unittest.TestCase):
    def test_many_separate_repeats_keep_the_tail(self):
        transcript = ("ab" * 20 + " ") * 1500 + "end"
        self.assertEqual(QwenASR().post_text_process(transcript), "ab " * 1500 + "end")

    def test_adjacent_repeats_and_short_suffix(self):
        clean = QwenASR().post_text_process
        self.assertEqual(clean("你好" * 22 + "bye" * 20 + "!"), "你好bye!")
        self.assertEqual(clean("ab" * 19), "ab" * 19)
        self.assertEqual(clean("ab" * 20), "ab")
