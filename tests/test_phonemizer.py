"""Exercise the fallback even on machines with RHVoice installed."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import piper_phonemizer_tk as tk


class FallbackTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.phonemizer = tk.TurkmenPhonemizer(root, root / "missing.txt")

    def test_letters_in_both_cases(self):
        letters = "aäbçdefghijžklmnňoöprsştuüwyýzcvqx"
        sounds = "ɑ æ b t͡ʃ d e f ɡ h i d͡ʒ ʒ k l m n ŋ o ø p r θ ʃ t u y β ɯ j ð t͡s v k x"
        self.assertEqual(set(letters), set(tk.FALLBACK_CHAR_IPA))
        for letter, sound in zip(letters, sounds.split(), strict=True):
            with self.subTest(letter=letter):
                self.assertEqual(self.phonemizer.word_to_ipa(letter), sound)
                self.assertEqual(self.phonemizer.word_to_ipa(letter.upper()), sound)

    def test_punctuation_and_pauses(self):
        self.assertEqual(self.phonemizer.text_to_ipa("Salam, dünýä?!"), "θɑlɑm, dynjæ?!")
        self.assertEqual(self.phonemizer.text_to_ipa("A-B–Ç—D."), "ɑ b, t͡ʃ, d.")

    def test_empty_and_unmatched_input(self):
        for text in ("", "   ", "123 #"):
            with self.subTest(text=text):
                self.assertEqual(self.phonemizer.word_to_ipa(text), "")
                self.assertEqual(self.phonemizer.text_to_ipa(text), "")

    def test_helper_reuses_the_phonemizer(self):
        with patch.object(tk, "_SINGLETON", None), patch.object(
            tk, "TurkmenPhonemizer", return_value=self.phonemizer
        ) as factory:
            self.assertEqual(tk.text_to_ipa("Türkmen", mark_stress=False), "tyrkmen")
            self.assertIs(tk.get_phonemizer(), self.phonemizer)
            factory.assert_called_once_with()
