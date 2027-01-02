import tempfile
import unittest
from pathlib import Path

from tokenizer import BPETokenizer


class BPETokenizerTest(unittest.TestCase):
    def test_utf8_round_trip_without_merges(self):
        tokenizer = BPETokenizer()
        for text in ('ねこ', '猫', 'cat', 'こんにちは、cat！', '🙂'):
            self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)
        self.assertEqual(tokenizer.vocab_size, 256)

    def test_training_merges_most_frequent_pair(self):
        tokenizer = BPETokenizer.train(['abab', 'abab'], num_merges=1)
        self.assertEqual(tokenizer.merges, [(97, 98)])
        self.assertEqual(tokenizer.encode('abab'), [256, 256])
        self.assertEqual(tokenizer.decode([256, 256]), 'abab')

    def test_overlapping_pair_is_merged_left_to_right(self):
        tokenizer = BPETokenizer.train(['aaa', 'aaa'], num_merges=1)
        self.assertEqual(tokenizer.merges, [(97, 97)])
        self.assertEqual(tokenizer.encode('aaa'), [256, 97])
        self.assertEqual(tokenizer.decode(tokenizer.encode('aaa')), 'aaa')

    def test_japanese_and_english_with_multiple_merges(self):
        corpus = ['ねこはねこ\n', 'ねこはねこ\n', 'cat cat\n', 'cat cat\n']
        tokenizer = BPETokenizer.train(corpus, num_merges=16)
        for text in ('ねこは', '猫', 'cat', 'こんにちは、cat！'):
            base = BPETokenizer().encode(text)
            learned = tokenizer.encode(text)
            self.assertLessEqual(len(learned), len(base))
            self.assertEqual(tokenizer.decode(learned), text)

    def test_pretokenized_corpus_preserves_word_boundary_prefix(self):
        units = ['あさ', '、', 'ねこ', 'は', 'うたをうたう', '。', '\n'] * 2
        tokenizer = BPETokenizer.train(units, num_merges=16)
        prompt_ids = tokenizer.encode('あさ、ねこは')
        full_ids = tokenizer.encode('あさ、ねこはうたをうたう。\n')
        self.assertEqual(full_ids[:len(prompt_ids)], prompt_ids)
        self.assertEqual(tokenizer.decode(full_ids), 'あさ、ねこはうたをうたう。\n')

    def test_save_and_load_preserves_behavior(self):
        tokenizer = BPETokenizer.train(['abcabc', 'abcabc'], num_merges=4)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'outputs' / 'tokenizer.json'
            tokenizer.save(path)
            restored = BPETokenizer.load(path)
        self.assertEqual(restored.merges, tokenizer.merges)
        self.assertEqual(restored.vocab, tokenizer.vocab)
        self.assertEqual(restored.decode(restored.encode('ねこabc')), 'ねこabc')

    def test_empty_corpus_and_invalid_input(self):
        self.assertEqual(BPETokenizer.train([], num_merges=4).vocab_size, 256)
        self.assertEqual(BPETokenizer.train(['a'], num_merges=4).merges, [])
        with self.assertRaises(ValueError):
            BPETokenizer.train(['abc'], num_merges=-1)
        with self.assertRaises(ValueError):
            BPETokenizer().decode([256])


if __name__ == '__main__':
    unittest.main()
