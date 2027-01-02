"""Train and apply a small byte-level BPE tokenizer without dependencies."""
from collections import Counter
import json
from pathlib import Path

BASE_VOCAB_SIZE = 256
FORMAT = 'photon-byte-bpe-v1'


def merge_pair(ids, left, right, new_id):
    """Replace non-overlapping occurrences of a pair from left to right."""
    merged = []
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and ids[i] == left and ids[i + 1] == right:
            merged.append(new_id)
            i += 2
        else:
            merged.append(ids[i])
            i += 1
    return merged


class BPETokenizer:
    """Byte BPE: IDs 0-255 are bytes, and each merge adds one vocabulary ID."""

    def __init__(self, merges=()):
        self.merges = [tuple(pair) for pair in merges]
        self.vocab = {i: bytes([i]) for i in range(BASE_VOCAB_SIZE)}
        for new_id, (left, right) in enumerate(self.merges, start=BASE_VOCAB_SIZE):
            if left not in self.vocab or right not in self.vocab:
                raise ValueError(f'invalid merge at ID {new_id}: {(left, right)}')
            self.vocab[new_id] = self.vocab[left] + self.vocab[right]

    @property
    def vocab_size(self):
        return len(self.vocab)

    @classmethod
    def train(cls, texts, num_merges):
        """Learn merges from an iterable of independent text samples."""
        if num_merges < 0:
            raise ValueError('num_merges must be non-negative')
        sequences = [list(text.encode('utf-8')) for text in texts if text]
        token_bytes = {i: bytes([i]) for i in range(BASE_VOCAB_SIZE)}
        merges = []
        for new_id in range(BASE_VOCAB_SIZE, BASE_VOCAB_SIZE + num_merges):
            pairs = Counter()
            for ids in sequences:
                pairs.update(zip(ids, ids[1:]))
            if not pairs:
                break
            # Byte IDs resolve equal-frequency pairs deterministically.
            left, right = min(pairs, key=lambda pair: (-pairs[pair], pair))
            merges.append((left, right))
            token_bytes[new_id] = token_bytes[left] + token_bytes[right]
            sequences = [merge_pair(ids, left, right, new_id) for ids in sequences]
        return cls(merges)

    def encode(self, text):
        ids = list(text.encode('utf-8'))
        for new_id, (left, right) in enumerate(self.merges, start=BASE_VOCAB_SIZE):
            ids = merge_pair(ids, left, right, new_id)
        return ids

    def decode(self, ids):
        try:
            raw = b''.join(self.vocab[i] for i in ids)
        except KeyError as error:
            raise ValueError(f'unknown token ID: {error.args[0]}') from error
        return raw.decode('utf-8')

    def token_bytes(self, ids):
        """Return byte pieces for inspecting token boundaries."""
        try:
            return [self.vocab[i] for i in ids]
        except KeyError as error:
            raise ValueError(f'unknown token ID: {error.args[0]}') from error

    def save(self, path):
        """Merges are sufficient to reconstruct the complete vocabulary."""
        data = {'format': FORMAT, 'merges': self.merges}
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        if data.get('format') != FORMAT or not isinstance(data.get('merges'), list):
            raise ValueError('not a Photon byte-BPE tokenizer file')
        return cls(data['merges'])


def demo():
    corpus = [
        'ねこはねこ\n',
        'ねこはねこ\n',
        'いぬはいぬ\n',
        'cat cat\n',
        'cat cat\n',
    ]
    tokenizer = BPETokenizer.train(corpus, num_merges=8)
    print(f'vocab_size={tokenizer.vocab_size} merges={len(tokenizer.merges)}')
    for text in ('ねこ', '猫', 'cat', 'こんにちは、cat！'):
        ids = tokenizer.encode(text)
        print(f'入力: {text}')
        print(f'  トークンID: {ids} ({len(ids)} トークン)')
        print(f'  バイト列: {tokenizer.token_bytes(ids)}')
        restored = tokenizer.decode(ids)
        assert restored == text
        print(f'  復元: {restored}')


if __name__ == '__main__':
    demo()
