"""Photon: compare the current character vocabulary with UTF-8 byte tokens."""
subjects = ['ねこ', 'いぬ', 'とり', 'うさぎ', 'こども', 'せんせい', 'わたし', 'ともだち']
actions = ['ほんをよむ', 'みずをのむ', 'そらをみる', 'うたをうたう', 'はなをみる', 'みちをあるく']
times = ['あさ', 'ひる', 'よる']
chars = sorted(set(''.join(f'{t}、{s}は{a}。\n' for s in subjects for a in actions for t in times)))
char_ids = {c: i for i, c in enumerate(chars)}

def compare(text):
    missing = sorted(set(text) - set(chars))
    print(f'入力: {text}')
    if missing:
        print('  現在の文字方式: 未対応文字 ' + repr(''.join(missing)))
    else:
        ids = [char_ids[c] for c in text]
        print(f'  現在の文字方式: {ids} ({len(ids)} トークン)')
        assert ''.join(chars[i] for i in ids) == text
    ids = list(text.encode('utf-8'))
    restored = bytes(ids).decode('utf-8')
    assert restored == text
    print(f'  UTF-8 バイト方式: {ids} ({len(ids)} トークン)')
    print(f'  復元: {restored}')

if __name__ == '__main__':
    for sample in ('ねこ', '猫', 'cat', 'こんにちは、cat！'):
        compare(sample)
