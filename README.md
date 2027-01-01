# Photon — 日本語の小さな文章生成モデル

モデル名は **Photon**。この実験でゼロから育てる言語モデルの名前です。以降の版は Photon v0、Photon v1 のように呼び分けます。自作のバイト単位BPEでトークン化し、2層の因果Transformerで次のトークンを予測します。既存の学習済み重みは使わず、ランダムな重みから学習します。これは構造を体験するための極小言語モデルで、実用的な大規模言語モデルではありません。

人工的に作った短い日本語文で学びます。学習と評価は「主語と動作」の組み合わせを分離していますが、語彙や文型は共通であり、一般の文章への汎化や会話能力は測れません。BPEは英語も含むUTF-8文字列を変換できますが、モデルの英語学習と多言語学習はまだ実装・検証していません。

## 学習と生成

リポジトリのルートで実行します。

```bash
docker build -t photon-local .
docker run --rm --network none photon-local
```

ビルド時の依存取得にはネットワークが必要ですが、学習・推論時には不要です。実行はCPUで、GPUは使用しません。固定乱数種を使い、未学習の組み合わせに対する次トークン予測損失が改善することと、プロンプトから文章を生成できることを確認します。

### 重みを保存して推論する

```bash
mkdir -p outputs
docker run --rm --network none \
  -v "$PWD/outputs:/output" \
  -e MODEL_OUTPUT=/output/model.pt \
  photon-local

docker run --rm --network none \
  -v "$PWD/outputs/model.pt:/model.pt:ro" \
  --entrypoint python \
  photon-local infer.py /model.pt 'あさ、ねこは'
```

`model.pt` にはモデルの重みとBPEの結合ルールを一緒に保存します。推論時にはこのルールから同じ語彙を復元するため、以前の文字単位モデルの重みとは互換性がありません。`model.pt` と `outputs/` はGit管理対象外です。

## 専用ターゲットで学習と読み込みを検証する

一つの `Dockerfile` に、学習した重みを取り出す `trained-model` と、重みの読み直しを確認する `verified-model` も定義しています。

```bash
docker build --progress=plain \
  --target trained-model \
  --output type=local,dest=outputs .

# verified-model はビルドコンテキストの model.pt を読み込みます。
cp outputs/model.pt ./model.pt
docker build --progress=plain \
  --target verified-model \
  --output type=local,dest=outputs/verify .
```

学習コードを変更せずに再ビルドすると、キャッシュにより学習が省略される場合があります。

## 今回の実測

- 学習文108件、評価文36件（主語・動作の未学習の組み合わせ）
- BPE結合32回、語彙数288（基礎バイト256＋結合32）
- パラメータ67,488、最大文長16トークン、コンテキスト長32
- 評価損失：学習前5.9413、学習後0.6964
- 評価パープレキシティ：学習前380.43、学習後2.01

通常の `docker build` / `docker run`、重みの保存、別の `verified-model` ビルドでの重みとBPEの再読み込みを、ネットワーク無効のCPU実行で確認しました。生成文には、例えば「あさ、ねこははそらをみる。」のように助詞が重なる不自然さが残ります。損失の改善は限定的な定型文内での結果で、汎用的な生成品質を示すものではありません。トークン単位が異なるため、以前の文字単位モデルと損失値を直接比較することもできません。

## BPEトークナイザー

`tokenizer.py` は外部ライブラリを使わない、バイト単位BPEの実装です。初期IDの0〜255はUTF-8を構成する各バイトで、学習したペア結合ごとに256以降のIDを追加します。そのため、学習データに存在しない文字も含め、有効なUTF-8文字列は情報を失わずにエンコード・デコードできます。

```python
from tokenizer import BPETokenizer

corpus = ['ねこはねこ\n', 'ねこはねこ\n', 'cat cat\n', 'cat cat\n']
tokenizer = BPETokenizer.train(corpus, num_merges=100)
ids = tokenizer.encode('ねこcat')
assert tokenizer.decode(ids) == 'ねこcat'
tokenizer.save('outputs/tokenizer.json')
restored = BPETokenizer.load('outputs/tokenizer.json')
```

`num_merges` は結合回数の上限で、語彙数そのものではありません。独立した各文章の中で隣接ペアの頻度を数え、最頻出のペアを順番に統合します。頻度が同じ場合は小さいトークンIDのペアを選ぶため、学習順は決定的です。`train.py` では評価文を除く学習文だけから32個の結合を学習しています。

`python3 tokenizer.py` で小さな日本語・英語コーパスを使うデモを、`python3 -m unittest discover -s tests -v` でBPEのテストを実行できます。これらはPyTorchを使いません。Transformerの学習と推論にはPyTorch 2.5.1を使用します。
