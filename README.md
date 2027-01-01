# Photon — 日本語の小さな文章生成モデル

モデル名は **Photon**。この実験でゼロから育てる言語モデルの名前です。以降の版は Photon v0、Photon v1 のように呼び分けます。文字単位で続きを予測する、2 層の因果 Transformer。既存の学習済み重みは使わず、ランダムな重みから学習します。これは構造を体験するための極小言語モデルで、実用的な大規模言語モデルではありません。

人工的に作った短い日本語文で学びます。学習と評価は「主語と動作」の組み合わせを分離していますが、語彙や文型は共通であり、一般の文章への汎化や会話能力は測れません。英語データの追加と多言語学習は次の段階で、今回実装・検証していません。

リポジトリのルートから `docker build -t photon-local .`、`docker run --rm --network none --label ao.session="$AO_SESSION_ID" photon-local` で学習と生成を実行できます。ネットワークはビルド時の依存取得に必要ですが、学習時には不要です。実行は CPU で、GPU は使用しません。実験は固定乱数種を使用し、テスト文章の次文字予測損失が学習前に比べて改善したことを確認します。損失が小さいほど正解の次文字に高い確率を与えています。

モデルを残すには、既存の保存先ディレクトリを `/output` にマウントし、環境変数 `MODEL_OUTPUT=/output/model.pt` を設定して実行します。重みを保存しない場合、終了時に消えます。

## 今回の実測と保存済みモデル

Docker のイメージ書き出し時に内部ディスク容量が不足したため、通常の `docker run` は未検証です。代わりにビルド中の一時環境で学習し、重み `model.pt` を取り出しました。別の実行で重みを読み直し、「あさ、ねこは」から「あさ、ねこはみちをあるく。」を生成できました。どちらの学習・推論ステップもネットワーク無効、CPU 実行です。当時は `Dockerfile.train` と `Dockerfile.verify` に分けていましたが、現在は一つの `Dockerfile` の `trained-model` ターゲットと `verified-model` ターゲットに統合しています。

学習文 108 件、未学習の主語・動作の組み合わせからなる評価文 36 件、文字種類 36、パラメータ 43,044。評価損失は学習前 3.6296、学習後 0.5019。評価は同じ単語・定型文の組み合わせ内に限ります。学習データに存在しない文字は入力できません。

容量が十分ある環境では通常の Dockerfile の実行手順も使えます。一時環境による再学習は `docker build --progress=plain --target trained-model --output type=local,dest=/tmp/language-model .` です。保存した重みを検証するには `cp /tmp/language-model/model.pt ./model.pt` でビルドコンテキストに置き、`docker build --progress=plain --target verified-model --output type=local,dest=/tmp/language-verify .` を実行します。`model.pt` は再生成できる成果物なので Git 管理対象外です。ビルドキャッシュを使用すると学習が省略される場合があります。

## BPEトークナイザー

`tokenizer.py` は外部ライブラリを使わない、バイト単位BPEの実装です。初期IDの0〜255はUTF-8を構成する各バイトで、学習したペア結合ごとに256以降のIDを追加します。そのため、学習データに存在しない文字も含め、有効なUTF-8文字列は情報を失わずにエンコード・デコードできます。BPEの語彙数は、基礎の256に実際に学習できた結合数を加えた値です。

```python
from tokenizer import BPETokenizer

corpus = ['ねこはねこ\n', 'ねこはねこ\n', 'cat cat\n', 'cat cat\n']
tokenizer = BPETokenizer.train(corpus, num_merges=100)
ids = tokenizer.encode('ねこcat')
assert tokenizer.decode(ids) == 'ねこcat'
tokenizer.save('outputs/tokenizer.json')
restored = BPETokenizer.load('outputs/tokenizer.json')
```

`num_merges` は結合回数の上限で、語彙数そのものではありません。独立した各文章の中で隣接ペアの頻度を数え、最頻出のペアを順番に統合します。頻度が同じ場合は小さいトークンIDのペアを選ぶため、学習順は決定的です。

`python3 tokenizer.py` で小さな日本語・英語コーパスを使うデモを、`python3 -m unittest discover -s tests -v` でBPEのテストを実行できます。どちらもPyTorchを使いません。現在の `train.py` はまだ従来の文字単位方式で、このトークナイザーをモデル学習へ組み込むのは次の段階です。
