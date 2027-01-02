# Photon

Photonは、**トークナイザーと小さな言語モデルを自分で作って学ぶプロジェクト**です。文字を数字に変換する自作BPEと、2層の因果Transformerを組み合わせ、ランダムな重みから学習します。

現在はPython・PyTorchで、日本語の人工文を学習して続きを生成できます。実用的な会話モデルではなく、LLMのデータ・学習・推論を理解するための極小モデルです。

## 構成と状態

| 名前 | 役割 | 状態 |
|---|---|---|
| **Photon v0** | 2層の因果Transformer | CPUで学習・保存・再読み込み・生成を確認済み |
| **BPE tokenizer** | UTF-8文字列とトークンIDの相互変換 | 自作済み、テスト7件成功 |
| **英語モデル** | 英語文章の学習 | 未実施。UTF-8への変換は可能 |
| **会話モデル** | 指示への応答、事後学習 | 未実装 |

モデル構造と学習にはPyTorch 2.5.1を使い、BPE本体はPython標準ライブラリだけで実装しています。Hugging Face tokenizersやSentencePieceは使用していません。

## クイックスタート

### 1. セットアップ

GitとDockerを用意してください。BPEのテストだけを行う場合は、Python 3があればDockerは不要です。

```sh
git clone https://github.com/takuto-san/Photon.git
cd Photon

docker build -t photon-local .
```

### 2. 学習と生成を実行

```sh
docker run --rm --network none photon-local
```

学習文108件で400ステップ学習し、評価損失と3つの生成例を表示します。モデルの重みはこの実行だけでは保存されません。

### 3. 重みを保存して推論

```sh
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

`outputs/model.pt` には、モデルの重みとBPEの結合ルールを一緒に保存します。推論時には、保存したルールから同じ語彙を復元します。

### 4. トークナイザーを試す

BPEの変換デモです。PyTorchは使いません。

```sh
python3 tokenizer.py
```

テストを実行するには、次を使います。

```sh
python3 -m unittest discover -s tests -v
```

最後に `OK` と表示されれば成功です。

## モデルとBPEの仕組み

学習の流れは次の通りです。

```text
文章
↓ 自作BPE
トークンID列
↓ 2層の因果Transformer
次のトークンIDを予測
↓ 損失を計算し、逆伝播で重みを更新
```

BPEでは、最初にUTF-8の各バイトをID 0〜255に対応させます。その後、学習データで頻出する隣接ペアを、ID 256以降の新しいトークンとして統合します。基礎となる256個のIDがあるため、学習時に見なかった文字も含め、有効なUTF-8文字列を復元できます。

今回のモデル学習では、人工文を **時間・句読点・主語・助詞・動作** に前分割してBPEを学習しています。文章全体を前分割なしで学習すると、助詞と次の動作の一部まで結合し、プロンプトのID列と学習文の接頭辞が一致しなくなるためです。評価文の組み合わせはBPE学習に含めていません。

BPEのデモや保存・読み込みをPythonから直接使うこともできます。

```python
from tokenizer import BPETokenizer

corpus = ['ねこはねこ\n', 'ねこはねこ\n', 'cat cat\n', 'cat cat\n']
tokenizer = BPETokenizer.train(corpus, num_merges=100)
ids = tokenizer.encode('ねこcat')
assert tokenizer.decode(ids) == 'ねこcat'

tokenizer.save('outputs/tokenizer.json')
restored = BPETokenizer.load('outputs/tokenizer.json')
```

## 実行環境

- Dockerイメージ：Python 3.12、PyTorch 2.5.1（CPU版）
- 学習・推論：CPUのみ。GPUは未使用
- ネットワーク：イメージのビルド時は依存取得に使用。学習・推論時は不要
- BPEのデモ・テスト：追加パッケージ不要
- 学習済み `model.pt`、`outputs/`：再生成可能な成果物のためGit管理対象外

以前の文字単位モデルとはトークンIDと語彙数が異なるため、古い重みとの互換性はありません。

## 実測

| 項目 | 結果 |
|---|---:|
| 学習文 / 評価文 | 108件 / 36件 |
| BPE結合数 | 32 |
| 語彙数 | 288（基礎バイト256＋結合32） |
| パラメータ数 | 67,488 |
| 学習ステップ数 | 400 |
| 最大文長 / コンテキスト長 | 16 / 32トークン |
| 評価損失 | 5.8121 → **0.5308** |
| 評価パープレキシティ | 334.31 → **1.70** |

生成例：

```text
あさ、ねこは → あさ、ねこはみちをあるく。
ひる、いぬは → ひる、いぬはみずをのむ。
```

保存した重みを別プロセスで読み込み、「あさ、ねこは」から「あさ、ねこはみずをのむ。」を生成できることも確認しています。

評価は、主語・動作の未学習の組み合わせに限られます。語彙と文型は学習データと共通で、一般の文章への汎化や会話能力を示す結果ではありません。以前の文字単位モデルとは予測対象が違うため、損失値は直接比較できません。

## 専用ターゲット

1つの `Dockerfile` に、通常実行・重みの取り出し・読み込み検証をまとめています。

```sh
# 学習して outputs/model.pt を作成
docker build --progress=plain \
  --target trained-model \
  --output type=local,dest=outputs .

# 保存した重みを別ビルドで読み直して生成
cp outputs/model.pt ./model.pt
docker build --progress=plain \
  --target verified-model \
  --output type=local,dest=outputs/verify .
```

学習コードを変更せずに再ビルドすると、キャッシュにより学習が省略される場合があります。

## ディレクトリ構成

```text
Photon/
├── README.md
├── train.py               # BPE学習、Transformerの学習・評価・生成
├── infer.py               # 保存した重みとBPEルールで推論
├── tokenizer.py           # 自作バイトBPEとデモ
├── tests/
│   └── test_tokenizer.py  # BPEとトークン境界のテスト
├── Dockerfile             # 通常実行・学習・読み込み検証
├── .gitignore             # 学習成果物などの除外設定
└── outputs/               # 生成される重みなど（Git管理対象外）
```

## 次の予定

1. 自然文に使える汎用的な前分割を設計する
2. 出所と利用条件を確認した日本語・英語の文章で学習する
3. 長い文章や会話に対応し、生成品質を評価する
4. BPEの学習速度と推論効率を改善する
