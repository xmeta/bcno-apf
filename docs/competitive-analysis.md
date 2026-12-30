# 競合実装・身体モデル比較
調査日: 2026-12-22。BCNO-APF 基準: ad33518db014812c274992b3d362424b23a5d383。
コード観測、外部報告、実測、提案を区別する。競合の同条件実行は未実施。

| 実装 | 身体モデル・探索 | BCNOへの示唆 | 証拠 |
|---|---|---|---|
| BCNO-APF BEM-1 | 指ペア6境界、9特徴、イベントDP、テンポ、構造化パーセプトロン | 現行正本 | src/bem.rs, src/score.rs |
| [PianoPlayer](https://github.com/marcomusy/pianoplayer) | 指別自然位置、手サイズ、移動速度、任意の姿勢記憶 | 個人適応、手位置モデル | [hand.py 15–55行](https://github.com/marcomusy/pianoplayer/blob/6fb0e2114d7b21f75c0be5208172e1243a57323e/pianoplayer/hand.py#L15-L55) |
| [Pydactyl](https://github.com/dvdrndlph/pydactyl) | Parncutt/Jacobs/Balliauw系の指別可動域と高次ルール | 指ペア校正、3音特徴 | [Parncutt.py 62–120行](https://github.com/dvdrndlph/pydactyl/blob/0ad656db9b778508453a7275dc698b9129ca765e/pydactyl/dactyler/Parncutt.py#L62-L120) |
| [Chirality](https://pypi.org/project/chirality/) | 身体ルール、重み学習、DP/VNS/HMM/PPO | 学習済み重みと統計モデル | 公開文書、全コード未監査 |
| [ArGNN/ArLSTM](https://github.com/PRamoneda/Automatic-Piano-Fingering) | 自己回帰GNN/LSTM | 多声部文脈、学習モデル比較 | 公開文書 |
| [autofingering](https://github.com/thegreatkwanghyeon/autofingering) | HMM | 軽量統計ベースライン | 公開文書 |
| [piano_fingering](https://github.com/Kanma/piano_fingering) | 運指コスト探索 | 実用API比較 | 公開文書 |
| [PianoFingering.jl](https://github.com/JuliaMusic/PianoFingering.jl) | モデルベースRL | 研究比較 | 公開文書 |
| [pianomarvel](https://github.com/heAdz0r/pianomarvel) | テンポ・反復音型 | 長距離整合性 | 公開文書、要再確認 |

## コスト設計
Pydactylの自然・快適・実用範囲は現行BEMに反映済み。ただし正の距離に限定した同時打鍵モデルで、原研究の符号付き遷移範囲と同一ではない。2–5/3–5は仮設定。PianoPlayerの非等間隔の自然指位置と手サイズ係数は未導入。現行は [0,2,4,6,8] の基準位置と一次元鍵盤。黒鍵の奥行き、身体寸法の校正、個人差は未対応。3音ルール、テンポ依存、和音イベント、重み学習は既に実装済みであり再実装不要。保持音を含む状態の最適性を保つこと。

## 定量的証拠
[ArGNNThumb-sの原論文](https://doi.org/10.1145/3503161.3548372)ほか外部手法の論文の公表値は、出典・分割・指標・手の扱いとともに [外部手法の公表値](published-results.md) にまとめた（2026-12-30、#418）。分割と指標が論文ごとに違うため順位にはしない。Chiralityのモデルカードの版と評価条件は未確認のため、精度値を掲載しない。
現行BEM-1、classic、競合全ての同条件PIG精度、CPU p50/p95、RSS、成功率は未測定。

旧試作 [PR #5](https://github.com/xmeta/bcno-apf/pull/5) は未マージで終了。 [CSV原記録](https://github.com/xmeta/bcno-apf/blob/84675a5c3c2c78181561a960464197a8aabbb861/bem-benchmark.csv) は現行BEMとは別の目的関数。Windows Release、5回中央値、1000音符の3合成パターン平均: classic 4.554ms、旧試作29.094ms、約6.4倍低速。参照一致率は両者100%（調整に使用したデータ）。品質向上の証拠ではない。現行版の測定値に流用しない。

## 評価プロトコル・受入条件
- PIGの曲単位の固定train/validation/test分割。教師指番号を推論入力から除去し、固定指ありは別タスクとする。[APF_eval](https://github.com/PRamoneda/APF_eval) の版を固定し General/Highest/Soft/Recombination Matchを報告。曲単位の対応付きbootstrap信頼区間。学習・調整にtestを使用しない。
- 同一CPU、スレッド数、入力、実装版、依存、モデル重み、乱数種を記録。ウォームアップ、反復、p50/p95、音符/秒、ピークRSS、失敗率。ソルバー単体とI/O込みを分離。非対応曲と失敗を明示し共通範囲と全入力の結果を別集計。
- 単旋律、和音、保持音、半音階、連打、テンポ変化、100/1000/10000音符。参照運指との一致率、モデル上の制約違反数、推論失敗率を報告する。ピアニストによる評価は対象外とし、実際の弾きやすさや個人の好みは未評価とする。異なる目的関数の最小値を直接比較しない。
- 速度改善は固定長25状態の単旋律2次DPを候補とし、適用条件・同点規則を明示、現行汎用DPとのコスト・経路差分テストを行う。保持音・和音は汎用DPへフォールバック。
- 品質改善は指別自然位置、手サイズ、2D鍵盤、HMM、反復音型、学習重みのアブレーション。制約による教師譜拒否率も報告。SOTA超越は同条件の実測でのみ判定。
- 競合コード・データ・重みのライセンスを版ごとに確認。Chiralityは過去調査でAGPL-3.0-or-laterと報告されたが再確認が必要。原論文に基づく独立実装を優先し、未確認コードを転載しない。

関連: [高速化 #2](https://github.com/xmeta/bcno-apf/issues/2)、[研究目標 #3](https://github.com/xmeta/bcno-apf/issues/3)、[旧比較PR #4](https://github.com/xmeta/bcno-apf/pull/4)。
