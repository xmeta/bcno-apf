# BCNO-APF | ピアノ自動運指生成

Rust製のコマンドラインツールです。非圧縮のMusicXMLに、親指を1、小指を5とする指番号を追加します。出力譜を楽譜ソフトで開き、実際に弾いて調整してください。

## 試す

RustとCargoがある環境で、プロジェクト直下から実行します。

```powershell
cargo run --release -- examples/scale.musicxml scale-fingered.musicxml
```

サンプルの右手はハ長調の上行音階（1 2 3 1 2 3 4 5）、左手はド・ミ・ソの和音（5 3 1）です。既存ファイルは上書きしません。別の出力名を指定してください。

## 自分の楽譜を使う

楽譜ソフトからピアノ1パートを非圧縮MusicXML（UTF-8、score-partwise）で書き出します。Windowsではビルド後に次のように実行できます。

```powershell
cargo build --release
.\target\release\bcno-apf.exe input.musicxml output.musicxml
.\target\release\bcno-apf.exe left.musicxml left-out.musicxml --left
.\target\release\bcno-apf.exe long.musicxml long-out.musicxml --beam 64
```

- 第1譜表を右手、第2譜表を左手として独立に解きます。譜表番号のない音は第1譜表です。左手単独の1段譜には `--left` を使います。
- 既存の technical/fingering（1音につき整数1個）は固定します。一部だけ指定したい場合は、再計算する音の指番号を楽譜ソフトで消してから入力します。
- 和音、休符、backup/forwardによる複声部、タイに対応します。タイは同じ手と音高でつなぎ、開始音にだけ指番号を追加します。
- 88鍵、整数の音価と変化記号、曲中で一定のdivisionsが前提です。圧縮MXL、MIDI、装飾音、指替え、譜表をまたぐ手の割り当て、ペダルや反復の演奏展開には対応していません。

## 探索と限界

同時に押さえる音には異なる指を割り当て、指の順序と間隔を制約します。左手は鍵盤をレの位置で左右反転して計算します。音の移動と指の移動のずれ、異なる鍵への同指移動、指の交差、黒鍵への親指・小指の使用にコストを加えます。テンポや手の大きさは考慮しません。演奏者による妥当性評価は未実施です。

既定の動的計画法は保持音と直前音が等しい状態を統合し、モデル内の最小コストを求めます。同点は指番号列の辞書順で決めます。長い曲ではメモリ消費が増えます。`--beam N` は各音で残す状態数を制限する近似探索です。解が消える場合があるので、失敗時はオプションを外し、同時発音数や固定指も確認してください。

## 開発と従来のベンチマーク

```powershell
cargo test --release
cargo run --release -- bench > results-v020.csv
```

従来の右手用合成データと評価関数は `bench` で実行できます。引数なしではヘルプを表示します。ベンチマーク専用の時間差による跳躍制限はMusicXML処理には適用せず、黒鍵の追加コストはベンチマークには適用しません。CSVは条件ごとに5回計測した中央値（マイクロ秒、検証と参照解計算を除く）、厳密解との比較、最大保持状態数、統合候補数を含みます。ビーム幅を広げても結果が単調に改善する保証はありません。


## 競合実装との比較（2026-12-22）

公開文書に基づく機能比較です。競合の実行・同一条件での速度測定は未実施です。公開ソースとOSI承認ライセンスは区別し、未確認のライセンスは断定しません。

| 実装 | 方式 | 入出力・特徴 | ライセンス |
|---|---|---|---|
| BCNO-APF | Rust・状態統合型厳密DP / Beam | 非圧縮MusicXML、固定指、保持音、譜表別処理 | リポジトリのライセンスを参照 |
| [PianoPlayer](https://github.com/marcomusy/pianoplayer) | 身体移動コスト・先読み探索 | MusicXML/MXL/MIDI/PIG、GUI、手サイズ、固定指 | 要確認 |
| [autofingering](https://github.com/thegreatkwanghyeon/autofingering) | HMM | MusicXML、PIG学習、CLI | MIT |
| [ArGNN / ArLSTM](https://github.com/PRamoneda/Automatic-Piano-Fingering) | 自己回帰GNN/LSTM | PIG/ThumbSet、学習済みモデル、研究用コード | 要確認 |
| [Chirality](https://pypi.org/project/chirality/) | DP、VNS、HMM、PPO | 複数ソルバー、身体コスト、PIG学習 | 要確認 |
| [piano_fingering](https://github.com/Kanma/piano_fingering) | 運指コスト探索 | MIDI音高列のPython API | MIT |
| [PianoFingering.jl](https://github.com/JuliaMusic/PianoFingering.jl) | モデルベースRL | MusicXML/PIG、実験的、2024年にアーカイブ | 要確認 |

### 定量比較（未測定）

| 実装 | PIG General / Highest / Soft / Recombination | CPU p50/p95 | Peak RSS | 成功率 |
|---|---|---|---|---|
| BCNO-APF | 未測定 | 未測定 | 未測定 | 未測定 |
| PianoPlayer | 未測定 | 未測定 | 未測定 | 未測定 |
| autofingering | 未測定 | 未測定 | 未測定 | 未測定 |
| ArGNNThumb-s | 再現待ち | 未測定 | 未測定 | 未測定 |
| Chirality | 未測定 | 未測定 | 未測定 | 未測定 |
| piano_fingering | 未測定 | 未測定 | 未測定 | 未測定 |
| PianoFingering.jl | 未測定 | 未測定 | 未測定 | 未測定 |

比較は [#3](https://github.com/xmeta/bcno-apf/issues/3) の研究目標および [#2](https://github.com/xmeta/bcno-apf/issues/2) の高速化と連動させます。各実装のコミット・依存関係・ライセンス・モデル/データ利用条件を固定し、同一PIG分割、[APF_eval](https://github.com/PRamoneda/APF_eval)、同一CPU/スレッド数で比較します。ソルバー単体と読み込み・推論・書き出しを含む時間は分離し、失敗・タイムアウト・非対応入力を除外せず報告します。共通対応範囲と全入力でのカバレッジを別集計します。合成楽譜の最適化コストは異なる目的関数間で直接比較しません。生データ、再現手順、信頼区間を公開可能な範囲で添付し、実証前にSOTAを主張しません。
