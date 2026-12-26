# BCNO-APF | ピアノ自動運指生成

Rust製のコマンドラインツールです。非圧縮のMusicXMLに、親指を1、小指を5とする指番号を追加します。出力譜を楽譜ソフトで開き、実際に弾いて調整してください。

## 試す

RustとCargoがある環境で、プロジェクト直下から実行します。

```powershell
cargo run --release -- examples/scale.musicxml scale-fingered.musicxml
```

サンプルの右手はハ長調の上行音階（1 2 3 1 2 3 4 5）、左手はド・ミ・ソの和音（5 3 1）です。既存ファイルは上書きしません。別の出力名を指定してください。

## 自分の楽譜を使う

楽譜ソフトからピアノ1パートを非圧縮MusicXML（UTF-8、名前空間なしのscore-partwise）で書き出します。Windowsではビルド後に次のように実行できます。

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

## BEM-1 の使い方

既定は BEM-1 です。旧モデルと同じ譜面を比較できます。

```powershell
cargo run --release -- examples/repeat.musicxml fast.musicxml
cargo run --release -- examples/repeat.musicxml slow.musicxml --bpm 60
cargo run --release -- examples/repeat.musicxml old.musicxml --classic
```

同じドを16分音符で16回打つ例です。既定の重みでは120 BPMで1と2を交互に使い、60 BPMでは1を繰り返します。これは規則の動作例で、模範運指ではありません。

- 四分音符の毎分拍数は MusicXML の sound 要素の tempo 属性から読みます。小節内の変更と整数の offset に対応します。指定前は120 BPM、divisions 省略時は1です。表示用の metronome だけでは変更されません。`--bpm` は全曲を指定テンポ（1〜1000）に固定します。
- 同時発音を一つのイベントにまとめ、押さえ続ける音と新しい音の全指ペアを検査します。指順を守る割り当てだけを列挙し、和音の途中ではビームを切りません。既に保持している音同士の伸展コストは重ねて課しません。
- 指ペア10組ごとに自然・快適・実用範囲を定め、自然範囲と快適範囲からの距離の二乗をそれぞれ1倍、3倍して加算します。実用範囲外は禁止します。離鍵済みの音からの跳躍にはこの禁止を適用しません。距離の単位は白鍵幅の半分です。調査表の値を正の距離に限定し、2–5、3–5は仮設定としました。
- 鍵盤位置から指の基準位置を引いた値の平均を手の位置とみなし、各指のずれとイベント間の移動を評価します。移動1単位あたり20 msを下回る場合と150 ms未満の同指連打には追加コストがあります。連続する単音では直前2音を記憶し、上行・下行中の親指への連続した戻りや3–5–4、4–5–3を評価します。和音で単音履歴をリセットします。
- 身体寸法、速度閾値、重みは人体計測や演奏者評価で校正していません。鍵盤の奥行きや手の個人差は未対応です。旧モデルで解けた広い和音が新しい制約で解けない場合は `--classic` で比較できます。

## 指番号付き楽譜から重みを学習する

```powershell
cargo run --release -- train personal.weights teacher1.musicxml teacher2.musicxml
cargo run --release -- input.musicxml output.musicxml --weights personal.weights
```

教師譜には全打鍵の指番号が必要です。譜表の割り当ては通常の両手譜と同じです。制約に反する教師譜はエラーになります。出力先は新規ファイルを指定してください。学習結果を試す際は固定したい指番号だけを入力譜に残してください。

構造化パーセプトロンで指定順に5周します。初期重みを10倍し、手ごとに予測と教師の特徴量の差を各項目±10に制限して加算します。重みは0〜1000、全項目ゼロの更新は無効です。ファイルは `BEM-1` に続いて、指の伸縮と姿勢、手の移動、親指以外の交差、親指通過、黒鍵での親指・小指、高速同指連打、3音パターン、速度超過、異音同指の順に整数9個を記録します。

既定値は手動設定です。PIGデータは使用していません。学習の動作確認には合成譜を使いました。未知の曲での一致率や弾きやすさの向上は未検証です。

## MIDIから手と指のIKモーションを予測する（SKY-Piano）

`motion` は MIDI から 120 Hz の手と指の動きを予測し、CSV に書き出します。予測は2段階です。音符イベントから学習済みモデルが手首と5本の指の付け根の位置を予測し、指のIK（FABRIK）が押した指の先端を鍵盤の打鍵点へ移動させます。モデルと骨格は SKY-Piano（`O:\SKY-Piano`）の手の動きデータ `hand_imputed.csv.gz` で学習しました。

```powershell
cargo build --release
.\target\release\bcno-apf.exe motion input.mid motion.csv
.\target\release\bcno-apf.exe motion input.mxl motion.csv --body
.\target\release\bcno-apf.exe motion input.mid motion.csv --fps 60 --model models\sky-motion.model
.\target\release\bcno-apf.exe motion O:\SKY-Piano\data\P07\graded\mozart_k545_1\r1\fingering.csv.gz motion.csv --fingering
```

- 入力は SMF type 0/1 のピアノ MIDI（`.mid`、`.midi`）または MusicXML/MXL（`.xml`、`.musicxml`、`.mxl`）です。MIDI の制限は既存の MIDI 入力と同じです（16 MiB、MIDI 21〜108、同じチャンネルの同音の重なりなし）。MusicXML/MXL はピアノ1パート（大譜表）または2パート（第1パート右手、第2パート左手）を受け付け、テンポは楽譜の sound tempo を使います。音符は MIDI と同じように扱い、既定では BEM-1 の両手同時探索で手と指を割り当てます。`--split-midi N` は閾値で手を固定し、`--left` は左手単独譜用です。`--beam N` で探索幅を指定します。
- `--fingering` を付けると、入力は SKY-Piano の fingering.csv(.gz) と同じ列（onset, offset, pitch, velocity, hand, finger）の CSV になります。MIDI を読み直さず、その音符と運指で予測します。
- `--bpm N` は MIDI のテンポを固定します。MusicXML/MXL でも `--bpm N` を付けると楽譜のテンポより優先します。`--fps N` はフレームレート（1〜480、既定120）です。`--model FILE` を省略すると同梱の `models/sky-motion.model` を使います。`--body` を付けると、上半身の18マーカー（MOSA モデル）も同じ CSV の後ろに追記します（`--body-model FILE` で差し替え）。`--body-pose FILE.csv` を付けると、モデルの平均姿勢の代わりに、その CSV の18マーカー（x,y,z 列）の平均姿勢を奏者の基準姿勢として使います。
- 出力 CSV は新しいファイルに書き込みます。列は `frame,time_s` に続いて左手と右手の21マーカー×3軸（`LWrist_x` 〜 `RLF_z`、列名は hand_imputed.csv と同じ）。21マーカーは手首 Wrist と、各指4点の合計です（親指 TC,TM,TD,TF、人差し指 IM,IP,ID,IF、中指、薬指、小指）。単位は mm、座標は SKY-Piano の keyboard frame です（x は鍵盤に沿い低い音の側が正、y は奥行き、z は高さで鍵盤面が 0、打鍵時はマイナス）。
- 1フレームの計算: 77特徴量（指ごとの押下・接近・離鍵の減衰カーネルなど）から、手ごとの MLP（77→256→256→18）で手首と5つの指の付け根を出します。押している指は打鍵点（x=鍵盤中心、y,z=指の付け根からのオフセット）、離鍵後80 ms と打鍵前100 ms は滑らかにつなぎます。押していない指は休み姿勢です。
- `tools/motion_view.html` は手と上半身の動き CSV の簡易ビューアです。ブラウザで開き、予測 CSV と SKY-Piano の `hand_imputed.csv.gz` を選ぶと、鍵盤の上の手を上面と側面で重ねて再生できます。`--body` の予測 CSV では上半身の18マーカーも描きます。MOSA の `*_motion.csv` を選ぶと、上半身の正解を keyboard frame に直して重ねます。GT の `.gz` はブラウザ内で展開します。フレーム番号で対応付け、手と上半身の平均位置誤差（mm）を表示します。データは外部に送りません。

### モデルの学習と評価

学習と評価のスクリプトは Python 3（numpy、pandas、torch）で動きます。

```powershell
python tools\motion_train.py --data O:\SKY-Piano --out models\sky-motion.model --stride 2
python tools\motion_eval.py --data O:\SKY-Piano --model models\sky-motion.model --binary target\release\bcno-apf.exe --participants 7
python tools\motion_eval.py --data O:\SKY-Piano --model models\sky-motion.model --binary target\release\bcno-apf.exe --participants 7 --from-midi --max-per-participant 4
```

- `motion_train.py` は metadata/performances.csv から hand_imputed・fingering・midi がある演奏を選び、鍵盤位置 x(pitch)、指の骨長、休み姿勢、打鍵点オフセットを集計し、手ごとに MLP を学習します。`--participants`、`--exclude`、`--max-per-participant`、`--epochs`、`--hidden` を指定できます。同梱モデルは17人・1111演奏を学習しました（ストライド2、10エポック、約3分）。
- `motion_eval.py` は各演奏でツールを実行し、hand_imputed.csv.gz と比較します。指標は21マーカーの位置誤差（MPJPE、mm）、手首と指先の誤差、音符オンセット25 ms 後にどれかの手の指先が鍵盤上（\|x−鍵盤中心\|≦12 mm、z≦−2 mm）にある割合です。

留出評価（P03〜P06 の443演奏で学習し、P07 の手の動きがある全116演奏・920万フレーム・12,384音で評価）:

| 入力の運指 | MPJPE | 手首誤差 | 指先誤差 | 打鍵点に指先がある割合 |
|---|---:|---:|---:|---:|
| SKY-Piano の fingering（--fingering） | 38.2 mm | 41.8 mm | 37.8 mm | 82.3% |
| MIDI から BEM-1（--from-midi、P07 の4演奏） | 72.9 mm | 71.6 mm | 77.6 mm | 62.0% |

### 上半身の動きを追加する（MOSA）

`--body` は、肩・肘・手首・手・胴・頭の18マーカー（`RSHO, RELB, RWRA, RWRB, RFIN, LSHO, LELB, LWRA, LWRB, LFIN, C7, T10, CLAV, STRN, RFHD, LFHD, RBHD, LBHD`）を予測して、手の列の後ろに追記します。学習には MOSA（`O:\MOSA_dataset`）のピアノ演奏 `yp01`〜`yp08` の体の動き（120 Hz、34マーカー）と、動きに合わせた音符時刻 `align_notetime.csv` を使いました。MOSA には手と指の動きと MIDI がないため、上半身だけを予測します。

```powershell
.\target\release\bcno-apf.exe motion input.mid motion.csv --body
python tools\body_train.py --data O:\MOSA_dataset --out models/mosa-body.model --stride 4 --epochs 12
python tools\body_eval.py --data O:\MOSA_dataset --model models/mosa-body.model --binary target\release\bcno-apf.exe --participants yp08
```

- 座標は MOSA のピアノ四隅マーカー（Rightant, Rightpost, Leftant, Leftpost）から作る keyboard frame です。原点は4マーカーの中心、x は Rightant–Leftant の向きで低い音の側が正、y は奥行きで (Rightant, Leftant) の中点から (Rightpost, Leftpost) の中点へ向かう向き（奏者側が正）、z は鍵盤面から上の高さです。SKY-Piano の keyboard frame と同じ向きです。マーカーのラベルが入れ替わっている録音（ant と post が入れ替わった 6演奏と、Rightpost と Leftpost だけが入れ替わった 2演奏）は、体の中心と右肩の位置で各軸の向きを決めて同じ座標に直します。
- 音符は `align_notetime.csv` と `note.csv` の譜表から手を決めます（Staff 0 が右手、1 が左手）。速度と運指は MOSA にないため使いません。特徴量は手ごとの押下数・押下音の x・オンセット/離鍵カーネルなど41個です。
- 学習の目標は奏者ごとに平均姿勢を引いた値です。同梱モデルの `ymu` に学習奏者の平均姿勢を入れ、推論時に足します。これで奏者ごとの体格・座り方の固定差を覚えず、音符に追従する動きを学びます。
- 同梱モデルは `yp01`〜`yp08` の全272演奏・1,234,080フレーム（除外なし、ストライド4、12エポック、約1.5分）で学習しました。

留出評価（`yp08` を除く238演奏・1,076,490フレームで学習、`yp08` の34演奏・596,726フレームで評価）:

| 評価 | MPJPE（18マーカー） | 手首 | 手 | 腕全体 | 頭 | 平均姿勢の固定値 |
|---|---:|---:|---:|---:|---:|---:|
| `yp08` 留出 | 71.0 mm | 48.6 mm | 41.1 mm | 60.0 mm | 103.9 mm | 89.8 mm |
| 全データ学習・`yp08` での確認 | 65.0 mm | 44.9 mm | 38.9 mm | 54.6 mm | 96.0 mm | 86.3 mm |

8人全員の leave-one-performer-out 評価（各回で1人を除く7人の238演奏・ストライド4・12エポックで学習し、除いた1人の34演奏を全120 Hzフレームで評価。`yp01` と `yp08` の値は `body_eval.py` と一致）:

| 留出した奏者 | MPJPE（18マーカー） | 平均姿勢の固定値 |
|---|---:|---:|
| `yp01` | 50.8 mm | 69.3 mm |
| `yp02` | 58.0 mm | 77.2 mm |
| `yp03` | 55.1 mm | 70.6 mm |
| `yp04` | 81.7 mm | 95.9 mm |
| `yp05` | 60.7 mm | 80.7 mm |
| `yp06` | 66.6 mm | 83.7 mm |
| `yp07` | 61.4 mm | 82.6 mm |
| `yp08` | 71.1 mm | 89.8 mm |
| 平均（単純平均） | 63.2 mm | 81.2 mm |
| 平均（フレーム数で重み付け） | 63.5 mm | |

- `yp08` の 71.1 mm は8人の平均 63.2 mm より 7.9 mm 高いです（8人中7番目、最も高いのは `yp04` の 81.7 mm）。平均姿勢の固定値も `yp08` は 89.8 mm と平均 81.2 mm より高いため、`yp08` はもともと体格・座り方の固定差が大きい奏者です。`yp08` だけの留出結果は平均より難しい奏者の値で、やや悲観的な見積もりです。

### 制限

- `--body` の上半身予測は粗い参考値です。奏者の体格・座り方の固定差は音符からは分からないため、留出演奏の誤差は平均姿勢より約19 mm 小さいだけです（71.0 mm 対 89.8 mm）。頭と胴の誤差が大きく残ります。手首と手は音符に追従して約40〜50 mm の誤差です。
- 手の動きのデータがある演奏だけで検証しました。打鍵点の奥行きと高さは指の付け根からのオフセットで近似します。手モデルは手の向き・手首の回転・ペダルを予測しません。上半身は `--body` の18マーカーだけを予測します。
- `--from-midi` の精度は、BEM-1 の運指が演奏者の実際の運指と違う場合に下がります。演奏者の運指に近づけるには `--fingering` で運指を渡してください。
- 自動の手・指の割り当ては1演奏4096音までです。失敗したときは `--split-midi N` か `--left` を試してください。
- SKY-Piano は CC BY-NC-ND 4.0 と研究利用の追加許可で配布されています。データを再配布せず、研究利用の範囲で使ってください。同梱モデルはデータから学習した重みです。
- MOSA は CC BY 4.0 で配布されています。MOSA のデータは再配布せず、同梱するのは学習した重み `models/mosa-body.model` だけです。

## 探索と限界

既定の動的計画法は保持音、手の位置、単音履歴が等しい状態を統合し、モデル内の最小コストを求めます。左手はレの位置で鍵盤を左右反転して計算します。同点は指番号列の辞書順で決めます。長い曲ではメモリ消費が増えます。`--beam N` は各音で残す状態数を制限する近似探索です。解が消える場合があるので、失敗時はオプションを外し、同時発音数や固定指も確認してください。

## 開発と従来のベンチマーク

```powershell
cargo test --release
cargo run --release -- bench > results-v020.csv
```

従来の右手用合成データと評価関数は `bench` で実行できます。引数なしではヘルプを表示します。ベンチマーク専用の時間差による跳躍制限はMusicXML処理には適用せず、黒鍵の追加コストはベンチマークには適用しません。CSVは条件ごとに5回計測した中央値（マイクロ秒、検証と参照解計算を除く）、厳密解との比較、最大保持状態数、統合候補数を含みます。bench は BEM-1 の速度を測定しません。ビーム幅を広げても結果が単調に改善する保証はありません。

## 競合実装との比較（2026-12-22）

公開文書に基づく機能比較です。競合の実行・同一条件での速度測定は未実施です。公開ソースとOSI承認ライセンスは区別し、未確認のライセンスは断定しません。

| 実装 | 方式 | 入出力・特徴 | ライセンス |
|---|---|---|---|
| BCNO-APF | Rust・BEM-1イベントDP / Beam、classic | 非圧縮MusicXML、固定指、保持音、テンポ、重み学習 | リポジトリのライセンスを参照 |
| [PianoPlayer](https://github.com/marcomusy/pianoplayer) | 身体移動コスト・先読み探索 | MusicXML/MXL/MIDI/PIG、GUI、手サイズ、固定指 | 要確認 |
| [autofingering](https://github.com/thegreatkwanghyeon/autofingering) | HMM | MusicXML、PIG学習、CLI | MIT |
| [ArGNN / ArLSTM](https://github.com/PRamoneda/Automatic-Piano-Fingering) | 自己回帰GNN/LSTM | PIG/ThumbSet、学習済みモデル、研究用コード | 要確認 |
| [Chirality](https://pypi.org/project/chirality/) | DP、VNS、HMM、PPO | 複数ソルバー、身体コスト、PIG学習 | 要確認 |
| [piano_fingering](https://github.com/Kanma/piano_fingering) | 運指コスト探索 | MIDI音高列のPython API | MIT |
| [PianoFingering.jl](https://github.com/JuliaMusic/PianoFingering.jl) | モデルベースRL | MusicXML/PIG、実験的、2024年にアーカイブ | 要確認 |

身体モデルのコード比較、外部報告値、旧試作の実測記録と改善計画は [詳細技術資料](docs/competitive-analysis.md) を参照してください。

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

### Compressed MusicXML (.mxl)

    bcno-apf input.mxl output.mxl
    bcno-apf input.mxl output.musicxml
    bcno-apf input.musicxml output.mxl
    bcno-apf train model.weights annotated.mxl
    bcno-apf train-crf model.weights annotated.mxl

MXL input uses the first rootfile in META-INF/container.xml. Output is a new
single-score MXL archive, not a copy of the input archive: ancillary images,
other rootfiles and embedded assets are not preserved. UTF-8 score XML is
required, as for uncompressed input. Container XML is limited to 1 MiB and
score XML to 64 MiB when decompressed; these are not total process memory caps.
Existing output files are never overwritten.

### Explicit pitch-based hand assignment (experimental)

    bcno-apf input.mxl output.mxl --split-midi 60

Notes below the threshold use the left hand; notes at or above it use the
right hand, regardless of staff 1/2. The threshold is MIDI 22..108.
This is a fixed partition, not joint hand optimization. It preserves the
original staff layout and does not encode hand assignments in the output;
reuse the same option when processing that output. Training still uses staff
assignment. Do not combine with --left. Physical constraints remain unchanged.

### Experimental MIDI input

    bcno-apf input.mid output.json --split-midi 60

SMF type 0/1 with PPQN timing, explicit fixed pitch split or --left.
JSON contains tick intervals, PPQN, source track/channel, velocity, hand and
finger. Tempo changes affect BEM costs; pedal and program changes are ignored.
All tracks are treated as piano; percussion notes are rejected. Use a piano-only MIDI file. Note-on/off pairs must occur in the same track and channel.
No automatic hand assignment, MIDI training, or MIDI output yet.
Input limit 16 MiB; this is not a bound on solver memory or runtime.

### Two single-staff parts (experimental)

    bcno-apf input.musicxml output.musicxml --two-parts

Explicitly assigns the first part to the right hand and the second to the left.
Use only for two parts of the same piano performance with matching divisions
and matching cumulative measure boundaries (including pickups). Conflicting tempo events and multi-staff parts are rejected; with --bpm or --classic score tempo events are ignored.
The original part structure is preserved. Not automatic hand assignment; training
and MIDI input do not support this option.

### Parncutt span units

BEM-1 tests simultaneous and held-note finger spans against Parncutt
practical limits in **semitones** (MIDI pitch differences). The separate
keyboard metric x(p) has 14 positions per octave and is used for wrist
location and movement costs; it must not be compared to semitone thresholds.
The 2-5 span row follows Parncutt's published 2/2/5/6/8/10 values.
These are model assumptions, not validated personal hand-size limits.

Simultaneous same-pitch notes assigned to the same hand are treated as one
physical attack during MusicXML/MXL generation, held until the latest release.
The chosen finger is written to each original attack note; conflicting existing
fingerings are rejected. Different-onset overlaps, cross-hand duplicates and
training/MIDI normalization are not covered by this rule.

Legacy BEM-1 weights are incompatible. Retrain with train or train-crf; do not simply rename the header. Use the original commit and weights to reproduce historical results.

### Experimental joint hand assignment

```sh
bcno-apf input.mxl output.json --auto-hands --beam 16
bcno-apf input.musicxml output.json --auto-hands --allow-reattack
```

The JSON export leaves the source score unchanged. Both hands are assigned dynamically,
including with `--two-parts` (which selects the two-part parser, not fixed hands).
Existing finger numbers remain constraints but do not fix the hand.
The default beam is 16 (allowed 1..128), with at most 4096 normalized attacks
and 20 million transition attempts; additional state/trace caps apply.
Budget failure does not prove infeasibility. This is a heuristic, not an exact optimum.
Simultaneous same-key attacks share one physical attack. Different-onset overlapping
keys are rejected unless `--allow-reattack` explicitly permits shortening the earlier
physical hold. No notation is changed. Ties are merged; rows describe attack notes,
not tie continuations. Byte offsets refer to the decoded UTF-8 MusicXML string
(including the extracted root score for MXL), not ZIP offsets.
The JSON includes divisions, score tempo changes, default/override BPM, weights,
physical attack count, and per-row original and physical end ticks.
No inter-hand geometric collision or human accuracy guarantee is provided.

Joint assignment also accepts MusicXML/MXL output. It preserves staff and voice, adds fingering and a custom other-technical marker (bcno-apf:hand=left/right). Viewer rendering of the marker is not guaranteed. Use the original score for reruns; existing BCNO hand markers are rejected for joint XML export.

The joint JSON diagnostic inverted_key_pairs counts overlapping physical note pairs where the left-hand key is higher than the right-hand key (half-open intervals). It is not an anatomical collision detector or a penalty when cross_weight is zero.

Experimental option: --auto-hands --cross-weight 20. Integer 0..1000, default 0. JSON cost = base_bem_cost + cross_weight * inverted_key_pairs. Pilot calibration only; intentional hand crossings may be penalized.

Joint beam failures distinguish BeamExhausted (tick and original MIDI pitches), TransitionLimit, StateLimit and TraceLimit (tick). BeamExhausted does not prove global infeasibility.

Experimental --adaptive-beam (requires --auto-hands, incompatible with --beam) retries widths 16,32,64,128 only on BeamExhausted. Each attempt is capped at 5 million transitions, at most 20 million total; resource errors stop immediately. JSON records attempted_beams and successful beam. This is not an exact solver.

Joint preflight rejects an intrinsically infeasible simultaneous attack before beam search, reporting tick and MIDI pitches. Passing preflight is necessary, not sufficient: held notes and transitions are ignored. Adaptive attempts have a smaller per-attempt cap than fixed width; success and quality need not be monotonic in width. The transition cap is not a CPU or RSS cap.
