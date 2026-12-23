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
- 同じ譜表の複数声部が同じ手で重ねられない場合（15半音を超える重なり、または同じ鍵盤の重なり）は、`--repair-staff-overlaps` を指定すると後の番号の声部の音を反対の手へ移します。既定では移しません（固定手割り当てを保持します）。`--split-midi`、`--two-parts`、`--left`、`--classic` では使えません。移動した音は出力の `<staff>` に実際の手を反映します。移動先に5音を超える同時打鍵やハード競合が生じる場合は移動しません。
- 既存の technical/fingering（1音につき整数1個）は固定します。一部だけ指定したい場合は、再計算する音の指番号を楽譜ソフトで消してから入力します。
- 和音、休符、backup/forwardによる複声部、タイに対応します。タイは同じ手と音高でつなぎ、開始音にだけ指番号を追加します。
- 88鍵、整数の音価と変化記号、曲中で一定のdivisionsが前提です。圧縮MXL、MIDI、装飾音、指替え、任意の譜表をまたぐ手の割り当て、ペダルや反復の演奏展開には対応していません。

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
- 手の制約を満たす運指が一つもない手だけ、制約を大きな減点に変えて解き直します。先に押さえた音を早めに離すこと、同時打鍵の開きが実用範囲を超えることを許し、件数を標準エラーに表示します。緩めた箇所は、出力ファイル自体にも必ず記録します（MusicXMLは先頭のコメント `bcno-apf-relaxation-v1`、MIDIのJSONは `relaxation`）。楽譜に書かれた音の長さは変わりません。`--relaxation-report FILE.json` を付けると、早く離す音とその時刻、開きの超過を1件ずつJSONで書き出します。制約内で解ける手の結果は変わりません。`--beam` の探索が途中で行き詰まっただけの場合は、解がないとは言えないため、緩和せずエラーにします。`--strict` を付けると従来どおりエラーにします。片手に6音以上の同時打鍵は、引き続きエラーです。
- 指ペア10組ごとに自然・快適・実用範囲を定め、自然範囲と快適範囲からの距離の二乗をそれぞれ1倍、3倍して加算します。実用範囲外は禁止します。離鍵済みの音からの跳躍にはこの禁止を適用しません。距離の単位は白鍵幅の半分です。調査表の値を正の距離に限定し、2–5、3–5は仮設定としました。
- 鍵盤位置から指の基準位置を引いた値の平均を手の位置とみなし、各指のずれとイベント間の移動を評価します。移動1単位あたり20 msを下回る場合と150 ms未満の同指連打には追加コストがあります。連続する単音では直前2音を記憶し、上行・下行中の親指への連続した戻りや3–5–4、4–5–3を評価します。和音で単音履歴をリセットします。
- 身体寸法、速度閾値、重みは人体計測や演奏者評価で校正していません。鍵盤の奥行きや手の個人差は未対応です。旧モデルで解けた広い和音が新しい制約で解けない場合は `--classic` で比較できます。

## BEM-2 文脈依存モデル（実験的）

既定は BEM-1 のままです。`--context-model FILE` でオプトインします。

```powershell
cargo run --release -- input.musicxml output.musicxml --context-model model.bem2
```

- 対応する入力は MusicXML/MXL の固定手推論です。既定の譜表割り当て、`--left`、`--split-midi N`、`--two-parts` に加えて `--beam N` と `--bpm N` を使えます。
- 未対応の組み合わせはエラーになります。`--classic`、`--weights`、`--auto-hands`、`--allow-reattack`、`--cross-weight`、`--adaptive-beam`、MIDI入力は `--context-model` と併用できません。
- モデルファイルは UTF-8 のテキストです。1行目は `BEM-2-context-v1 BEM-1-semitone-v2 scale=100 ioi_ms=150`、2行目は特徴量9個の名前、続いて `single_normal`、`chord_normal`、`single_short`、`chord_short` の各文脈に0〜1000の整数重み9個を記録します。最大4096バイトで、ファイル全体を読み込む前に上限を検査します。
- 文脈は和音か単音か、直前の打鍵からの間隔が150ms以下か（最初の打鍵は常にnormal）で決まります。
- 入力は最大4096音です。既定の探索上限は遷移1000万回、層あたり状態10000、trace 100万行です。遷移上限はCPU時間やRSSの上限ではなく、検証・テンポ表・replay・メモリ確保は含みません。上限超過や実行不能時は理由とtickを報告します。
- 4文脈の重みが同じ定数なら BEM-1 と同じ結果になります。実曲での精度改善は未検証です。

### BEM-2 文脈依存モデルの学習

```powershell
cargo run --release -- train-context model.bem2 teacher.musicxml
cargo run --release -- train-context model.bem2 partial.musicxml
cargo run --release -- train-context model.bem2 teacher.musicxml alternate.musicxml
cargo run --release -- train-context model.bem2 piece1.musicxml --next piece2.musicxml
```

- 入力は MusicXML/MXL で、既定の譜表割り当て（第1譜表右手、第2譜表左手、左手は反射）を使います。`--left`、`--split-midi`、`--two-parts`、`--bpm` は学習では未対応です。出力先は新規ファイルで、既存ファイルは上書きしません。モデルは同一ディレクトリの一時ファイルへ書き込み・同期してから、同じファイルシステム上のハードリンクで公開します。ハードリンク非対応のファイルシステムでは失敗し、既存ファイルは変更しません。公開の成否はハードリンク成功時点で決まり、一時ファイルの削除失敗は警告のみで成功を返します（削除はベストエフォートで、残った一時ファイルは手動で削除できます）。
- 1つの学習譜（グループ）の先頭に出力モデル、続けて参照譜を指定します。`--next` で複数の曲を区切ります。1曲に参照譜が1つなら、少なくとも1つの指番号を指定した部分ラベル学習で、指番号のない音は自由ラベルになります。固定指が1つもない曲は拒否します。同じ曲の参照譜が複数ある場合は、音符とテンポが一致し、すべての音に指番号がある完全ラベルが必要です。複数参照の完全性は重複除去前に検証するため、同じ部分ラベル参照を2つ指定した場合も拒否します。同一の完全ラベル参照は重複除去します。
- 目的関数は、曲全体の参照（複数参照は音単位ではなく曲全体の選択肢）に対する厳密な前向き期待値セミリングDP（状態ごとに log-sum-exp で統合し、後ろ向きパスは使わない）から求める部分ラベル負対数尤度と、L2 正則化 0.005 w²（こう配 0.01 w）です。左手と右手は曲全体のスコアで結合されます。部分ラベル NLL は非凸であり、大域最適性は保証しません。
- 最適化は研究時の設定を踏襲します。初期重みは既定値の 1/10、各重みは 0〜10 に制限し、最大30回の外側反復でこう配方向のステップを最大24回半減して改善を探索します。更新後は重みを 0〜1000 の整数（scale=100）に量子化し、量子化後の目的関数を再評価します。
- 学習の遷移上限は既定で 20,000,000 回です。初期目的関数と候補・更新の評価で共有し、1回の分配計算ごとの局所上限は 1,000,000 回、層あたり状態数上限は 10,000 です。`resources` は学習予算で試行した遷移数、生成した一意状態の総数、層あたり最大状態数を表します。量子化後目的関数は新しい 20,000,000 回の予算で評価し、その消費量を `quantized_resources` に別記します。入力検証、テンポ解析、割り当ては資源数に含みません。停止理由 `stop` は `iteration_limit`、`no_improving_step`、`budget` のいずれかです。
- 学習結果は標準エラーへ `CONTEXT {JSON}` の1行で出力します。`initial_objective`（初期）、`final_objective`（最終）、`quantized_objective`（量子化後）、`updates`（更新回数）、`stop`（停止理由）、`projected_residual`（射影残差）、`resources`（学習消費資源）、`quantized_resources`（量子化後評価の消費資源）、`data_id`（学習データ識別子）、`model_version`（`BEM-2-context-v1`）、`binary_version` と `binary_commit`（バイナリのパッケージ版とビルド時の Git コミット）、`weights` を含みます。`data_id` は検証・重複除去・整列後のデータ（音符、テンポ、参照）の FNV-1a 64 ビット値です。コミットはビルド時に取得し、追跡ファイルに未コミットの変更があれば `-dirty` を付けます。Git の状態確認に失敗した場合は clean とみなさず `-dirty-unknown` を付けます。`BCNO_GIT_COMMIT` 環境変数で上書きでき、Git 情報を取得できない場合は `unknown` です。インクリメンタルビルドでも worktree を含む Git の HEAD・ブランチ参照・reflog・追跡ファイル変更を追跡して再埋め込みします。
- 学習入力は最大4096音/手で、文脈依存の入力検証と同じ制約で検証します。この学習CLIは PIG などの外部データを自動取得せず、実曲での精度改善は未検証です。

## 学習したモデルをBEM-1に加える（実験的）

    bcno-apf train-history model.history annotated1.musicxml annotated2.musicxml
    bcno-apf train-history model.history --score-list scores.txt
    bcno-apf input.musicxml output.musicxml --history-model model.history

指番号付き楽譜から「直前の2音でどの指を使ったか」と音程、白鍵・黒鍵の統計を学び、BEM-1のコストに加えます。指番号のない音があっても学習できます。`--classic`、`--context-model`、`--auto-hands` とは併用できません。学習済みモデルは同梱していません。

`--history-model` には、前後4音ずつを見る小さなニューラルネットも渡せます。学習はPythonで行います（numpyとtorchが必要）。

    python evaluation/window_model.py PIANOVAM_ROOT split-audit.json model.window

曲全体を読む再帰型ニューラルネットも使えます。比べた方式の中では一致率が最も高い方式です。学習データの準備を含む手順は[評価記録](evaluation/history.md)にあります。

    python evaluation/recurrent_model.py PIANOVAM FOR_ELISE works.json model.recurrent
    bcno-apf input.musicxml output.musicxml --history-model model.recurrent

第2回最終テストの一致率は次のとおりです（演奏どおりの打鍵時刻）。採点前に規則を固定し、1回だけ採点しましたが、入力の期待値ハッシュと対象の完全な一覧を事前に固定していなかったため、確証的な検定ではなく事後の記述的な結果として扱います。

| 方式 | 人手ラベル（11曲・1,800音） | 未使用の奏者4人（52曲・80,968音） |
|---|---:|---:|
| BEM-1＋再帰型ネット | 77.8% | 79.0% |
| BEM-1＋前後4音のネット | 74.9% | 76.4% |
| BEM-1 | 69.1% | 71.0% |
| 中村HMM 2次 | 68.8% | 69.1% |
| ArGNN（同じデータで再学習） | 68.2% | 68.0% |
| ArLSTM（同じデータで再学習） | 67.8% | 67.7% |

どの方式との差も95%区間が0を上回りました。ただし、標準ベンチマークのPIGでの結果ではなく、比べた方式の中での最高です。奏者4人のラベルは手の動きから導いた代理のラベルで、人手ではありません。音ごとに独立に指を選ぶため、同時に鳴る音に同じ指が付くことがあり、その件数はまだ数えていません。人手ラベルの奏者は学習データにも登場します。1,000音の処理に約0.4秒かかります。学習データは非営利ライセンス（CC-BY-NC-4.0）で、モデルは同梱していません。詳細は[第2回最終テストの記録](evaluation/second_test.md)を参照してください。

どのモデルでも、手の制約と、解がないときの緩和の条件は変わりません。

PianoVAMの学習用録音を曲ごとに分けた交差検証での、自動ラベルとの一致率は次のとおりです。

| 方式 | 一致率 |
|---|---:|
| BEM-1＋ニューラルネット | 79.2% |
| BEM-1＋統計 | 74.6% |
| BEM-1 | 74.2% |
| 中村HMM 2次 | 70.7% |

ニューラルネットの上乗せは+5.0ポイント（95%区間 +3.6〜+6.7）です。同じ分割を見ながら方式を選んだ探索的な結果で、録音の大半は一人の奏者のものです。人手ラベルでは未測定です。統計だけの差は誤差の範囲です。[評価記録](evaluation/history.md)を参照してください。

手順を先に固定し、学習に出てこない4人の奏者の17曲で1回だけ採点した最終テストの結果は次のとおりです。

| 方式 | 一致率 |
|---|---:|
| BEM-1＋ニューラルネット | 71.3% |
| BEM-1＋統計 | 67.1% |
| BEM-1 | 66.3% |
| ArGNN（公開モデル） | 64.0% |
| 中村HMM 2次 | 62.3% |
| ArLSTM（公開モデル） | 62.1% |

ニューラルネットとの差は、どの方式でも95%区間が0を上回りました。ただし、音数ではなく曲を等しく重み付けすると、BEM-1とArGNNに対する差の区間は0を含みます（結果を見た後に加えた確認）。また、自動ラベルとの一致率であり、採点できたのは29,281音のうち13,593音です。ArGNNとArLSTMは別のデータで学習した公開モデルなので、対等な条件の比較ではありません。[最終テストの記録](evaluation/final_test.md)を参照してください。

## 指番号付き楽譜から重みを学習する

```powershell
cargo run --release -- train personal.weights teacher1.musicxml teacher2.musicxml
cargo run --release -- input.musicxml output.musicxml --weights personal.weights
```

教師譜には全打鍵の指番号が必要です。譜表の割り当ては通常の両手譜と同じです。制約に反する教師譜はエラーになります。出力先は新規ファイルを指定してください。学習結果を試す際は固定したい指番号だけを入力譜に残してください。

構造化パーセプトロンで指定順に5周します。初期重みを10倍し、手ごとに予測と教師の特徴量の差を各項目±10に制限して加算します。重みは0〜1000、全項目ゼロの更新は無効です。ファイルは `BEM-1` に続いて、指の伸縮と姿勢、手の移動、親指以外の交差、親指通過、黒鍵での親指・小指、高速同指連打、3音パターン、速度超過、異音同指の順に整数9個を記録します。

既定値は手動設定です。PIGデータは使用していません。学習の動作確認には合成譜を使いました。未知の曲での一致率や弾きやすさの向上は未検証です。

## 探索と限界

探索の内部では、速さを優先した簡易なハッシュを使います。悪意を持って作られた楽譜では極端に遅くなる可能性があるため、信頼できない入力を受け付けるサービスで使う場合は、実行時間を制限してください。

既定の動的計画法は保持音、手の位置、単音履歴が等しい状態を統合し、モデル内の最小コストを求めます。左手はレの位置で鍵盤を左右反転して計算します。同点は指番号列の辞書順で決めます。長い曲ではメモリ消費が増えます。`--beam N` は各音で残す状態数を制限する近似探索です。解が消える場合があるので、失敗時はオプションを外し、同時発音数や固定指も確認してください。

## 開発と従来のベンチマーク

```powershell
cargo test --release
cargo run --release -- bench > results-v020.csv
```

従来の右手用合成データと評価関数は `bench` で実行できます。引数なしではヘルプを表示します。ベンチマーク専用の時間差による跳躍制限はMusicXML処理には適用せず、黒鍵の追加コストはベンチマークには適用しません。CSVは条件ごとに5回計測した中央値（マイクロ秒、検証と参照解計算を除く）、厳密解との比較、最大保持状態数、統合候補数を含みます。bench は BEM-1 の速度を測定しません。ビーム幅を広げても結果が単調に改善する保証はありません。

## 競合実装との比較（2026-12-22）

公開文書に基づく機能比較です。同一条件での速度測定は未実施です。公開ソースとOSI承認ライセンスは区別し、未確認のライセンスは断定しません。

| 実装 | 方式 | 入出力・特徴 | ライセンス |
|---|---|---|---|
| BCNO-APF | Rust・BEM-1イベントDP / Beam、classic、実験的BEM-2文脈依存 | 非圧縮MusicXML、固定指、保持音、テンポ、重み学習、BEM-2モデル読み込み・学習 | リポジトリのライセンスを参照 |
| [PianoPlayer](https://github.com/marcomusy/pianoplayer) | 身体移動コスト・先読み探索 | MusicXML/MXL/MIDI/PIG、GUI、手サイズ、固定指 | 要確認 |
| [autofingering](https://github.com/thegreatkwanghyeon/autofingering) | HMM | MusicXML、PIG学習、CLI | MIT |
| [ArGNN / ArLSTM](https://github.com/PRamoneda/Automatic-Piano-Fingering) | 自己回帰GNN/LSTM | PIG/ThumbSet、学習済みモデル、研究用コード | 要確認 |
| [Chirality](https://pypi.org/project/chirality/) | DP、VNS、HMM、PPO | 複数ソルバー、身体コスト、PIG学習 | 要確認 |
| [piano_fingering](https://github.com/Kanma/piano_fingering) | 運指コスト探索 | MIDI音高列のPython API | MIT |
| [PianoFingering.jl](https://github.com/JuliaMusic/PianoFingering.jl) | モデルベースRL | MusicXML/PIG、実験的、2024年にアーカイブ | 要確認 |

身体モデルのコード比較、外部報告値、旧試作の実測記録と改善計画は [詳細技術資料](docs/competitive-analysis.md) を参照してください。

### 定量比較（2026-12-23、PianoVAM 人手ラベル）

PIGは入手できないため、PianoVAMの人手ラベル1,800個（11録音）で比べました。解けなかった区間は不正解と数えます。

| 実装 | 全ラベルの一致率 | 予測できたラベル | BEM-1が解けた区間だけの一致率 |
|---|---:|---:|---:|
| BCNO-APF BEM-1（既定、制約緩和あり） | 69.1% | 1798 | 75.9% |
| BCNO-APF BEM-1（`--strict`） | 37.9% | 900 | 75.9% |
| BCNO-APF classic | 41.1% | 1050 | 71.4% |
| 中村HMM 2次（PianoVAMで学習） | 68.4% | 1798 | 77.3% |
| Parncutt規則＋学習重み（Chirality） | 67.4% | 1798 | 72.4% |
| ArLSTM（公開重み） | 67.8% | 1798 | 72.0% |
| ArGNN（公開重み） | 66.1% | 1798 | 69.3% |
| PianoPlayer | 45.7% | 1798 | 49.6% |

既定のBEM-1と中村HMM 2次の差は+0.6ポイントで、95%区間は-2.7〜+4.7ポイントです。優劣はまだ言えません。条件、信頼区間、限界は[評価記録](evaluation/external.md)を参照してください。速度とメモリの同条件比較は未測定です。autofingering、piano_fingering、PianoFingering.jlは未測定です。

比較は [#3](https://github.com/xmeta/bcno-apf/issues/3) の研究目標および [#2](https://github.com/xmeta/bcno-apf/issues/2) の高速化と連動させます。各実装のコミット・依存関係・ライセンス・モデル/データ利用条件を固定し、同一PIG分割、[APF_eval](https://github.com/PRamoneda/APF_eval)、同一CPU/スレッド数で比較します。ソルバー単体と読み込み・推論・書き出しを含む時間は分離し、失敗・タイムアウト・非対応入力を除外せず報告します。共通対応範囲と全入力でのカバレッジを別集計します。合成楽譜の最適化コストは異なる目的関数間で直接比較しません。生データ、再現手順、信頼区間を公開可能な範囲で添付し、実証前にSOTAを主張しません。

### Compressed MusicXML (.mxl)

    bcno-apf input.mxl output.mxl
    bcno-apf input.mxl output.musicxml
    bcno-apf input.musicxml output.mxl
    bcno-apf train model.weights annotated.mxl
    bcno-apf train-crf model.weights annotated.mxl
    bcno-apf train-context model.bem2 annotated.mxl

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

`--repair-midi` を付けると、既定では拒否する次の入力を直して読みます（`midi-timeline` でも使えます）。直した件数は出力JSONの `midi_repairs` に書きます。付けない場合の動作と出力は変わりません。

- 同じトラック・チャンネルで同じ鍵がまだ鳴っているうちの再打鍵: note-off は古い打鍵から順に対応づけ、前の音は次の打鍵の時刻で切ります。同じ時刻の重複打鍵は、いちばん遅い終わりと最大のベロシティを持つ1音にまとめます。古い打鍵から対応づけるのは決めごとの一つで、元の演奏の意図と一致するとは限りません。
- 別のトラックや別のチャンネルで同じ鍵が重なる場合は直しません（既定と同じく、そのまま読みます）。
- 対応する note-on のない note-off は無視し、長さ0の音は捨てます。
- トラックの終わりまで閉じていない音は、そのトラックの最後のイベントの時刻で閉じます。
- 同じ時刻に違うテンポがある場合は、後に読んだもの（後のトラック、同じトラックでは後の出現）を使います。
- 打楽器チャンネル（チャンネル10）と音域（MIDI 21〜108）外の音は捨てます。

タイプ2形式とSMPTEの時間指定は、`--repair-midi` を付けても拒否します。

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

Staff repair is opt-in and is not used by fixed-hand training or solver-only benchmarks. Tied notes, pinned notes, and notes without an explicit staff are not moved. It cannot be combined with `--auto-hands`. The heuristic is not a guarantee of feasibility.

### Staff overlap repair limitations

The opt-in repair considers numeric voice labels only and is disabled when either hand is empty. Pinned notes, tied notes and notes without explicit staff are not moved. MIDI and auto-hands modes are incompatible. Conflict-edge construction is worst-case O(n^2) per rebuild, and edges are rebuilt after each move. This heuristic does not guarantee solver feasibility. Training and solver-only benchmarks retain unrepaired fixed-hand assignments.
