# BCNO-APF | ピアノ自動運指生成

Rust製のコマンドラインツールです。MusicXML（非圧縮または圧縮MXL）に、親指を1、小指を5とする指番号を追加します。MIDI入力（指番号をJSONで出力）と両手の自動割り当ても実験的に使えます。出力譜を楽譜ソフトで開き、実際に弾いて調整してください。

日ごとの変更は[変更履歴](CHANGELOG.md)にまとめています。

## 試す

RustとCargoがある環境で、プロジェクト直下から実行します。

```powershell
cargo run --release -- examples/scale.musicxml scale-fingered.musicxml
```

サンプルの右手はハ長調の上行音階（1 2 3 1 2 3 4 5）、左手はド・ミ・ソの和音（5 3 1）です。既存ファイルは上書きしません。別の出力名を指定してください。

## 対応範囲

### 運指の推論

| 使い方 | 入力 | 出力 | 手の割り当て | 併用できないもの | 位置づけ |
|---|---|---|---|---|---|
| BEM-1（既定） | MusicXML、MXL、MIDI | MusicXML、MXL（MIDIはJSON） | 譜表（既定）、`--left`、`--split-midi N`、`--two-parts` | — | 標準 |
| BEM-1＋学習モデル（`--history-model FILE`） | MusicXML、MXL、MIDI | 同上（自動割り当てはJSONも可） | 同上、`--auto-hands` | `--classic`、`--context-model` | 実験的 |
| 学習モデルによる手の割り当て（`--hand-model FILE`） | MusicXML、MXL、MIDI | MusicXML、MXL（MIDIはJSON） | 音ごとに学習モデルで選ぶ | `--left`、`--split-midi`、`--two-parts`、`--repair-staff-overlaps`、`--classic`、`--context-model`、`--auto-hands` | 実験的 |
| 旧モデル（`--classic`） | MusicXML、MXL | MusicXML、MXL | 譜表、`--left`、`--split-midi N`、`--two-parts` | `--weights`、`--bpm`、`--strict`、`--relaxation-report`、`--history-model`、`--context-model`、`--auto-hands`、`--repair-staff-overlaps`、MIDI入力 | 比較用 |
| BEM-2 文脈依存モデル（`--context-model FILE`） | MusicXML、MXL、MIDI | MusicXML、MXL、JSON（MIDI入力） | 譜表、`--left`、`--split-midi N`、`--two-parts`（MusicXML/MXLのみ） | `--classic`、`--weights`、`--history-model`、`--auto-hands`、`--repair-midi` | 実験的 |
| 両手の同時割り当て（`--auto-hands`） | MusicXML、MXL、MIDI | JSON、MusicXML、MXL（MIDI入力はJSONのみ） | 音ごとに両手から選ぶ（`--two-parts` 可） | `--left`、`--split-midi`、`--classic`、`--strict`（MIDIでは使える）、`--relaxation-report`、`--context-model`、`--repair-staff-overlaps` | 実験的 |

- MIDI入力（実験的）は BEM-1 と固定手BEM-2 に対応します。BEM-1では `--left`、`--split-midi N`、`--hand-model FILE`、`--auto-hands`、BEM-2では `--left` または `--split-midi N` が必要です。出力は `.json` だけです。
- `--history-model` に渡せるのは、`train-history` で学習した指の移り方の統計、`evaluation/window_model.py` で学習した前後4音のネット、`evaluation/recurrent_model.py` で学習した曲全体の再帰型ネット、`evaluation/encoder_study.py` で学習した2種類のネットの平均、`research/event_encoder/export_event.py` で書き出した打鍵のまとまりを見るネット（EventV1。単独でもほかのネットとの平均でも使えます。学習済みの重みは公開していません）です。
- `--allow-reattack`、`--cross-weight`、`--adaptive-beam` は `--auto-hands` が必要です。`--adaptive-beam` と `--beam` は併用できません。
- 譜表の重なりの修復（`--repair-staff-overlaps`）は譜表による割り当てでだけ使えます。`--left`、`--split-midi`、`--two-parts`、`--auto-hands`、`--classic`、MIDI入力とは併用できません。
- MusicXML の出力は、出力ファイル名が `.mxl` で終わると圧縮MXL、それ以外では非圧縮で書き出します。MusicXML/MXL入力での `--auto-hands` は `.json` ならJSON、`.musicxml`・`.xml`・`.mxl` なら楽譜を書き出します。既存ファイルは上書きしません。

### 学習

| コマンド | 入力 | 出力 | 手の割り当て | 使い道 |
|---|---|---|---|---|
| `train` | 全音に指番号のある MusicXML、MXL | BEM-1 の重み | 譜表のみ | `--weights` |
| `train-crf` | 指番号付きの MusicXML、MXL | BEM-1 の重み | 譜表のみ | `--weights` |
| `train-context` | 指番号付きの MusicXML、MXL | BEM-2 のモデル | 譜表のみ | `--context-model`（実験的） |
| `train-history` | 指番号付きの MusicXML、MXL | 指の移り方の統計 | 譜表のみ | `--history-model`（実験的） |
| `evaluation/window_model.py`、`evaluation/recurrent_model.py` | 評価用データ（Python、numpy と torch が必要） | ニューラルネット | — | `--history-model`（実験的） |
| `evaluation/encoder_study.py` | 同上 | 2種類のニューラルネットの平均 | — | `--history-model`（実験的） |
| `evaluation/hand_model.py` | 同上 | 左右の手を選ぶニューラルネット | — | `--hand-model`（実験的） |

### 補助

| コマンド | 入力 | 出力 |
|---|---|---|
| `check-context`、`release-context` | MusicXML、MXL | 標準出力 |
| `export-partial-context` | MusicXML、MXL | 非圧縮XML |
| `midi-timeline` | MIDI | JSON（指番号なし） |
| `pack-model` | テキスト形式のニューラルネット | バイナリ形式のニューラルネット |

- 未対応: MIDIの出力、MIDIでの学習、装飾音の運指、指替え、ペダルや反復の演奏展開。
- 各形式の詳細は[圧縮MusicXML](#圧縮musicxmlmxl)、[MIDI入力](#midi入力実験的)、[手の割り当て](#手の割り当て)、[補助のコマンド](#補助のコマンド)を参照してください。

## 自分の楽譜を使う

楽譜ソフトからピアノ1パートをMusicXML（UTF-8、名前空間なしのscore-partwise）で書き出します。非圧縮のMusicXMLでも圧縮MXLでも読めます。ビルドには Rust 1.89 以降が必要です（`Cargo.toml` の `rust-version`）。Windowsではビルド後に次のように実行できます。

```powershell
cargo build --release
.\target\release\bcno-apf.exe input.musicxml output.musicxml
.\target\release\bcno-apf.exe left.musicxml left-out.musicxml --left
.\target\release\bcno-apf.exe long.musicxml long-out.musicxml --beam 64
```

- 第1譜表を右手、第2譜表を左手として独立に解きます。譜表番号のない音は第1譜表です。左手単独の1段譜には `--left` を使います。音高で分ける方法、2パートの譜、両手の自動割り当ては[手の割り当て](#手の割り当て)を参照してください。
- 同じ譜表の複数声部が同じ手で重ねられない場合（15半音を超える重なり、または同じ鍵盤の重なり）は、`--repair-staff-overlaps` を指定すると後の番号の声部の音を反対の手へ移します。既定では移しません（固定手割り当てを保持します）。`--split-midi`、`--two-parts`、`--left`、`--classic` では使えません。移動した音は出力の `<staff>` に実際の手を反映します。移動先に5音を超える同時打鍵やハード競合が生じる場合は移動しません。制限は[譜表の重なりの修復](#譜表の重なりの修復)を参照してください。
- 既存の technical/fingering（1音につき整数1個）は固定します。一部だけ指定したい場合は、再計算する音の指番号を楽譜ソフトで消してから入力します。
- 和音、休符、backup/forwardによる複声部、タイに対応します。タイは同じ手と音高でつなぎ、開始音にだけ指番号を追加します。同じ鍵盤で別の時刻にタイを持つ声部が複数あってもかまいません。声部は楽譜に1つずつ書かれるので、タイは曲全体を読んでから時刻の順につなぎ、同じ時刻ではタイの終わりを新しい打鍵より先に扱います。タイの終わりは、その時刻にちょうど終わるタイに、同じ声部のものを優先してつなぎます。ちょうど終わるタイがなければ同じ声部のタイに、それもなければ最初に開いたタイにつなぎますが、時刻が合わないのでエラーになります。`--repair-score` は、タイの音のあいだに隙間がある場合だけ2つの打鍵に分けて直し、まだ鳴っている音の途中にタイの終わりが来る場合は `--repair-score` でもエラーです。タイは別の声部へ続けてもかまいません。タイで止まるのは、タイの終わりの音につながる始まりの音がないとき（「タイの開始音がありません」）、同じ声部でまだ鳴っている音の上に同じ鍵盤のタイがもう一度始まるとき（「タイが重複しています」）、タイでつながる音の時刻か指番号が合わないとき（「タイの時刻または指番号が一致しません」）です。どれも、タイの終わりの音（重複のときはあとから始めたタイの音）の小節番号と楽譜の綴りの音名を示し、合わないときは隙間・重なり・指番号の違いのどれかも示します。
- タイの開始だけがあって終わりがない音（そのタイを持つ声部の同じ鍵盤が、タイの続きなしにもう一度出てくる場合や、曲の終わりまで続きがない場合）は、止めずにタイなしの音として読みます。その数と開始音の小節（最初の8小節まで）を注意として表示し、`--auto-hands` の JSON には `unended_ties` に数を書きます。同じ声部で、まだ鳴っている音の上に同じ鍵盤のタイがもう一度始まる場合はエラーです。これは運指を求めるための読み方で、楽譜は直しません。MusicXML に書き出す楽譜でも、終わりのないタイの印（`<tie>`、`<tied>`）はそのまま残ります。
- キュー音符（`<cue/>` のある音）は他パートの目安で鳴らさない音なので、時間だけ進めて打鍵としては読まず、指番号も付けません。和音の中にキュー音符と弾く音が混ざっていてもかまいません。
- 88鍵、整数の音価と変化記号、曲中で一定のdivisionsが前提です。指替え、ペダルや反復の演奏展開には対応していません。
- 装飾音（`<grace/>` のある音）は時間を持たないものとして飛ばし、指番号を付けません。`steal-time-previous` などの時間の属性も使いません。装飾音に書かれている指番号はそのまま残し、運指の制約にもしません。飛ばした数と小節（楽譜の `<measure>` を全パートで数え、最初の8小節まで、残りは「ほかN小節」）を注意として表示し、`--auto-hands` の JSON には `grace_notes_skipped` に数を書きます。装飾音とタイでつながる本音符の楽譜は、タイの開始音がないためエラーになります。装飾音に書いた手の指定（`bcno-apf:hand-pin`）もエラーです。学習でも装飾音は読み飛ばします。

### 圧縮MusicXML（.mxl）

    bcno-apf input.mxl output.mxl
    bcno-apf input.mxl output.musicxml
    bcno-apf input.musicxml output.mxl
    bcno-apf train model.weights annotated.mxl
    bcno-apf train-crf model.weights annotated.mxl
    bcno-apf train-context model.bem2 annotated.mxl

MXLの入力は `META-INF/container.xml` の最初の rootfile を使います。出力は入力アーカイブの複製ではなく、楽譜1つだけを収めた新しいMXLです。画像などの付属ファイル、ほかの rootfile、埋め込まれた資源は残りません。楽譜のXMLは、非圧縮の入力と同じくUTF-8が必要です。展開後の大きさは container.xml が1 MiB、楽譜のXMLが64 MiBまでです。非圧縮のMusicXML入力も64 MiBまでです（実際に読み込むUTF-8バイト数の制限です）。これはプロセス全体のメモリ、ZIPアーカイブ全体、CPU時間の上限ではありません。既存の出力ファイルは上書きしません。

### MIDI入力（実験的）

    bcno-apf input.mid output.json --split-midi 60
    bcno-apf left.mid left.json --left

- PPQN の時間単位を使う SMF タイプ0/1 に対応します。拡張子 `.mid` または `.midi` で判定します。`--split-midi N`、`--left`、`--hand-model FILE`、`--auto-hands` のいずれかが必要です。
- 出力はJSONで、tick単位の発音区間、PPQN、元のトラックとチャンネル、ベロシティ、手、指番号を含みます。制約を緩めた場合は `relaxation` も含みます。
- テンポ変更はBEMのコストに反映します。ペダルとプログラムチェンジは無視します。`--beam`、`--bpm`、`--weights`、`--history-model`、`--strict`、`--relaxation-report`、`--repair-midi` も使えます。
- すべてのトラックをピアノとして扱い、打楽器の音は拒否します（`--repair-midi` では捨てます）。ピアノだけのMIDIファイルを使ってください。ノートオンとノートオフは同じトラック・同じチャンネルで対になっている必要があります。
- MIDIでの学習、MIDIの出力にはまだ対応していません。
- 入力は16 MiBまでです。ソルバーのメモリや実行時間の上限ではありません。

`--repair-midi` を付けると、既定では拒否する次の入力を直して読みます（`midi-timeline` でも使えます）。直した件数は出力JSONの `midi_repairs` に書きます。付けない場合の動作と出力は変わりません。

- 同じトラック・チャンネルで同じ鍵がまだ鳴っているうちの再打鍵: note-off は古い打鍵から順に対応づけ、前の音は次の打鍵の時刻で切ります。同じ時刻の重複打鍵は、いちばん遅い終わりと最大のベロシティを持つ1音にまとめます。古い打鍵から対応づけるのは決めごとの一つで、元の演奏の意図と一致するとは限りません。
- 別のトラックや別のチャンネルで同じ鍵が重なる場合は直しません（既定と同じく、そのまま読みます）。
- 対応する note-on のない note-off は無視し、長さ0の音は捨てます。
- トラックの終わりまで閉じていない音は、そのトラックの最後のイベントの時刻で閉じます。
- 同じ時刻に違うテンポがある場合は、後に読んだもの（後のトラック、同じトラックでは後の出現）を使います。
- 打楽器チャンネル（チャンネル10）と音域（MIDI 21〜108）外の音は捨てます。

タイプ2形式とSMPTEの時間指定は、`--repair-midi` を付けても拒否します。

## 手の割り当て

既定では第1譜表を右手、第2譜表を左手とし、左手単独の1段譜には `--left` を使います（[自分の楽譜を使う](#自分の楽譜を使う)）。そのほかに次の方法があります。

### 音高による固定分割（実験的）

    bcno-apf input.mxl output.mxl --split-midi 60

しきい値より低い音を左手、しきい値以上の音を右手にし、第1・第2譜表は見ません。しきい値はMIDIの22〜108です。固定の分割であり、両手をまとめて最適化するものではありません。元の譜表の配置を残し、手の割り当ては出力に記録しないため、その出力を再び処理するときは同じオプションを付けてください。学習は引き続き譜表で割り当てます。`--left` とは併用できません。手の物理的な制約は変わりません。

### 2つの1段譜パート（実験的）

    bcno-apf input.musicxml output.musicxml --two-parts

1つ目のパートを右手、2つ目のパートを左手に明示的に割り当てます。同じピアノ演奏の2パートで、divisions と、弱起を含む小節の累積の区切りが一致する場合だけ使ってください。食い違うテンポ指定と、複数の譜表を持つパートは拒否します。`--bpm` か `--classic` を付けると楽譜のテンポ指定は無視します。元のパート構成は残ります。自動の割り当てではありません。学習とMIDI入力では使えません。

### 学習モデルによる割り当て（実験的）

```sh
bcno-apf input.mid output.json --repair-midi --hand-model model.hands --history-model model.recurrent
bcno-apf input.mxl output.mxl --hand-model model.hands
```

- 曲全体の音を読む双方向LSTMが、音ごとに左手で弾く確率を求めます。決めた手で、通常の固定手と同じように左右別に運指を解きます。`--strict`、`--relaxation-report`、`--history-model` も同じように使えます。
- 同時に打つ音が片手に6鍵以上、または15半音を超えて集まった場合は、確率の損失が最も小さい分け方に直します。両手でも弾けない和音はそのまま残します。直すのは同時の打鍵だけで、保持音との組み合わせは見ません。両手の衝突も検査しません。
- MusicXMLでは譜表を使わずに手を決めます。譜表と声部は変えず、指番号と一緒に独自の other-technical マーカー（`bcno-apf:hand=left/right`）を書きます。このマーカーが既にある楽譜は拒否します。
- モデルはリポジトリに含めていません。`evaluation/hand_model.py` で学習します。比較の結果は [evaluation/hands.md](evaluation/hands.md)、別のデータ6曲での採点は [evaluation/sky_piano.md](evaluation/sky_piano.md) にあります。

### 両手の同時割り当て（実験的）

```sh
bcno-apf input.mxl output.json --auto-hands --beam 16
bcno-apf input.musicxml output.json --auto-hands --allow-reattack
bcno-apf input.mxl output.mxl --auto-hands --beam 64 --cross-weight 20 --history-model model.recurrent
bcno-apf input.mid output.json --auto-hands --beam 64 --cross-weight 20 --repair-midi --history-model model.recurrent
```

- `--history-model` を付けると、まずBEMで両手を割り当て、その手を固定して左右別に学習モデルとBEMで運指を解き直します。BiLSTMは各手の全音列を参照します。ビーム幅は最初の割り当てだけに適用します。再計算では制約を緩めず、失敗時はエラーにします。交差の減点がないと左右が逆になることがあります。
- `--auto-hands --history-model model.recurrent --hand-candidates 8` で、BiLSTMの評価を手の選択にも使えます（実験的、1〜8、既定1）。2以上では、探索中に同じ両手の状態に達しても、それまでの左右手の割り当てが異なる経路を複数残します。指だけが異なる経路は各状態で最も低コストのものを残します。最終的に割り当てが異なる候補をBEMと交差の合計コスト順に最大指定数だけ取り出し、各候補で両手の運指を解き直します。
- 状態ごとの履歴数は指定数を上限とし、記録が100万件に収まるよう `100万 ÷ (ビーム幅 × 発音時刻の数)` の整数部分までに制限します。ビームから外れた状態は復元できず、候補が1つしか残らない場合もあります。履歴の比較と再計算の時間は候補数に応じて増えます。
- 指定時のJSONで、追加オプションを使わない場合の `hand_candidate_scores` は各候補の再計算コストに交差の減点（学習モデル単位に換算した `10 × cross_weight × inverted_key_pairs`）を加えた値です。`selected_hand_candidate` は最小値を取る最初の候補の番号（1始まり）です。これは運指の推定コストによる比較で、手の正解確率ではありません。
- 学習モデル併用時のJSONでは、`assignment_cost` が初回の探索コスト、`refingering_cost` が左右の再計算コストの合計（学習モデルの単位、交差分を除く）、`cost` が最終運指のBEMと交差分の合計です。
- MIDIで保持音のため探索が行き詰まる場合、`--release-on-block` を付けると最初の BeamExhausted の時刻をまたぐ全保持音をそこで離し、同じ幅で1度だけ再試行します。各試行は遷移1,000万回までです。`--adaptive-beam` とは併用できません。探索幅の不足でも起こり得るため、JSONの `early_releases` を確認してください。`end_tick` はMIDI読み込み後の値を残し、実際の離鍵は `physical_end_tick` に記録します。
- MIDIの `--auto-hands` では、どの幅の探索も BeamExhausted で止まったときだけ、最後に、押さえたままの音が次の打鍵を妨げる所でその音を離せる探索をします（#333）。演奏のMIDIでは、前の音を少し長く押さえたまま次を弾くことが多く、記譜の上では打鍵の時刻にちょうど終わる音がまだ押さえられて、どちらの手でも次の打鍵に届かなくなるためです。離すのは、その打鍵で使う指、または打鍵と一緒には届かない指で押さえている音だけで、1音ごとに手を決めた運指の緩和と同じ減点（重みの合計の4倍）を付けます。同時打鍵の開きなど、ほかの制約は緩めません。固定幅ではその幅で1度、`--adaptive-beam` では幅16と64で試し、どれも遷移2,000万回までです（`--adaptive-beam` の合計の上限は8,000万回になります）。次の幅に進むのは BeamExhausted のときだけで、遷移・状態・trace の上限や入力の検査で止まったときは、そこで止めてその理由と試した幅をエラーに書きます。解けたときは標準エラーに件数を出し、JSONの `blocked_releases` に離した音（`release_tick` は離した打鍵の時刻）を、`blocked_release_beams` に試した幅を書きます。実際の離鍵は `physical_end_tick` です。JSONのコストは離した音の長さで数え直したもので、減点は含みません。`--hand-candidates` では、最も安い候補で離した音のまま成り立つ候補だけを残します。今まで解けていた入力は、この探索まで進まないので出力が変わりません。MusicXML/MXLの入力と、`--release-on-block` を付けたときには使いません。音の長さを読んだとおりに保ちたいときは `--strict` を付けると、この探索をせずに以前と同じエラーで止まります（MIDIの `--auto-hands` でだけ使えます）。`--strict` は保持音を早く離すオプション（`--release-on-block`、`--release-legato`、`--allow-reattack`）とは併用できません。ブラウザ版のMIDIも、`--strict` なしのCLIと同じようにこの探索をします。離した音は演奏者が実際に離したとは限らないので、`blocked_releases` を確認してください。
- 演奏のMIDIでは前の音を離す前に次の鍵盤を押すことが多く、押さえたままの指をまたぐ運指（親指くぐりなど）が選べなくなります。`--release-legato` を付けると、解いた手で、同じ手の次の打鍵を越えて鳴っている音をその打鍵で離し、もう一度解きます。解き直しで手が変わり、離す音が変わったときは、その手で離し直して解きます。解き直しは2回までで、それでも決まらなければ、離す音を選んだ手に全音を固定してもう1回解きます。終わりがどれかの音の打鍵の時刻と同じ音は、書かれた保持音とみなして離しません。
- `--release-legato` のJSONには、離した音（`legato_releases`、それぞれ同じ手の次の打鍵の時刻 `release_tick`）、解き直した回数（`legato_searches`）、最後に手を固定したか（`legato_hands_pinned`）、解き直しに失敗して離さない結果を出したか（`legato_retry_failed`）を書きます。離した音は、出力の手で同じ手の次の打鍵にあたることを確かめてから出します。実際の離鍵は `physical_end_tick` です。`--release-on-block` がその音をさらに早く離したときは、`physical_end_tick` が `release_tick` より前になり、その離鍵は `early_releases` に載ります。解き直した手で離す音がなくなったときと、解き直しに失敗したときは、最初の探索の結果を出し、`legato_releases` は空です。
- 探索は最大4回（最初と解き直し3回）になり、それぞれが通常の遷移の上限を使います。既定の幅では1回あたり最大4,000万回（押さえを妨げる音を離す探索まで進むと6,000万回）、`--adaptive-beam` では最大8,000万回なので、合計で最大2億4,000万回と3億2,000万回です。`--release-on-block` と併用すると、各回の探索がそれぞれ保持音を離して1度だけ試し直し（1回あたり2,000万回まで）、JSONの `early_releases` は最後の探索のものです。どの回も読み込んだときの音から始めます。
- `--release-legato` は同じ手の中で伸ばす音も離すことがあり、時間もかかるため、既定では使いません。最初の探索は、上の押さえを妨げる音を離す探索で解けた結果でもかまいません。解き直しも、それぞれ読み込んだときの音から同じように探索します。`--hand-candidates` とは併用できません。MIDIの `--auto-hands` でだけ使えます。[評価の記録](evaluation/legato.md)を参照してください。
- MIDIの `--auto-hands` で打鍵が4096を超えるときは、1回の探索には入らないので、曲を4096以下の区間に分けて順に解き、つなげて出力します（#362）。区間はほぼ同じ長さにし、境目は音が何も鳴っていない所（あれば最も長い休み）、なければ鳴っている音が最も少ない所に置きます。境目で鳴り続けている音は境目で離し、JSONの `segment_releases` に書きます（`release_tick` が境目、実際の離鍵は `physical_end_tick`）。区間ごとの探索の記録（`attempted_beams`、`cost` など）は `segments` の各要素（`start_tick`、`end_tick`、`attacks` 付き）に書き、全体の `cost` や `attempted_beams` は書きません。テンポの項目（`divisions`、`default_bpm`、`override_bpm`、`tempo_changes`）は全体にも書きます。区間の境目をまたぐ手の動きの費用は数えません。区間は64まで（262,144打鍵まで）で、超えるとエラーにします。区間は1つずつ順に解き、どの区間も1回の探索と同じ上限（遷移の回数など、上に書いたもの）を使うので、曲全体の上限はその区間の数倍です。メモリは1区間の探索の分と出力だけです。標準エラーに区間の数と離した音の数を出します。`--strict` を付けると区間に分けず、以前と同じエラーで止まります。
- MIDIの `--auto-hands` で、同時に鳴る和音を左右どちらにどう分けても手の届く範囲に収まらないときは（楽譜から作ったMIDIで、アルペジオで弾く和音が同時になっている場合など）、MusicXMLの `arpeggiate` と同じやり方で、その和音を下から順に4分音符の1/24ずつずらして弾き、前の音は次の音の打鍵で離して解き直します（#362）。和音の最も短い音か次の打鍵までに収まらないときは、その間に詰めます。ずらした和音をJSONの `rolled_chords`（元の時刻 `onset_tick`、音高 `pitches`、ずらした時刻 `physical_onset_ticks`、詰めたか `squeezed`）と標準エラーに示します。各音の `onset_tick` はMIDIのままで、ずらした音にだけ実際の打鍵の時刻 `physical_onset_tick` を足します（ほかの音にはこの項目がないので、読むときは `physical_onset_tick` がなければ `onset_tick` を使ってください）。実際の離鍵は `physical_end_tick` です。和音を1つずらすたびに解き直しますが、解けない和音を見つけるのは探索の前の検査なので、探索そのものは1回です。ずらすのは1区間の打鍵の数までです。`--strict` を付けると、ずらさずに以前と同じく止まり、止まった tick と秒をエラーに示します。

- 一部の音だけ手を決めておきたい場合は、その音の `<technical>` に `<other-technical>bcno-apf:hand-pin=left</other-technical>`（右手なら `=right`）を書きます。印のある音はその手に固定し、印のない音は探索が手を選びます。印は楽譜の作者が書くもので、出力に付く `bcno-apf:hand=` とは別です。タイでつながる音は最初の音に書き、タイの続きや休符、キュー音符に書いた印はエラーにします。同じ時刻・同じ鍵の音に左右別々の手を書くとエラーです（`--repair-score` で分散和音をずらす前の、楽譜どおりの時刻で調べます）。指定した手では弾けない打鍵は、事前検査で小節と音名を示して拒否します。`--auto-hands` 以外では、この印はエラーになります。

```xml
<note>
  <pitch><step>C</step><octave>4</octave></pitch>
  <duration>4</duration>
  <notations><technical><other-technical>bcno-apf:hand-pin=left</other-technical></technical></notations>
</note>
```

- JSONで書き出す場合、元の楽譜は変えません。両手を動的に割り当てます。`--two-parts` と併用した場合も同じで、2パート用の読み込みを選ぶだけで手は固定しません。既存の指番号は制約として残りますが、手は固定しません。
- 既定のビーム幅は16（1〜128）です。正規化した打鍵は1回の探索で4096個まで（MIDIの `--auto-hands` では、超えると曲を区間に分けて解きます。下の項目を見てください）、遷移の試行は1回の探索につき2,000万回まで（下の試し直しをすると合計4,000万回まで、MIDIで押さえを妨げる音を離す探索まで進むと6,000万回まで）で、状態数と trace にも上限があります。予算切れは解がないことの証明ではありません。厳密な最適解ではなく、ヒューリスティックです。
- 同時に同じ鍵盤を打つ音は1回の物理的な打鍵として扱います。発音時刻の違う音が同じ鍵盤で重なる場合は拒否します。`--allow-reattack` を付けると、先の音の物理的な押さえを短くすることを明示的に許します。記譜は変えません。タイはつなぎ、JSONの各行はタイの続きではなく打鍵の音を表します。バイトオフセットは復号したUTF-8のMusicXML文字列（MXLでは取り出したルートの楽譜）に対するもので、ZIP内のオフセットではありません。
- JSONには divisions、楽譜のテンポ変更、既定と上書きのBPM、重み、物理的な打鍵数、各行の元の終了tickと物理的な終了tickを含みます。両手の幾何的な衝突は検査せず、人の運指との一致も保証しません。
- MusicXML/MXLでも出力できます。譜表と声部はそのままで、指番号と独自の other-technical マーカー（`bcno-apf:hand=left/right`）を追加します。楽譜ソフトでのマーカーの表示は保証しません。再実行には元の楽譜を使ってください。BCNOの手のマーカーが既にある楽譜は、XML出力では拒否します。
- JSONの診断値 `inverted_key_pairs` は、重なって押さえている音の組のうち、左手の鍵盤が右手の鍵盤より高いものを数えます（半開区間）。解剖学的な衝突の検出ではなく、`cross_weight` が0のときはコストにもなりません。
- JSONの診断値 `finger_overlap_pairs` は、重なって押さえている左右の音の組のうち、鍵の上下は正しいのに、指で見ると手が重なるものを数えます。手をいちばん縮めても（親指から各指まで1半音、Parncutt の実用の最小）、右手の親指が左手の親指より下に来る組で、たとえば隣り合う鍵を左右とも親指以外の指で押さえる組です。半音で見た目安で、探索に使う指の開きの表とは別に、いつもこの値で数えます。解剖学的な衝突の証明ではなく、片手がもう一方の手の上を、鍵盤の奥と手前に分かれて越える弾き方もあります。`finger_overlap_ticks` には、各組の遅いほうの打鍵の時刻を、重複を除いて小さい順に書きます（同じ時刻に始まる組が2つあっても、時刻は1つです）。1組以上あれば `注意:` として件数と小節（MIDIは件数だけ）を表示します。手の形をゆったり見積もった重なりは数えません。仮定しだいで数が大きく変わるためです（#313）。コストには入りません。
- `--cross-weight N`（0〜1000の整数、既定20）でこの組を減点します。JSONのコストは `base_bem_cost + cross_weight * inverted_key_pairs` です。0にすると減点しませんが、曲全体で左右の手が入れ替わることがあります。既定の20は、人の運指つきの1曲、解けた公開楽譜7曲、合成楽譜100曲で確かめた値です（[evaluation/cross_weight.md](evaluation/cross_weight.md)）。書かれた手の交差も減点するので、交差を残したい音には上の `bcno-apf:hand-pin` で手を指定します。
- ビーム探索の失敗は、BeamExhausted（tickと元のMIDI音高）、TransitionLimit、StateLimit、TraceLimit（tick）を区別して報告します。BeamExhausted は大域的に解がないことの証明ではありません。
- 探索の幅いっぱいが、同じ鍵盤を同じ手で押さえる状態の指違いで埋まると、別の手や別の指で押さえる状態が捨てられて BeamExhausted になることがあります。そのときは同じ幅で、もう一度だけ試します。この試し直しでは、手ごとに押さえている鍵盤の組が同じ状態のうち最も安いものを先に1つずつ残し、次に押さえている指まで同じ状態のうち最も安いものを1つずつ、最後に残りを費用の順に残します。これで解けたときは JSON の `diverse_beam` にその幅を書きます。止まった探索にだけ使うので、試し直さずに解ける楽譜の出力は変わりません。試し直しは BeamExhausted のときだけで、遷移や状態の上限で止まったときは試し直しません（`--adaptive-beam` では、資源の上限で止まったときも試し直します。次の項目を見てください）。固定幅では試し直しにも遷移2,000万回を使うので、合計の上限は4,000万回になります。試し直しでは、各段の状態（N個）を費用の順に並べ（最悪で O(N log N)）、押さえている鍵盤と指の組をハッシュ集合で見分ける（期待値で O(N)）ので、その分の計算と O(N) のメモリが加わります。これは上限の保証ではありません。測った299件の実行（公開楽譜と合成楽譜など）では、試し直して解けた18件のピーク RSS は5.3〜12.4MiB、時間は5〜553ミリ秒でした（[evaluation/cross_weight.md](evaluation/cross_weight.md)）。`--release-on-block` を付けたときはこの試し直しをせず、保持音を離してから通常の探索で1度だけ試し直します。
- `--adaptive-beam`（`--auto-hands` が必要で、`--beam` とは併用不可）は、BeamExhausted のとき、または遷移・状態・trace の上限で止まったときに、幅16、32、64、128と順に試し、それでも止まれば上の試し直しを幅16で行います。各試行は遷移500万回（最後の試し直しだけは2,000万回）、合計4,000万回までです。資源の上限で止まった幅も飛ばさずに次の幅へ進み、どれでも止まったときは止まった幅と理由をエラーに書きます（#362）。以前は資源の上限に達したらすぐ止めていたので、今まで解けていた入力の出力は変わりません。MIDIで `--strict` を付けたときは、以前と同じく資源の上限に達したらすぐ止めます。MIDIでは、それでも止まったときに押さえを妨げる音を離す探索（幅16と64、それぞれ2,000万回まで）が加わり、合計8,000万回までになります。JSONには試した幅と成功した幅を記録します。厳密なソルバーではありません。
- `--adaptive-refine`（試験的な機能で、`--adaptive-beam` と一緒に使います）は、通常の探索で最初に解けたあと、幅128でもう一度探し、総コストがはっきり安いときだけそちらを使います。JSON には、比べた幅を `compared_beam` に、結果を `compared_beam_result`（`cheaper`、`not_cheaper`、`stopped`）に書きます。資源の上限で止まったあとに広い幅を飛ばすのは経験則で、広い幅ほど解けにくいと保証するものではありません。`--adaptive-refine` を付けないときの `--adaptive-beam` の動作は変わりません。#349 で測ったスカルラッティのソナタ65曲では、解けた曲が44曲から46曲に増え、両方で解けた曲の総コストが7.88%下がり、時間は7.9秒から34.1秒になりました。人の運指との一致は Petzold のメヌエットの楽譜で133から131、MIDI で121から123、指で見た手の重なり（`finger_overlap_pairs`）は0組から10組でした。これはこの試験的な機能での結果で、既定の動作のものではありません。総コストが下がっても、よい運指になるとは限りません（#313）。
- 探索の前に、同時打鍵だけで解けないものを見つけて拒否します。MusicXML/MXLでは小節と音名、詳細にtickとMIDI音高を示します（[解けないときと注意の表示](#解けないときと注意の表示)）。この事前検査を通ることは必要条件にすぎず、保持音や遷移は見ていません。適応的な試行は固定幅より試行ごとの上限が小さく、幅を広げても成功や品質が単調に良くなるとは限りません。遷移の上限はCPU時間やRSSの上限ではありません。

#### 候補の比較と診断（実験的）

```sh
bcno-apf input.mid result.json --auto-hands --beam 64 --cross-weight 20 --repair-midi --release-on-block --history-model model.recurrent --hand-candidates 8 --repeat-hand-weight 250 --candidate-details
bcno-apf midi-timeline input.mid timeline.json --repair-midi
python evaluation/candidate_diagnostics.py result.json timeline.json fingering_events.csv
```

- `--repeat-hand-weight N`（0〜1000、既定0、`--hand-candidates` が必要）は同じ鍵の離鍵から次の打鍵までが四分音符4個分以内で手が替わるたび、候補の評価値に N を加えます。手の交替が望ましい曲では不利です。`repeat_hand_switches` に各候補の件数を記録します。最初の探索と従来の `cost` は変わりません。
- `--finger-bem-scale N`（0〜10、既定10）は各手の運指を解き直すときのBEMの倍率です。0でも保持や開きの制約は有効です。交差の減点と持ち替えの減点の倍率は変わりません。
- `--candidate-details` は `--hand-candidates` とJSON出力で使えます。各音の `candidate_fingers` は候補順の指番号で、右手が正、左手が負です。BiLSTMでは同じ手と固定指を保ち、元の指を使うたびに250を加算して解き直した `alternative_fingers` も出力します。代案は元の候補と一致する場合もあります。診断専用で採用順位には影響しません。
- 比較用CSVの列は `onset`（秒）、`pitch`（MIDI）、`hand`（R/L）、`finger`（1〜5）です。CSV順に同じ音高で未使用の最も近い発音（既定10 ms以内、同距離はMIDIの先の行）を対応付けます。ラベルのない行も照合し、集計には対応付いたラベルだけを使います。予測と同じMIDI、同じ修復設定のタイムラインを使ってください。
- `selected` は採用した候補の手と指が一致した音数、`best_path` は正解を見て曲全体で1候補だけ選んだ場合の最大数、`any_path` は音ごとに少なくとも1候補が一致した数です。後二者は診断用です。音単位の組み合わせが演奏可能とは限りません。`missing_hand` と `missing_finger` はそれぞれ正しい手がない音数、手はあるが正しい指がない音数です。`extra_covered` は代案で初めて一致した音数です。

#### 楽譜の補正

```sh
bcno-apf input.mxl output.mxl --auto-hands --repair-score --allow-reattack --beam 64 --cross-weight 20 --history-model model.recurrent --hand-candidates 8 --repeat-hand-weight 250
```

`--repair-score` は1パートのMusicXML/MXLでだけ使えます。開始音の終了より後にタイの終了音が始まる場合は別の打鍵として扱い、出力譜では該当するタイの両端を取り除きます。アルペジオ記号のある和音は、四分音符の1/24を切り捨てた間隔（最低1 tick）で順に打鍵し、最後の音以外は次の打鍵までに離すと仮定します。既定は上行、下行指定にも従います。その間隔でずらすと和音の一番短い音の終わりを越える場合は、和音からその終わりまでの tick に音を順に割り振り、同じ tick になった隣り合う音は一緒に打鍵したとみなします（たとえば4 tick の8分音符の7音は、2, 2, 2, 1音ずつ）。この縮めた和音の数は `score_repairs` の `squeezed_rolls` に書き、縮めた和音がないときは `squeezed_rolls` を書きません。記譜上の音価は変えません。修正件数は標準エラーと出力譜のコメント、JSONでは `score_repairs` に記録します。JSONの `physical_onset_tick` と `physical_end_tick` が探索に用いた時刻です。

### 譜表の重なりの修復

`--repair-staff-overlaps` の制限です。

- 指定した場合だけ動作します。固定手の学習とソルバー単体のベンチマークは、修復前の固定手の割り当てを使います。
- 数字の声部ラベルだけを対象にし、どちらかの手に音がない場合は動作しません。固定した指番号のある音、タイの音、譜表番号のない音は移しません。
- MIDI入力、`--auto-hands` とは併用できません。
- 競合関係の構築は1回あたり最悪でO(n²)で、音を1つ移すたびに作り直します。
- ヒューリスティックであり、解けることは保証しません。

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
- 手の制約を満たす運指が一つもない手だけ、制約を大きな減点に変えて解き直します。これが既定の方針です（#25・#33 で決定）。弾けない箇所でも結果を出し、どこを緩めたかを必ず示します。緩めた結果は、その箇所が実際に弾けることを示すものではありません。先に押さえた音を早めに離すこと、同時打鍵の開きが実用範囲を超えることを許し、件数と小節番号を標準エラーに表示します。緩めた箇所は、出力ファイル自体にも必ず記録します（MusicXMLは先頭のコメント `bcno-apf-relaxation-v1`、MIDIのJSONは `relaxation`）。楽譜に書かれた音の長さは変わりません。`--relaxation-report FILE.json` を付けると、早く離す音とその時刻、開きの超過を1件ずつJSONで書き出します。制約内で解ける手の結果は変わりません。`--beam` の探索が途中で行き詰まっただけの場合は、解がないとは言えないため、緩和せずエラーにします。`--strict` を付けると緩めずにエラーにし、止まった小節番号と音名を表示します。片手に6音以上の同時打鍵は、引き続きエラーです。
- 指ペア10組ごとに自然・快適・実用範囲を定め、自然範囲と快適範囲からの距離の二乗をそれぞれ1倍、3倍して加算します。実用範囲外は禁止します。離鍵済みの音からの跳躍にはこの禁止を適用しません。距離の単位は半音です。Parncutt（1997）の表の値を正の距離に限定し、負の最小値は1にしています（[指の開きの単位](#指の開きの単位と同じ鍵盤の同時打鍵)を参照）。
- 鍵盤位置から指の基準位置を引いた値の平均を手の位置とみなし、各指のずれとイベント間の移動を評価します。移動1単位あたり20 msを下回る場合と150 ms未満の同指連打には追加コストがあります。連続する単音では直前2音を記憶し、上行・下行中の親指への連続した戻りや3–5–4、4–5–3を評価します。和音で単音履歴をリセットします。
- 身体寸法、速度閾値、重みは人体計測や演奏者評価で校正していません。鍵盤の奥行きや手の個人差は未対応です。旧モデルで解けた広い和音が新しい制約で解けない場合は `--classic` で比較できます。

### 指の開きの単位と同じ鍵盤の同時打鍵

- BEM-1 は同時打鍵と保持音の指の開きを、Parncutt の実用範囲と**半音**（MIDI音高の差）で比べます。手首の位置と移動のコストに使う鍵盤の座標 x(p) は1オクターブ14位置の別の尺度で、半音のしきい値と比べてはいけません。表の値は Parncutt（1997）の表1の正の距離で、2–5 の行は公表値 2/2/5/6/8/10 に従います。これらはモデルの仮定で、個人の手の大きさで確かめた上限ではありません。
- `--span-model balliauw-large`（`-medium`、`-small`）を付けると、指の開きを Balliauw ほか（2017）の表1（大きい右手）、表10（中くらい）、表9（小さい手）と、鍵盤の座標 x(p) の差（**14鍵単位**、E–F と B–C のあいだに使わない鍵を1つずつ数える）で比べます。表の値はそのまま使い、半音の表と同じく、親指を含む組の負の最小値は1にしています。たとえば C4 と D#5 の同時打鍵（15半音、17鍵）は、既定の `parncutt` と `balliauw-large`（1–5 は18鍵まで）では緩めずに弾けますが、`balliauw-medium`（16鍵）と `balliauw-small`（14鍵）では開きの超過になります。左手は右手の表を鏡に映して使います。超過は「N鍵（14鍵単位）」と表示し、JSON と出力譜の記録では `excess_semitones` の代わりに `excess_keys` に書きます。既定以外の表を使ったときは、`--relaxation-report`、出力譜の記録、MIDI入力のJSON、`--auto-hands` のJSONに `"span_model":"balliauw-small"` のように表の名前を書きます。表は1回の実行で1つだけです（解き始めてから別の表には変えられません）。手首の位置と移動のコストは変わりません。BEM-1 の解き方（固定手、`--hand-model`、`--history-model`、`--auto-hands`、MIDI入力）で使えます。半音の表を前提にした `--classic`、`--context-model`、`--weights`、`--repair-learned-hands` とは併用できません。`--hand-model` で決めた手の和音の分け直しと `--repair-staff-overlaps` の判定は、これまでどおり15半音を目安にします。既定は `parncutt` で、付けないときの出力は変わりません。どの表が実際の手に合うかは確かめていません。
- MusicXML/MXLの処理では、同じ手に割り当てた同じ音高の同時の音を1回の物理的な打鍵として扱い、最も遅い離鍵まで押さえます。選んだ指は元の各音に書き込み、既存の指番号が食い違う場合は拒否します。発音時刻の違う重なり、両手にまたがる重複、学習とMIDIでの正規化はこの規則の対象外です。

### 指の回復時間（試験的）

- `--recovery-weight W`（0〜1000）を付けると、同じ指を前の打鍵から δ ms で使い直すたびに `floor(W × (T − δ)² / δ²)` を足します（δ < T のときだけ。その指の最初の打鍵は0）。同じ鍵の連打だけでなく、2–3–2 のような離れた使い直しや和音の各指にもかかります。和音は同じ時刻の指をまとめて数えます。手ごとに別々に数えます。交互に指を変える規則は入れず、ほかのコストとの比べ合いで決まります（#224、#417）。
- T は `--recovery-ms`（1〜2000、既定200）で、1つか、親指から順にコンマで5つ指定します。時間は打鍵から打鍵までで、テンポの変化を含めて求めた2つの打鍵の絶対時刻（マイクロ秒に丸める）の差です。ほかの時間の特徴のように打鍵ごとの ms を足し合わせないので、短い間隔が続いてもずれません。1 ms 未満の差は 1 ms とみなします。音を離してから次に打つまでの回復は見ていません。T と W は調整のための仮説の値で、生理学の定数でも、実データで確かめた値でもありません。
- 既定は0で、付けないときと `--recovery-weight 0` の出力は今と同じです。0より大きいときは単音の曲でも一般の探索を使い、各指の経過時間を状態に持ちます（T 以上たった指は1つの状態にまとめます）。`--beam` なしでは厳密、付けると近似です。150 ms 未満の同指連打のコスト（既存）とは重なるので、比べるときは `--weights` でそちらを0にしてください。
- 固定手の BEM-1（MusicXML/MXL の譜表、`--left`、`--split-midi`、`--hand-model`）だけで使えます。`--auto-hands`、`--classic`、`--context-model`、`--history-model`、`--repair-learned-hands` とは併用できません。

### 解けないときと注意の表示

MusicXML/MXLの入力では、止まった位置や緩めた位置を、楽譜に書かれた小節番号と音名で標準エラーに表示します。音名は同時に打つ音を低い順に、楽譜の綴りのまま（C#1、Eb5 など）並べます。同じ番号の小節が複数ある場合は、`3（4番目の小節）` のようにパートの先頭から数えた位置を添えます。次は、右手で G4 と E6 を同時に打つ小節2を含むサンプル `examples/wide.musicxml` での表示です。既存の出力ファイルは上書きしないので、コマンドごとに別の出力名にしています。これらの表示は `tests/readme_diagnostics.rs` で確かめています。

```text
$ bcno-apf examples/wide.musicxml wide-relaxed.musicxml
注意: 右手は手の制約を満たす運指がないため、制約を緩めました（早めに離す音 0、開きの超過 6半音：小節 2）

$ bcno-apf examples/wide.musicxml wide-strict.musicxml --strict
エラー: 右手: 小節 2 の G4, E6 で止まりました。詳細: hand=right: tick=8, model pitches=[67, 88], ...

$ bcno-apf examples/wide.musicxml wide-classic.musicxml --classic --beam 2
エラー: 右手の運指が見つかりません（探索幅 2 では 小節 2 の G4, E6 で解けなくなります。幅を広げるか外すと解ける場合があります）。音の重なり、指番号、探索幅を確認してください

$ bcno-apf examples/wide.musicxml wide-hands.json --auto-hands
エラー: 両手: 小節 2 の C3, G4, E6 で止まりました。左右どちらにどう分けても、この打鍵は手の制約を満たせません。詳細: joint preflight: IntrinsicAttack { tick: 8, pitches: [48, 67, 88] }
```

- 緩めた位置は、早めに離す音と開きの超過のそれぞれ10か所までで、残りは「ほか N 箇所」と数だけ示します。早めに離す音は、その音の始まりの小節と、同じ指で次に打つ小節が違う場合に `小節 1→2` のように示します。
- 「詳細:」より後は探索の内部の情報で、`tick` は divisions 単位の時刻、`model pitches` はMIDI音高です（左手は `124 - 音高` で反転した値）。
- `--classic` では、探索が失敗したあとに楽譜の前から何音までなら解けるかを調べて位置を探します。調べる量には上限があり、超えると `小節 3〜5 のどこか` のように範囲で示します。探索幅を付けた場合の位置は、その幅で止まった位置で、楽譜が弾けないことの証明ではありません。
- 装飾音を含む楽譜では、`注意: 装飾音1個には指番号を付けていません（小節 2）` のように数と小節（最初の8小節まで）を示します。装飾音に新しく指番号は付けず、書かれている指番号はそのまま残します。
- MIDI入力には小節がないため、位置は詳細の `tick`（MIDIの時間単位）とMIDI音高で示します（例: `エラー: MIDI hand 0: no fingering (or beam exhausted): tick=0, model pitches=[67, 88], ...`）。緩めた場合の注意にも小節は付きません。

## BEM-2 文脈依存モデル（実験的）

既定は BEM-1 のままです。`--context-model FILE` でオプトインします。

```powershell
cargo run --release -- input.musicxml output.musicxml --context-model model.bem2
cargo run --release -- input.mid output.json --split-midi 60 --context-model model.bem2 --strict
```

- MusicXML/MXLの固定手推論では既定の譜表割り当て、`--left`、`--split-midi N`、`--two-parts` を使えます。MIDIも固定手推論に対応し、両形式で `--beam N` と `--bpm N` を使えます。
- 未対応の組み合わせはエラーになります。`--classic`、`--weights`、`--auto-hands`、`--allow-reattack`、`--cross-weight`、`--adaptive-beam`、`--repair-midi` は `--context-model` と併用できません。
- MIDI は固定手（`--left` または `--split-midi N`）のみで、SMFの元のtick・PPQN・テンポ（`--bpm` による上書き可）を使い、JSONに元のtrack/channel/velocityを保持します。1〜1000 BPMの範囲外のテンポ（`--bpm` 指定時も）や、異なるtrack/channelにある同じ鍵の重なり・同時打鍵は拒否します。`--strict` では身体制約が解けないと失敗します。可変BEM-2のMIDIとMusicXMLの実曲精度・速度の比較は未検証です。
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
- 学習の遷移上限は既定で 20,000,000 回です。初期目的関数と候補・更新の評価で共有し、1回の分配計算ごとの局所上限は 1,000,000 回、層あたり状態数上限は 10,000 です。`resources` は学習予算で試行した遷移数、生成した一意状態の総数、層あたり最大状態数を表します。量子化後目的関数は新しい 20,000,000 回の予算で評価し、その消費量を `quantized_resources` に別記します。入力検証、テンポ解析、割り当ては資源数に含みません。停止理由 `stop` は `iteration_limit`、`no_improving_step`、`budget` のいずれかです。`--budget N` で学習の遷移上限を、`--iterations N` で外側反復の上限を変えられます。
- 学習結果は標準エラーへ `CONTEXT {JSON}` の1行で出力します。`initial_objective`（初期）、`final_objective`（最終）、`quantized_objective`（量子化後）、`updates`（更新回数）、`stop`（停止理由）、`projected_residual`（射影残差）、`resources`（学習消費資源）、`quantized_resources`（量子化後評価の消費資源）、`data_id`（学習データ識別子）、`model_version`（`BEM-2-context-v1`）、`binary_version` と `binary_commit`（バイナリのパッケージ版とビルド時の Git コミット）、`weights` を含みます。`data_id` は検証・重複除去・整列後のデータ（音符、テンポ、参照）の FNV-1a 64 ビット値です。コミットはビルド時に取得し、追跡ファイルに未コミットの変更があれば `-dirty` を付けます。Git の状態確認に失敗した場合は clean とみなさず `-dirty-unknown` を付けます。`BCNO_GIT_COMMIT` 環境変数で上書きでき、Git 情報を取得できない場合は `unknown` です。インクリメンタルビルドでも worktree を含む Git の HEAD・ブランチ参照・reflog・追跡ファイル変更を追跡して再埋め込みします。
- 学習入力は最大4096音/手で、文脈依存の入力検証と同じ制約で検証します。この学習CLIは PIG などの外部データを自動取得せず、実曲での精度改善は未検証です。

## 学習したモデルをBEM-1に加える（実験的）

    bcno-apf train-history model.history annotated1.musicxml annotated2.musicxml
    bcno-apf train-history model.history --score-list scores.txt
    bcno-apf input.musicxml output.musicxml --history-model model.history

指番号付き楽譜から「直前の2音でどの指を使ったか」と音程、白鍵・黒鍵の統計を学び、BEM-1のコストに加えます。指番号のない音があっても学習できます。`--classic`、`--context-model` とは併用できません。学習済みモデルは同梱していません。

`--history-model` には、前後4音ずつを見る小さなニューラルネットも渡せます。学習はPythonで行います（numpyとtorchが必要）。

    python evaluation/window_model.py PIANOVAM_ROOT split-audit.json model.window

曲全体を読む再帰型ニューラルネットも使えます。学習データの準備を含む手順は[評価記録](evaluation/history.md)にあります。

    python evaluation/recurrent_model.py PIANOVAM FOR_ELISE works.json model.recurrent
    bcno-apf input.musicxml output.musicxml --history-model model.recurrent

再帰型ネットと、Transformerに畳み込みを加えたネットを平均すると、交差検証での一致率がさらに少し上がります。後者は反対の手の音も見ます。差は小さく、本体の出力で77.5%から77.7%です（95%区間 +0.1〜+0.3ポイント）。1,000音の処理には、4コアで約0.06秒、1コアで約0.11秒かかります（モデルの読み込みを含む。[計測の条件](evaluation/history.md#vector-instructions-and-threads)）。

    python evaluation/encoder_study.py fit PIANOVAM LABELS works.json lstm.network --encoder lstm
    python evaluation/encoder_study.py fit PIANOVAM LABELS works.json mixed.network --encoder mixed --across --width 128 --epochs 10 --rate 1e-3 --warm 200
    python evaluation/encoder_study.py join model.networks lstm.network mixed.network
    bcno-apf input.musicxml output.musicxml --history-model model.networks

ニューラルネットのモデルは、読み込みの速いバイナリ形式に変換できます。運指は変わりません。テキスト形式もそのまま使えます。`--hand-model` のモデルも変換できます。

    bcno-apf pack-model model.networks model.packed
    bcno-apf input.musicxml output.musicxml --history-model model.packed

公開楽譜（PDMX）に人が書き込んだ指番号との一致率を、曲、手順、モデルを先に固定して1回だけ調べた結果は次のとおりです（123曲、13,754個）。

| 方式 | 一致率 | 曲集を等しく重み付け |
|---|---:|---:|
| BEM-1＋再帰型とTransformerの平均 | 68.3% | 67.3% |
| BEM-1＋再帰型 | 67.4% | 66.1% |
| BEM-1＋小さなネット（前後4音） | 66.2% | 67.6% |
| ArGNN（公開版） | 63.2% | 61.4% |
| ArLSTM（公開版） | 63.0% | 61.9% |
| BEM-1 | 62.1% | 63.4% |
| Parncuttの規則 | 62.0% | 60.8% |
| HMM（2次） | 58.1% | 58.1% |

平均モデルは、先に決めた比較相手の7方式（BEM-1、HMM、Parncuttの規則、公開版と再学習版のArGNNとArLSTM）すべてに対して、差の95%区間が0を上回りました。自作の他のネットはこの比較相手に含みません。曲集を等しく重み付けすると自作の小さなネットのほうがわずかに高く、差は確かめられないので、全10方式の中で最高とは言えません。短くやさしい曲が多く、楽譜にない指でも正しい場合があります。PIGでの結果ではありません。詳細は[印刷された指番号でのテストの記録](evaluation/third_test.md)を参照してください。

同じ10方式を、別の研究室で収録された演奏（SKY-Pianoの7曲・15演奏、自動ラベル8,006個）でも1回だけ調べました。平均モデルは78.9%、BEM-1は73.1%、HMM（2次）と公開版ArLSTMは73.2%でした。再帰型だけのモデルも78.9%（正解の差は2音）で、差は確認できませんでした。両手の割り当ては与えてあり、指だけの評価です。曲が少ないため、勝敗は判定していません。バッハの前奏曲では、平均モデルはBEM-1やHMMを下回りました。詳細は[SKY-Pianoでの確認の記録](evaluation/fourth_test.md)を参照してください。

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
- `--notes-json FILE` を付けると、モーションに使った音符を新しい JSON ファイルに書きます。各音符は `start`・`end`（秒、CSV の `time_s` と同じ時計）、`pitch`、`vel`、`hand`（`L`/`R`）、`finger`（1〜5）です。
- `tools/motion_app.py` は `tools/motion-ui` の画面を `127.0.0.1:8765` で配信し、送られた MIDI・楽譜に `motion --body --notes-json` を実行します。楽譜の音は `--notes-json` の音符を返すので、再生とモーションは同じ読み取りと時計を使います。配信は `tools/motion-ui/dist` の中のファイルと、生成した `output_<UUID>.csv` だけです。送れるファイルは 64 MiB まで、同時に動かす変換は2つまでです。送信が30秒止まった接続は 408 で切り、枠を空けます。入力と途中のファイルは変換のたびに消し、出力 CSV は起動ごとに作るこのプロセス専用の一時フォルダー（終了時に削除）に新しい8つ（1時間以内）だけを残します。シンボリックリンクは返しません。バイナリは `target/release/bcno-apf(.exe)`、または環境変数 `BCNO_BIN` で指定します。
- `tools/motion_view.html` は手と上半身の動き CSV の簡易ビューアです。ブラウザで開き、予測 CSV と SKY-Piano の `hand_imputed.csv.gz` を選ぶと、鍵盤の上の手を上面と側面で重ねて再生できます。`--body` の予測 CSV では上半身の18マーカーも描きます。MOSA の `*_motion.csv` を選ぶと、上半身の正解を keyboard frame に直して重ねます。GT の `.gz` はブラウザ内で展開します。フレーム番号で対応付け、手と上半身の平均位置誤差（mm）を表示します。データは外部に送りません。

### 出力形式の変換（BVH / MIDI / FBX）

`tools/motion_to_bvh.py` は motion CSV を BVH に変換します。`tools/bvh_to_fbx.py` はその BVH を FBX (ASCII) に直接変換します（Blender 不要）。`tools/fingering_to_midi.py` は fingering CSV を MIDI に変換します。

```powershell
python tools\motion_to_bvh.py motion.csv motion.bvh
python tools\bvh_to_fbx.py motion.bvh motion.fbx
python tools\fingering_to_midi.py fingering.csv output.mid --bpm 120
```

- BVH の各関節は position チャンネル（X/Y/Z position）を使います。
- MIDI は onset/offset と pitch/velocity から SMF type 0 を生成します。

### MIDI から運指 CSV を作る（学習済みモデル）

`tools/midi_fingering.py` は MIDI から SKY-Piano 形式の fingering CSV を作り、そのまま `bcno-apf motion --fingering` を呼べます。Rust バイナリは変更しません。モデルは `tools/midi_fingering_model.pkl` に同梱しています（scikit-learn の RandomForest、約 6.4 MB）。

```powershell
python tools\midi_fingering.py input.mid fingering.csv --binary .\target\release\bcno-apf.exe
python tools\midi_fingering.py input.mid fingering.csv --binary .\target\release\bcno-apf.exe --run-motion --motion-output motion.csv
python tools\midi_fingering.py input.mid fingering.csv --binary .\target\release\bcno-apf.exe --run-motion --motion-output motion.csv --body
```

- 第1引数は入力 MIDI、第2引数は出力 fingering CSV です。`--binary` で bcno-apf の実行ファイルを指定します（既定は PATH 上の `bcno-apf`）。
- `--run-motion` を付けると、生成した fingering CSV を使って `bcno-apf motion FINGERING.csv OUTPUT.csv --fingering` を実行します。`--motion-output` で出力先を指定します。`--body` を付けると上半身も計算します。
- `--model FILE` で別の学習済みモデルを指定できます。
- fingering CSV の列は `onset,offset,pitch,hand,finger,velocity` です。手は L/R、指は 1-5 です。

### モデルの学習と評価

学習と評価のスクリプトは Python 3（numpy、pandas、torch）で動きます。

```powershell
python tools\motion_train.py --data O:\SKY-Piano --out models\sky-motion.model --stride 2
python tools\motion_eval.py --data O:\SKY-Piano --model models\sky-motion.model --binary target\release\bcno-apf.exe --participants 7
python tools\motion_eval.py --data O:\SKY-Piano --model models\sky-motion.model --binary target\release\bcno-apf.exe --participants 7 --from-midi --max-per-participant 4
```

- `motion_train.py` は metadata/performances.csv から hand_imputed・fingering・midi がある演奏を選び、鍵盤位置 x(pitch)、指の骨長、休み姿勢、打鍵点オフセットを集計し、手ごとに MLP を学習します。`--participants`、`--exclude`、`--max-per-participant`、`--epochs`、`--hidden` を指定できます。同梱モデルは17人・1111演奏を学習しました（ストライド2、10エポック、約3分）。
- `motion_eval.py` は各演奏でツールを実行し、hand_imputed.csv.gz と比較します。指標は21マーカーの位置誤差（MPJPE、mm）、手首と指先の誤差、音符区間内のフレームで指定指の指先が鍵盤接触面（白鍵23.58 mm等間隔、黒鍵別幅、沈下8-12 mm、y -80..20 mm）にある割合です。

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
旧版のBEM-1の重みファイルとは互換性がありません。`train` か `train-crf` で学習し直してください。ヘッダーだけを書き換えて使わないでください。過去の結果を再現するには、当時のコミットと重みを使ってください。

## 補助のコマンド

    bcno-apf check-context REF.xml
    bcno-apf release-context REF.xml
    bcno-apf export-partial-context REF.xml OUTPUT.xml
    bcno-apf midi-timeline INPUT.mid OUTPUT.json [--repair-midi]

- `check-context` は、参照譜が BEM-2 の制約の中で解けるかを、まず指番号を外した状態で、次に指番号を付けた状態で確かめ、最初の失敗だけを報告します。
- `release-context` は、参照譜を制約の中で実現するために外す必要のある指番号の最小数と位置を、手ごとにJSONで出力します。入力は変えません。
- `export-partial-context` は、その指番号だけを除いた新しい非圧縮XMLを書き出します。既存ファイルは上書きしません。
- `midi-timeline` は、MIDIの各音の tick と秒の発音区間、トラック、チャンネル、ベロシティをJSONで書き出します。指番号は付けません。

詳細は[評価の手順](evaluation/README.md)を参照してください。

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
| BCNO-APF | Rust・BEM-1イベントDP / Beam、classic、実験的BEM-2文脈依存 | MusicXML/MXL、実験的なMIDI入力（JSON出力）と両手の同時割り当て、固定指、保持音、テンポ、重み学習、BEM-2モデル読み込み・学習 | リポジトリのライセンスを参照 |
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

## Research reports

- [Event-aware multiscale encoder development study](research/event_encoder/README.md) (development-only; not an independent test).
