# 変更履歴

利用者から見える変更を日付ごとに書きます。日付は日本時間で、括弧の中の番号は main にマージされた PR と、関係する Issue です。`Cargo.toml` の版番号（0.2.0）はまだ上げていません。

## 2026-12-28

### 追加

- `motion` に `--notes-json FILE` を加えました。モーションに使った音符（秒の開始・終了、音高、強さ、手、指）を JSON に書きます。付けないときの出力は変わりません（#373）。
- `tools/motion_app.py` を直しました。配信するファイルを `tools/motion-ui/dist` の中と生成した出力 CSV に限り、`../` で外のファイルを読めないようにしました。楽譜の音は Python で読み直さず `--notes-json` の音符を返すので、和音・backup・テンポ変更・MXL の container.xml の扱いがモーションと同じになります。送れる大きさ（64 MiB）と同時に動かす変換の数（2）の上限、一時ファイルの片づけ、送信が30秒止まった接続を 408 で切る期限、起動ごとのプロセス専用の出力フォルダーを加え、`I:/temp` を読むデバッグ用の `/testmxl`・`/testmidi` を消しました（#373）。

## 2026-12-27

### 使い方が変わったもの

- MIDI の `--auto-hands` で、打鍵が4096を超える曲を区間に分けて解くようにしました。今までは `joint preflight: Budget` で止まっていました。区間の記録は JSON の `segments` に、境目で離した音は `segment_releases` に書きます。区間に分けるのは打鍵が4096を超える曲だけです（64区間まで）（#362）。
- MIDI の `--auto-hands` で、左右どちらにどう分けても同時には弾けない和音を、下から順にずらして（アルペジオとして）解くようにしました。今までは `joint preflight: IntrinsicAttack` で止まっていました。ずらした和音は JSON の `rolled_chords` に、ずらした音の実際の打鍵の時刻は各音の `physical_onset_tick` に書きます。IVORY の再生もこの時刻を使います（#362）。
- `--adaptive-beam` で、ある幅の探索が遷移・状態・trace の上限で止まっても、次の幅と最後の試し直しに進むようにしました。今までは `joint search: TransitionLimit` などで止まっていました（#362）。
- 上の3つはどれも、今まで止まっていた入力だけが結果を出すようになる変更です。区間に分けるのは打鍵が4096を超えて止まっていた曲、和音をずらすのは同時に弾けない和音で止まっていた曲、次の幅に進むのは資源の上限で止まっていた探索だけなので、今まで解けていた入力の出力は変わりません。MIDI で `--strict` を付けると、以前と同じエラーで止まります。MIDI のこの種のエラーには、止まった tick と秒を付けて日本語で示すようにしました。
- ブラウザ版の MIDI も同じように解き、変換できる打鍵の上限を4096から65,536に広げました（16区間まで。ページの120秒の制限も残ります）。ASAP データセットの470ファイル（人の演奏235、楽譜から作ったもの235）で、止まっていた144ファイルがすべて変換でき、変換できていた326ファイルの出力は同じでした（#362）。
- ブラウザ版のトップページを作り直しました。楽譜をドロップでき、手の分け方を説明付きで選べます。結果は左右の手と指ごとの数、運指の見取り図、日本語の注意で示し、「3Dで演奏を見る」で同じ楽譜を IVORY で開けます。保存するファイルの中身は変わりません（#364）。
- IVORY の操作部を日本語にそろえ、最初の案内、読み込みに失敗したときの理由、ドラッグ＆ドロップ、キー操作（Space、Home、←→、F）を加えました（#364）。
- IVORY の手の見た目を変えました。指先と関節の赤み、指の間の陰り、光の回り込みによる赤み、爪の色分け、布の袖が付きます。手の動きは変わりません（#364）。

## 2026-12-26

### 使い方が変わったもの

- MIDI の `--auto-hands` で、どの幅の探索も BeamExhausted で止まったとき、押さえたままの音が次の打鍵を妨げる所でその音を離して解くようにしました。今まではエラーで止まっていた入力が結果を出し、離した音を JSON の `blocked_releases` と標準エラーに示します。今まで解けていた入力の出力は変わりません。MusicXML/MXL と `--release-on-block` を付けたときは今までどおりです。MIDI の `--auto-hands` で `--strict` を付けると、この探索をせずに以前と同じエラーで止まります（`--release-on-block`、`--release-legato`、`--allow-reattack` とは併用できません）。ブラウザ版の MIDI も同じように解きます。評価の記録は [evaluation/legato.md](evaluation/legato.md) にあります（#333）。
- `--adaptive-refine` (experimental; requires `--adaptive-beam`) compares the first ordinary solution with width 128 and adopts the latter only if strictly cheaper. JSON reports `compared_beam` and `compared_beam_result` (`cheaper`, `not_cheaper`, `stopped`). Skipping wider widths after a resource stop is a heuristic, not a monotonicity guarantee. Legacy adaptive behavior is unchanged. The original PR #349 measurements (65 Scarlatti scores) reported 44 to 46 successes, 7.88% lower cost on common successes, 7.9 to 34.1 seconds, Petzold score matches 133 to 131 and MIDI matches 121 to 123, and finger overlap pairs 0 to 10. These results concern the experimental mode, not the default; lower cost does not guarantee better fingering (#313).

### 追加

- `--auto-hands` の JSON に、鍵の上下は正しいが指で見ると左右の手が重なる組の数 `finger_overlap_pairs` と、その時刻 `finger_overlap_ticks` を加えました。1組以上あれば件数と小節を `注意:` として表示します。診断だけで、運指の結果は変わりません（#313）。

## 2026-12-25

### 使い方が変わったもの

- `--auto-hands` の `--cross-weight` の既定値を0から20にしました。左右の手が曲全体で入れ替わる失敗が減ります。`--cross-weight 0` を指定すると交差の減点は以前と同じになります（同じ日のほかの変更の影響はそのまま受けます）。既定値を確かめた記録は [evaluation/cross_weight.md](evaluation/cross_weight.md) にあります（#296、#299）。
- 装飾音（`<grace/>` のある音）を、時間を持たない音として飛ばして読むようにしました。装飾音に新しく指番号は付けず、書かれている指番号はそのまま残します。飛ばした数と小節を `注意:` として表示し、`--auto-hands` の JSON には装飾音が1個以上あるときだけ `grace_notes_skipped` を書きます。装飾音とタイでつながる本音符や、装飾音に書いた手の指定はエラーになります（#300）。
- 手の制約を満たす運指がない手は、既定で制約を緩めて出力を続け、緩めた箇所を必ず示す、という方針を README に正式に書きました。動作は変わっていません。止めたい場合は `--strict` を使います（#289）。

### 追加

- `--auto-hands` で、音ごとに手を指定できるようにしました。`<technical>` に `<other-technical>bcno-apf:hand-pin=left</other-technical>`（右手は `=right`）を書きます（#292）。
- `--auto-hands` の探索が BeamExhausted で止まったとき、同じ幅で一度だけ、押さえ方ごとに少なくとも1つの状態を残す探索で試し直すようにしました。解けた場合は JSON に `diverse_beam` を書きます。固定幅（`--beam` か既定の幅）では、この試し直しにも遷移2,000万回を使うので合計の上限は4,000万回です。`--adaptive-beam` では幅16、32、64、128で試したあとに、この試し直しを幅16で行います。`--release-on-block` を付けたときは、この試し直しをしません。試し直さずに解ける楽譜の出力は変わりません（#303）。
- 解けないときと制約を緩めたときに、MusicXML/MXL では小節番号と音名で位置を示すようにしました。固定手（`--strict`、`--classic` を含む）と `--auto-hands` の両方が対象です。表示の例は README の「解けないときと注意の表示」にあります（#268、#272、#283、#284、#285、#287）。
- `--history-model` で、打鍵のまとまりを見るニューラルネット（EventV1）を読めるようにしました。単独でも、ほかのネットとの平均でも使え、`pack-model` でバイナリ形式にもできます。学習済みの重みは公開していません。研究の記録は [research/event_encoder/README.md](research/event_encoder/README.md) にあります（#259、#261、#301）。

### 修正

- 非圧縮の MusicXML 入力を64 MiBまでに制限しました（MXL の中の楽譜と同じ上限です）（#252）。
- `--relaxation-report` で入力ファイルの識別値を計算するとき、ファイル全体をメモリに読み込まないようにしました。値は変わりません（#255）。
- `--repair-midi` で同じ鍵の打鍵と離鍵を対応づける処理を、結果を変えずに速くしました（#264）。

### 開発と CI

- `cargo fmt` で書式をそろえ、clippy の警告を0件にしました。Rust の CI に `cargo fmt --check` を加えたので、ほかのブランチでも `cargo fmt` が必要です（#267、#270、#275、#282、#283）。
- numpy だけで動くテストのスキップ条件を直しました（#267）。
- ベンチマークと評価のスクリプトを直しました。速度ベンチマークの子プロセスに時間の上限を設け、ツールチェーンの版をビルドした場所で調べ、CSV にビルドの役割とドライバーのハッシュを記録します（#262、#286、#290）。読めない MXL の分類、凍結した一覧の重複した項目の拒否、外部比較での紛らわしいモデル名の拒否も加えました（#258、#276、#311）。
- 合成の楽譜で、運指を保つデータ拡張を試すスクリプトと記録を加えました。実データでの比較はまだです（#274、#278）。

### 研究

- 手と全身の模型で、連打と跳躍の動き、指の重さ、手の大きさを調べ直しました（#228、#249、#265、#288、#291）。
- 体幹と肩の比較基準に、ピアニスト8人の MOSA のデータを加えました（#165、#294）。
