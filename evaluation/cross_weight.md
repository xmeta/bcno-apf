# `--cross-weight` の既定値

`--auto-hands` は、左右の手が交差する音の組（JSON の `inverted_key_pairs`）を `--cross-weight` の重みで減点します。既定値を0から20にした根拠です（#295）。2026-12-25 に、main 0022664 と、それに既定値の変更だけを加えたもののリリースビルドで測りました。手順は `cross_weight.py` です。

どれも選んだ値を確かめる開発用の評価で、独立した試験ではありません。人の運指で確かめたのは1曲だけです。

## 入力

| 入力 | 由来と加工 | SHA-256 |
|---|---|---|
| score.mxl | Petzold のメヌエット ト長調 BWV Anh. 114（Audiveris による読み取り、32小節） | 94621c40…7c09840 |
| midi.mid | 同じ曲の演奏 | a0f88e6b…0abafe3eb |
| fingering_events.csv | 同じ演奏の手と指（215行） | 8698cc63…4b228546 |
| music21-10.5.3-py3-none-any.whl | `pip download music21==10.5.3 --no-deps` | 55463b64…682ffcf |
| 公開楽譜8曲（うち Joplin は解けず） | wheel から `cross_weight.py music21` で作る。加工と各ファイルのハッシュは `MUSIC21` の表 | — |
| 合成楽譜100曲 | `cross_weight.py synthetic OUT`（seed 1000〜1099、2〜8小節） | 連結 d1520bd0…cfbb2a |

上の3つは提供を受けたデータで、出どころと権利が確かめられていないためリポジトリには含めません。ハッシュはここでは省略して書き、完全な値は非公開の記録に残しています。CSV のうち25行は手か指の列が空で、指の名前（例: RRF）から補いました。同じ (onset, pitch, 手, 指) の行が1つあり、1行として数えました。

公開楽譜の加工は次の2つです。装飾音（grace note）に未対応のため、H.186 とポロネーズ Op.1-2・1-3 は `<grace` を含む `<note>` を取り除きました（#297）。Handel と Liliuokalani は歌のパートを除き、ピアノのパートだけを残しました。

## 人の運指との比較（1曲）

```
python evaluation/cross_weight.py events BINARY score.mxl fingering_events.csv
python evaluation/cross_weight.py events BINARY midi.mid fingering_events.csv --extra="--repair-midi --adaptive-beam"
```

分母は CSV の214行（重複を除く）です。対応しなかった行は誤りとして数えます。楽譜の203音はすべて行と対応し、残りの11行は楽譜にない装飾音（B4 と C5 を交互に弾く音）でした。MIDI は出力のテンポ表で秒にし、音高ごとに時刻順で1対1に、20ミリ秒以内の行と対応させました。214音すべてが対応し、`--repair-midi` は重なった打鍵1件と重複1件を直しました。この曲では、上の段の音はすべて右手、下の段の音はすべて左手で弾かれていました。

| 入力 | 重み | 手が一致 | 指が一致 | 左右が逆の組 |
|---|---|---|---|---|
| 楽譜 | 0 | 2/214 | 0/214 | 147 |
| 楽譜 | 1, 5, 20, 100, 1000 | 201/214 | 133/214 | 0 |
| MIDI | 0 | 0/214 | 0/214 | 229 |
| MIDI | 1, 5, 20, 100, 1000 | 210/214 | 121/214 | 0 |

重み0では、楽譜でも MIDI でも左右の手が曲全体で入れ替わりました。指は手が合ったうえで数えるので0になります。どの重みでも同じ214行で採点しました。

この曲で重みが0のとき、入れ替えた手の基本コストは書かれた手より少しだけ低くなります（`--beam 128` で475と477）。探索の失敗ではなく、交差を減点しないと入れ替えのほうが安く見積もられます。一方、別に試した短い合成楽譜では、重み0・幅16の探索が入れ替えた手（基本コスト74）を選び、幅64では書かれた手（56）を選びました。探索の幅によって入れ替わることもあります。

## main と変更後の比較

```
python evaluation/cross_weight.py music21 music21-10.5.3-py3-none-any.whl scores
python evaluation/cross_weight.py synthetic synthetic
python evaluation/cross_weight.py paired MAIN_BINARY BINARY --repeat 9 score.mxl "midi.mid::--repair-midi --adaptive-beam" scores/mozart_k545_movement1_exposition.mxl "scores/cpebach_h186.nograce.musicxml::--adaptive-beam" scores/schumann_clara_polonaise_op1n2.nograce.musicxml "scores/schumann_clara_polonaise_op1n3.nograce.musicxml::--repair-score" scores/schoenberg_opus19_movement2.mxl scores/handel_rinaldo_Lascia_chio_pianga.piano.musicxml scores/liliuokalani_aloha_oe.piano.musicxml scores/joplin_maple_leaf_rag.mxl "scores/joplin_maple_leaf_rag.mxl::--adaptive-beam"
python evaluation/cross_weight.py paired MAIN_BINARY BINARY --repeat 5 synthetic/*.musicxml
```

`--cross-weight 0` を付けた変更後の出力は、111件すべてで main の既定の出力と同じバイト列でした（失敗した入力では同じエラー）。下の表は段と一致した音の数で、分母は楽譜の音の数です。段は記譜で、人の手の正解ではありません。時間は main と変更後を9回ずつ、走らせる順を1回ごとに入れ替えて測った中央値です。どの回も、終了状態と出力は1回目と同じでした。

| 楽譜 | 音 | main（0） | 変更後（20） | main の時間 | 変更後の時間 |
|---|---|---|---|---|---|
| Petzold（score.mxl） | 203 | 2 | 201 | 25.4 ms | 23.8 ms |
| Petzold（midi.mid、左右が逆の組） | — | 229 | 0 | 62.2 ms | 34.1 ms |
| Mozart K.545 第1楽章 提示部 | 191 | 188 | 188 | 24.3 ms | 21.7 ms |
| C. P. E. Bach H.186（`--adaptive-beam`） | 804 | 154 | 770 | 184.6 ms | 191.3 ms |
| C. Schumann ポロネーズ Op.1-2 | 667 | 24 | 646 | 83.5 ms | 78.2 ms |
| C. Schumann ポロネーズ Op.1-3（`--repair-score`） | 884 | 786 | 787 | 126.3 ms | 104.3 ms |
| Schoenberg Op.19-2 | 92 | 38 | 46 | 18.0 ms | 17.3 ms |
| Handel「私を泣かせてください」ピアノ | 453 | 35 | 417 | 82.1 ms | 104.7 ms |
| Liliuokalani「アロハ・オエ」ピアノ | 265 | 241 | 241 | 38.3 ms | 37.4 ms |

- Petzold と、解けた公開楽譜7曲の計8曲のうち、main では4曲（Petzold、H.186、Op.1-2、Handel）でほぼ全体の手が入れ替わり、変更後は0曲でした。変更後に一致が下がった曲はありません。
- 合成楽譜100曲: main は1曲が探索で止まり、残る99曲のうち18曲で手が入れ替わりました（段との一致が半分未満）。変更後は100曲とも解け、入れ替わりは0曲でした。99曲の合計で段との一致は 2238 から 2713（2795音中）に増え、18曲で上がり、2曲で2音ずつ下がりました。
- 時間（変更後÷main）は、合成楽譜で中央値 0.95（1曲ずつでは 0.53〜1.88、どれも数ミリ秒の曲です）、上の表の曲で 0.55〜1.28 でした。測るたびに1割から2割ほど変わります。MIDI は幅32で解けるようになり短くなりました。
- Joplin「Maple Leaf Rag」はどちらでも解けませんでした。幅16では main が13小節目、変更後は1小節目で止まります。`--adaptive-beam` ではどちらも13小節目で止まります。

比べられなかった公開楽譜です。

- 装飾音を除いても解けなかった: ポロネーズ Op.1-4（1小節目で BeamExhausted）
- 同じ鍵盤を両手で押さえる箇所がある: ポロネーズ Op.1-1
- タイの読み込みで止まった（「タイが重複しています」など）: Beach、Schubert「菩提樹」、C. Schumann Op.17 第3楽章、R. Schumann「詩人の恋」第2曲・Op.48-2、Weber のクラリネット小協奏曲（いずれもピアノのパートを抜き出したもの）
- タイの終わりの音がない: Schoenberg Op.19-6

## 意図した手の交差

20は書かれた交差も減点します。たとえば左手の G4 が右手の C4 より上で同時に鳴る楽譜では、既定では右手が両方を弾きます。交差を残したい音には `bcno-apf:hand-pin` を書きます。印のある音の手は重みによらず変わらず、コストには交差の数×重みが加わります（`tests/cross_weight_default.rs`）。

## 結論

既定を20にしました。0は曲全体の手の入れ替わりを防げず、1でも防げない曲がありました。5以上なら今回の入力ではどれも防げ、20は試した重みの中で最良か同点でした。100以上では、段をまたいで書かれた Op.1-3 で一致が少し下がりました。人の運指で確かめたのは1曲だけで、段との一致は正解ではありません。楽譜と演奏データはリポジトリに含めていません。

## 追記: 押さえ方ごとの試し直しにかかる資源（#307）

探索が止まったときの試し直し（#302、#303）で増える時間とメモリを、#303 の前（94883cf）と後（b223fa1）のリリースビルドで、同じ実行を並べて測りました。手順は `retry_resources.py`、1件ずつの結果は `retry_resources.json` です。

```
python evaluation/retry_resources.py corpus music21-10.5.3-py3-none-any.whl scores
python evaluation/cross_weight.py synthetic synthetic
python evaluation/retry_resources.py measure BEFORE AFTER evaluation/retry_resources.json --scores scores --synthetic synthetic --private "score.mxl::" --private "score.mxl::--adaptive-beam" --private "score.mxl::--cross-weight 0" --private "score.mxl::--beam 64" --private "midi.mid::--repair-midi" --private "midi.mid::--repair-midi --adaptive-beam" --private "midi.mid::--repair-midi --cross-weight 0" --repeat 5
```

- **入力:** `retry_resources.py` の `ROSTER` にある公開楽譜23ファイル（music21 10.5.3 のコーパスから。上の8曲のほか、比べられなかった曲と、その装飾音を除いたもの。加工と各ファイルの SHA-256 は表のとおり）を、既定、`--adaptive-beam`、`--cross-weight 0`、`--beam 64` で。合成楽譜100曲を既定と `--cross-weight 0` で。score.mxl を4通り、midi.mid を3通り。合計299件です。score.mxl と midi.mid のハッシュは結果に書かず、非公開の記録に残しています。
- **測り方:** 各件を5回ずつ、前と後を交互の順（偶数回目は前が先）に走らせました。1回ずつ小さな C の補助プログラムから起動し、単調時計で時間を、`wait4` の `ru_maxrss`（Linux では KiB）でピークメモリを測りました。Python から直接起動すると Python 自身のメモリが含まれるためです。この起動のしかたで `/bin/true` を測ると 1,312 KiB でした。表の時間は5回の中央値、ピーク RSS は5回の最大で、JSON には各回の値（`runs_ms`、`runs_rss_kib`）も残しています。Linux 以外では止まります。走らせる前に、二つのバイナリが実行できるファイルであること、公開楽譜が `ROSTER` のハッシュと一致すること、すべての入力があることを確かめ、1回が `--timeout`（既定600秒、正の数）を超えたら測定を止めます。バイナリと入力の SHA-256 は最初の実行の前に取り、最後の実行のあとにもう一度確かめます。わかるのは測り終えたときに同じであることだけで、途中で変わってから元に戻ったファイルは見つけられないので、測るあいだはファイルを変えないことを前提にしています。
- **計算機:** Linux 6.18（x86_64、glibc 2.39）、Intel Xeon 2.30GHz の4コア、Python 3.13。2026-12-25 に測りました。

結果です。299件とも、5回の終了状態、出力、標準エラーは1回目と同じでした。

| 件 | 数 | 結果 |
|---|---|---|
| 前に解けていた | 232 | 出力（JSON、終了状態、標準エラー）は232件ともバイト単位で同じ。時間の比（後÷前）は中央値0.988（0.77〜1.24）、ピーク RSS の比は中央値1.012（0.97〜1.05） |
| 試し直して新しく解けた | 18 | 時間は5〜553ミリ秒（最大は Maple Leaf Rag の `--beam 64`）、ピーク RSS は5,448〜12,656 KiB |
| 前も後も解けない | 49 | 時間の差（後−前）は−1.9〜11.0ミリ秒、ピーク RSS は4,632〜15,816 KiB |

時間の比の幅は、数ミリ秒で終わる実行が多いためのばらつきです。どれも、測った入力での値で、上限の保証ではありません。
