# `--release-legato`

演奏の MIDI では、前の音を離す前に次の鍵盤を押すのがふつうです（レガートの重なり）。`--auto-hands` はこの音を押さえたままの音として扱うので、押さえている指をまたぐ指使い（親指くぐりなど）を選べません（#316）。`--release-legato` は、1回目に解いた手で、同じ手の次の打鍵を越えて鳴っている音をその打鍵で離し、もう一度解きます。2026-12-25 に main 082022c と、それにこのオプションを加えたもののリリースビルドで測りました。

どれも開発中の確認で、独立した試験ではありません。人の運指で確かめたのは1曲だけです。

## 人の運指との比較（1曲）

入力は `cross_weight.md` と同じペツォールトのメヌエット ト長調（楽譜、演奏の MIDI、演奏者の手と指）で、リポジトリには含めません。

```
python evaluation/cross_weight.py events BINARY midi.mid fingering_events.csv --extra="--repair-midi --adaptive-beam"
python evaluation/cross_weight.py events BINARY midi.mid fingering_events.csv --extra="--repair-midi --adaptive-beam --release-legato"
```

| MIDI の扱い | 手が一致 | 指が一致 | 楽譜から出した運指との一致 |
|---|---|---|---|
| 離さない（main） | 210/214 | 121/214 | 166/203 |
| `--release-legato` | 212/214 | 131/214 | 190/203 |

`--cross-weight` 20 の既定で、107音を離しました。右手の140音のうち65音、左手の75音のうち42音が、同じ手の次の打鍵の時点でまだ鳴っていました。楽譜から出した運指との一致は、楽譜の203音と MIDI の音を演奏者の行で対応させて数えました。

時間は2回解くぶん長くなり、この曲では53 msから114 msになりました（1回ずつの測定）。

## 楽譜から作った MIDI との比較

```
python evaluation/cross_weight.py synthetic synthetic
python evaluation/legato.py compare BINARY synthetic/*.musicxml
python evaluation/legato.py compare BINARY scores/*.mxl scores/*.musicxml
```

楽譜を、書かれたとおりの MIDI と、どの音も80ミリ秒長く押さえた MIDI にして、楽譜そのものの `--auto-hands` の出力と比べます（同じ書かれた時刻と音高で、手と指が同じ音の数）。公開楽譜は `cross_weight.md` の8曲です（Op.1-3 は `--repair-score` が要るので数えていません）。

| 入力 | 音 | 書かれたとおり（main） | 書かれたとおり（離す） | 80 ms 重ねる（main） | 80 ms 重ねる（離す） |
|---|---|---|---|---|---|
| 合成楽譜100曲 | 2818 | 2818 | 2813 | 2168 | 2627 |
| 公開楽譜7曲 | 3961 | 3783 | 3768 | 219 | 300 |

- 重ねた MIDI では、合成楽譜で77%から93%に上がりました。40 ms と150 ms でも同じ数でした。
- 公開楽譜7曲の重ねた MIDI は、離すかどうかに関わらず5曲が探索で止まりました（1回目が解けないと離せません）。解けた2曲（アロハ・オエ、Schoenberg Op.19-2）では 219 から 300 に上がりました。
- 書かれたとおりの MIDI では、終わりがどの打鍵の時刻とも重ならない音だけを離すので、ほとんど変わりません。それでも同じ手の中で伸ばす音を離すことがあり、合成楽譜で5音、公開楽譜で15音が変わりました。

## 結論

演奏の MIDI では、このオプションで楽譜から出した運指に近づき、メヌエットでは演奏者の指との一致も上がりました。同じ手の中で書かれた保持音も離してしまうので、既定にはしていません。過去の MIDI を使った評価（PianoVAM など）の数字を変えないためでもあります。
