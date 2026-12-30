# 配布用 zip の公開の手順

Windows x64・Linux x64・macOS arm64 の zip は、タグを押すと CI（Release）が作り、**下書き**の GitHub Release に付けます。公開は手で行います（#305、#424）。

## 前もって確かめること

- `Cargo.toml` の `version` が公開する版になっていること。タグは `v` と版をつなげたもの（例: `v0.3.0`）にします。違うと Release は止まります。
- `CHANGELOG.md` にその版の見出し（例: `## 0.3.0（2026-12-31）`）があり、「未公開」に項目が残っていないこと。残っていると、タグのリビジョンに入っているのにリリースノートに載らない変更が出るので、Release は止まります。
- main の CI（Native packages を含む）が通っていること。

## 手順

1. 公開するリビジョンにタグを付けて押します（例: `git tag v0.3.0 <コミット>`、`git push origin v0.3.0`）。
2. CI（Release）が次を行います。
   - タグと `Cargo.toml` の版が同じか、CHANGELOG にその版があるかを確かめ、リリースノートを作ります（`distribution/release_notes.py`）。
   - Native packages と同じ手順で3つの zip を作り、同じ MusicXML・MIDI・`motion` を変換して、Linux と macOS の出力が Windows と1バイトも同じかを確かめます。同梱のモデルは試用版 `v0.2.0-event-preview` の Windows zip から取り出したものです。
   - 3つの zip と `SHA256SUMS.txt` を付け、リリースノートを本文にした下書きの Release を作ります。同じタグの Release がすでにあると止まり、上書きはしません。
3. 下書きを開き、zip・`SHA256SUMS.txt`・本文を確かめてから公開します。試用版として出すときは、公開の前に「Set as a pre-release」を選びます。

## しないこと

- 署名と公証はしません。macOS 版は署名・公証のない実行ファイルで、リリースノートにもそう書きます。
- crates.io への公開はしません。

## リリースノートだけを見る

    python distribution/release_notes.py 0.3.0

`--strict` を付けると、タグを押したときと同じく「未公開」に項目が残っていればエラーにします。PR でこのワークフローや `distribution/release_notes.py` を変えたときは、Release が下書きを作らずに zip とリリースノートができるところまでを動かします。
