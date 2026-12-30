"""Write the Japanese GitHub Release notes for one version from CHANGELOG.md.

The notes are a fixed introduction (what the zips are, how to verify them, the
unsigned macOS build and the open accuracy and rights checks) followed by the
CHANGELOG section of that version. With --strict, a CHANGELOG whose 未公開
(unreleased) section still has entries is an error, because those changes would
be in the tagged revision but missing from the notes.
"""
import argparse
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent.parent

INTRO = """\
Windows x64・Linux x64（glibc）・macOS arm64（Apple シリコン）向けの、Python や Rust を入れずに使える zip です。学習済みの EventV1 モデル（`models/event.packed`）を同梱しています。

## 使い方

- zip を全部展開します。Linux と macOS では、実行権を残すため `unzip` で展開してください。
- Windows: `.\\finger.ps1 input.mxl output.mxl`
- Linux・macOS: `sh ./finger.sh input.mxl output.mxl`
- MIDI は `--auto-hands` などの手の指定が要ります（例: `sh ./finger.sh input.mid output.json --auto-hands`）。
- 使う前に、このページの `SHA256SUMS.txt` で zip を、zip の中の `SHA256SUMS.txt` で中身を確かめてください。

## 注意

- macOS 版は署名も公証もしていません。macOS が開くのを拒むことがあります。
- Linux 版は、CI のビルド機（GitHub Actions の ubuntu-latest）の glibc 以上が要ります。
- 3つの zip は同じリビジョンから作り、同じ MusicXML・MIDI・`motion` の出力が Linux・macOS と Windows で1バイトも違わないことを CI（Native packages）で確かめています。
- 同梱のモデルは試用版 `v0.2.0-event-preview` と同じチェックポイントです。このチェックポイントの精度は独立には測っていません。第三者の再配布の権利も独立には確かめていません。学習に使った録音や非公開の評価データは含めていません。詳しくは zip の中の `MODEL_CARD.md` を見てください。
- 出力の運指は、演奏の前に確かめてください。
"""


def section(text, heading):
    """Return the body of the level-2 section whose heading starts with `heading`."""
    lines = text.splitlines()
    start = None
    for i, line in enumerate(lines):
        if line.startswith("## "):
            if start is not None:
                return "\n".join(lines[start:i]).strip()
            title = line[3:].strip()
            if title == heading or title.startswith(heading + "（") or title.startswith(heading + " "):
                start = i + 1
    if start is None:
        return None
    return "\n".join(lines[start:]).strip()


def heading_line(text, heading):
    for line in text.splitlines():
        if line.startswith("## "):
            title = line[3:].strip()
            if title == heading or title.startswith(heading + "（") or title.startswith(heading + " "):
                return title
    return None


def absolute_links(body, repo, ref):
    """Point relative Markdown links at the tagged revision, since a Release page has no base path."""
    def fix(m):
        target = m.group(2)
        if re.match(r"[a-z][a-z0-9+.-]*:", target, re.I) or target.startswith("#"):
            return m.group(0)
        return "%s(https://github.com/%s/blob/%s/%s)" % (m.group(1), repo, ref, target.lstrip("./"))
    return re.sub(r"(\[[^\]]*\])\(([^)\s]+)\)", fix, body)


def notes(changelog, version, repo, ref, strict=False):
    unreleased = section(changelog, "未公開")
    if strict and unreleased:
        raise ValueError("CHANGELOG.md の「未公開」に項目が残っています。版の見出しに移してからタグを付けてください")
    title = heading_line(changelog, version)
    body = section(changelog, version)
    if not body:
        raise ValueError("CHANGELOG.md に版 %s の見出しがありません" % version)
    out = ["# BCNO-APF %s" % version, "", INTRO, "## %sの変更点" % title, "", absolute_links(body, repo, ref), ""]
    return "\n".join(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("version")
    parser.add_argument("--changelog", type=Path, default=ROOT / "CHANGELOG.md")
    parser.add_argument("--repo", default="xmeta/bcno-apf")
    parser.add_argument("--ref", help="revision that relative links point at (default: v + version)")
    parser.add_argument("--strict", action="store_true", help="fail when 未公開 still has entries")
    a = parser.parse_args(argv)
    try:
        text = notes(a.changelog.read_text(encoding="utf-8"), a.version, a.repo, a.ref or "v" + a.version, a.strict)
    except ValueError as e:
        parser.error(str(e))
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
