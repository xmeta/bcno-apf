import unittest
from pathlib import Path
from release_notes import notes, main

CHANGELOG = """# 変更履歴

## 未公開

## 1.2.0（2027-01-05）

### 2027-01-05

- 表を [docs/table.md](docs/table.md) に、[外部](https://example.com/a) と [見出し](#top) も（#1）。

## 1.1.0（2027-01-01）

- 古い項目。
"""


class ReleaseNotes(unittest.TestCase):
    def test_section_and_intro(self):
        text = notes(CHANGELOG, "1.2.0", "o/r", "v1.2.0", strict=True)
        self.assertTrue(text.startswith("# BCNO-APF 1.2.0\n"))
        self.assertIn("macOS 版は署名も公証もしていません", text)
        self.assertIn("## 1.2.0（2027-01-05）の変更点", text)
        self.assertIn("### 2027-01-05", text)
        self.assertNotIn("古い項目", text)

    def test_links(self):
        text = notes(CHANGELOG, "1.2.0", "o/r", "v1.2.0")
        self.assertIn("[docs/table.md](https://github.com/o/r/blob/v1.2.0/docs/table.md)", text)
        self.assertIn("[外部](https://example.com/a)", text)
        self.assertIn("[見出し](#top)", text)

    def test_last_section(self):
        self.assertIn("古い項目", notes(CHANGELOG, "1.1.0", "o/r", "v1.1.0"))

    def test_missing_version(self):
        with self.assertRaises(ValueError):
            notes(CHANGELOG, "1.3.0", "o/r", "v1.3.0")
        # A version is a whole heading word, not a prefix of another version.
        with self.assertRaises(ValueError):
            notes(CHANGELOG, "1.2", "o/r", "v1.2")

    def test_unreleased_entries(self):
        pending = CHANGELOG.replace("## 未公開\n", "## 未公開\n\n- まだ版にない項目。\n")
        self.assertIn("1.2.0", notes(pending, "1.2.0", "o/r", "v1.2.0"))
        with self.assertRaises(ValueError):
            notes(pending, "1.2.0", "o/r", "v1.2.0", strict=True)

    def test_repository_changelog(self):
        # The current version in Cargo.toml has a CHANGELOG section.
        import tomllib
        root = Path(__file__).resolve().parent.parent
        version = tomllib.loads((root / "Cargo.toml").read_text(encoding="utf-8"))["package"]["version"]
        notes((root / "CHANGELOG.md").read_text(encoding="utf-8"), version, "o/r", "v" + version)

    def test_cli_error(self):
        with self.assertRaises(SystemExit):
            main(["0.0.0-none"])


if __name__ == "__main__":
    unittest.main()
