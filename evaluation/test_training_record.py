import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import training_record as record

ROWS = [(0., .5, 60, 0, 1), (.5, 1., 62, 0, 2)]


class TrainingRecordTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.works = {"a": dict(work="A", train=True), "b": dict(work="B", train=True),
                      "c": dict(work="C", train=False)}
        self.file = self.root/"works.json"
        self.file.write_text(json.dumps(self.works))

    def model(self, name, keys="ab", rows=ROWS, file=None, text="x"):
        path = self.root/name
        record.save(path, lambda: (text, record.about(
            dict.fromkeys(keys, rows), file or self.file, self.works, seed=0)))
        return path

    def check(self, *models, excluded=("c",)):
        record.check(models, self.file, {"piece": list(excluded)})

    def test_models_of_the_works_file_pass(self):
        one, two = self.model("one"), self.model("two", text="y")
        both = self.root/"both"
        record.save(both, lambda: ("xy", dict(parts=[record.load(one), record.load(two)])))
        self.check(one, both)
        self.check(one, excluded=())

    def test_other_training_data_is_refused(self):
        good, other = self.model("good"), self.root/"other.json"
        other.write_text(json.dumps(self.works, indent=1))
        for i, change in enumerate((dict(keys="a"), dict(keys="abc"), dict(file=other),
                                    dict(rows=ROWS[::-1]), dict(rows=[(*ROWS[0][:4], 3), ROWS[1]]))):
            bad = self.model(f"bad{i}", **change)
            joined = self.root/f"joined{i}"
            record.save(joined, lambda: ("", dict(parts=[record.load(good), record.load(bad)])))
            for model in (bad, joined):
                with self.assertRaises(ValueError, msg=(i, model)):
                    self.check(good, model)

    def test_scored_works_are_refused(self):
        with self.assertRaisesRegex(ValueError, "is scored"):
            self.check(self.model("m"), excluded="a")
        with self.assertRaisesRegex(ValueError, "not in the works file"):
            self.check(self.root/"m", excluded="d")
        # Another recording of the same work, itself not used.
        self.works["c"]["work"] = "A"
        self.file.write_text(json.dumps(self.works))
        with self.assertRaisesRegex(ValueError, "is scored"):
            self.check(self.model("n"))

    def test_model_is_written_as_the_bytes_that_were_hashed(self):
        text, opened = "BEM-1\n1 2\n\n3\n", []
        real = Path.open

        def spy(path, mode="r", *args, **kwargs):
            opened.append((path.name, mode))
            return real(path, mode, *args, **kwargs)
        with patch.object(Path, "open", spy):
            path = self.model("m", text=text)
        # Text mode would change the line ends on Windows, which no run on Linux can show.
        self.assertIn(("m", "xb"), opened)
        self.assertEqual(path.read_bytes(), text.encode())
        self.check(path)
        path.write_bytes(text.replace("\n", "\r\n").encode())
        with self.assertRaisesRegex(ValueError, "not the model"):
            record.load(path)

    def test_changed_or_unrecorded_model_is_refused(self):
        path = self.model("m")
        with self.assertRaises(FileExistsError):
            self.model("m")
        path.write_text("z")
        with self.assertRaisesRegex(ValueError, "not the model"):
            record.load(path)
        (self.root/"bare").write_text("x")
        with self.assertRaises(FileNotFoundError):
            record.load(self.root/"bare")


if __name__ == "__main__":
    unittest.main()
