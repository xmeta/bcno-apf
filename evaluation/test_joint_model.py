import contextlib
import hashlib
import io
import json
import tempfile
import types
import unittest
import unittest.mock
from pathlib import Path

try:
    import numpy as np
    import torch
    import joint_model
except ImportError:
    joint_model = None
try:
    import motion_model
except ImportError:
    motion_model = None


def piece(size, seed=0):
    rng = np.random.default_rng(seed)
    on = np.cumsum(rng.choice([0, .1, .25], size)) + 1
    left = rng.integers(2, size=size)
    pitch = np.where(left, rng.integers(40, 58, size), rng.integers(62, 80, size))
    return [(float(a), float(a) + .2, int(p), int(h), int(f)) for a, p, h, f in zip(
        on, pitch, left, rng.integers(0, 6, size))]


@unittest.skipUnless(joint_model, "needs numpy and torch")
class Joint(unittest.TestCase):
    def test_mirror_swaps_hands_and_keeps_fingers(self):
        rows = piece(40)
        plain, turned = (joint_model.ordered(rows, 0, m) for m in (False, True))
        for a, b in ((plain, turned),):
            first, second = ({int(row): (int(p), int(h), int(f)) for row, _, _, p, h, f in zip(*v)}
                             for v in (a, b))
            for row, (p, h, f) in first.items():
                self.assertEqual(second[row], (124 - p, 1 - h, f))

    def test_padding_does_not_change_a_chunk(self):
        torch.manual_seed(0)
        model = joint_model.Joint(32, 1, 4, 16).eval()
        short, long = (tuple(v[:n] for v in joint_model.prepare(piece(50, n), 0, False)) for n in (20, 50))
        with torch.no_grad():
            alone = model.encode(*joint_model.collate([short]))[0]
            padded = model.encode(*joint_model.collate([short, long]))[0, :20]
        self.assertLess(float((alone - padded).abs().max()), 1e-5)

    def test_wrong_hands_teach_no_finger(self):
        item = tuple(joint_model.prepare(piece(60), 0, False))
        torch.manual_seed(0)
        model = joint_model.Joint(32, 1, 4, 16).eval()
        state = model.encode(*joint_model.collate([item]))
        wrong = item[6].copy()
        wrong[:10] = 1 - wrong[:10]
        hidden = item[7].copy()
        hidden[:10] = -1
        with torch.no_grad():
            a = joint_model.finger_loss(model, state, [item], [wrong])
            b = joint_model.finger_loss(model, state, [(*item[:7], hidden)], [wrong])
        self.assertAlmostEqual(float(a), float(b), places=5)

    def test_source_is_refused_without_the_joint_network(self):
        base = ["x", "run", "p", "l", "w", "o", "--name", "n", "--source"]
        for more, reason in (([], "--source needs --printed"), (["--printed", "s", "--kind", "split"], "not of --kind split")):
            with unittest.mock.patch("sys.argv", base + more), contextlib.redirect_stderr(io.StringIO()) as said:
                with self.assertRaises(SystemExit):
                    joint_model.main()
            self.assertIn(reason, said.getvalue())

    def test_the_source_starts_at_nothing_and_leaves_the_hand(self):
        torch.manual_seed(0)
        model = joint_model.Joint(32, 1, 4, 16, source=True).eval()
        rows = piece(60)
        for a, b in zip(joint_model.predict(model, rows), joint_model.predict(model, rows, True)):
            np.testing.assert_array_equal(a, b)
        torch.nn.init.ones_(model.adapter[2].weight)
        played, score = (joint_model.predict(model, rows, v) for v in (False, True))
        np.testing.assert_array_equal(played[0], score[0])
        self.assertGreater(np.abs(played[1] - score[1]).max(), 1e-4)

    def test_a_network_without_source_starts_one_with(self):
        options = types.SimpleNamespace(seed=0, width=32, layers=1, epochs=0, rate=1e-3, source=True)
        with tempfile.TemporaryDirectory() as tmp:
            options.start = Path(tmp)/"first.pt"
            torch.save(joint_model.Joint(32, 1).state_dict(), options.start)
            model = joint_model.train([piece(30)], options, scores=[True])
            self.assertIsNotNone(model.adapter)
            torch.save(joint_model.Joint(32, 2).state_dict(), options.start)
            with self.assertRaisesRegex(ValueError, "another network"):
                joint_model.train([piece(30)], options)
        options = types.SimpleNamespace(seed=0, width=32, layers=1, epochs=2, rate=1e-3, source=True)
        model = joint_model.train([piece(150), piece(150, 1)], options, scores=[False, True])
        self.assertGreater(float(model.adapter[2].weight.abs().max()), 0)

    def test_training_predicts_every_row(self):
        options = types.SimpleNamespace(seed=0, width=32, layers=1, epochs=2, rate=1e-3)
        rows = piece(150)
        model = joint_model.train([rows], options)
        left, own, given = joint_model.predict(model, rows)
        self.assertEqual((left.shape, own.shape, given.shape), ((150,), (150, 5), (150, 5)))
        np.testing.assert_allclose(own.sum(1), 1, atol=1e-4)

    @unittest.skipUnless(joint_model and torch.cuda.is_available(), "needs a GPU")
    def test_gpu_gives_the_same_answers(self):
        options = types.SimpleNamespace(seed=0, width=32, layers=1, epochs=2, rate=1e-3, device="cuda")
        rows = piece(150)
        model = joint_model.train([rows], options)
        found = joint_model.predict(model, rows)
        for a, b in zip(found, joint_model.predict(model.cpu(), rows)):
            np.testing.assert_allclose(a, b, atol=1e-3)

    def test_rehand_moves_only_notes_without_a_finger(self):
        vam = [(*r[:4], 0 if n % 3 == 0 else r[4]) for n, r in enumerate(piece(90, 1))]
        data = {"fe000": piece(90), "vam": vam}
        options = types.SimpleNamespace(out=Path("."), rehand="n", device="cpu")
        with unittest.mock.patch.object(joint_model, "restore") as restore, \
                unittest.mock.patch.object(joint_model, "predict", lambda model, rows: (np.full(len(rows), 5.),)), \
                contextlib.redirect_stdout(io.StringIO()):
            found = joint_model.rehanded(data, data, 2, options)
        self.assertEqual(restore.call_args[0][0], Path("n.2.pt"))
        self.assertEqual(found["fe000"], data["fe000"])
        for old, new in zip(vam, found["vam"]):
            self.assertEqual((old[:3], old[4]), (new[:3], new[4]))
            if old[4]:
                self.assertEqual(old[3], new[3])
        self.assertNotEqual(found["vam"], vam)

    def test_rehand_takes_only_a_run_of_these_notes(self):
        data = {f"fe{i:03}": piece(20, i) for i in range(5)}
        works = {k: dict(work=k, player=k, train=True) for k in data}
        with tempfile.TemporaryDirectory() as tmp:
            options = types.SimpleNamespace(out=Path(tmp), rehand="n")
            models = {}
            for i in range(len(joint_model.folds(works))):
                (options.out/f"n.{i}.pt").write_bytes(bytes([i]))
                models[str(i)] = hashlib.sha256(bytes([i])).hexdigest()
            for change, fine in ((dict(), True), (dict(models={}), False), (dict(notes="other"), False)):
                about = dict(joint_model.identity(data, works), models=models) | change
                np.savez(options.out/"n.npz", identity=json.dumps(about))
                if fine:
                    self.assertEqual(joint_model.rehand_record(options, data, works), models)
                else:
                    with self.assertRaises(ValueError):
                        joint_model.rehand_record(options, data, works)


def sky_cache(folder, rows):
    """A cache of one recording for training and one to watch, sealed by a manifest."""
    entries = {}
    for split, player in (("train", "3"), ("watch", "13")):
        path, about = folder/f"{split}.npz", dict(kind="sky", split=split, player="sky" + player,
                                                  piece="mozart_k545_1", take="t1")
        y = np.random.default_rng(0).normal(size=(200, 51, 3)).astype("f4")*50
        np.savez(path, rows=rows, y=y, about=json.dumps(about))
        entries[path.name] = motion_model.entry([], None, path, about)
    motion_model.seal(folder, entries)


@unittest.skipUnless(joint_model and motion_model, "needs numpy, pandas, scipy and torch")
class Motion(unittest.TestCase):
    def test_keys_are_symmetric_about_d(self):
        for p in range(21, 104):
            self.assertAlmostEqual(motion_model.key_x(p) + motion_model.key_x(124 - p), 2*motion_model.MIDDLE)

    def test_mirrored_keys_have_the_same_colour(self):
        for p in range(21, 104):
            self.assertEqual(motion_model.black(p), motion_model.black(124 - p))

    def test_a_recording_that_leaves_the_piano_has_no_mirror_image(self):
        y = np.zeros((5, 20, 3))
        for pitch, there in ((21, True), (103, True), (104, False), (108, False)):
            rows = np.array([[0, 1, 60, 0, 1, 64], [0, 1, pitch, 0, 5, 64]], float)
            self.assertEqual(motion_model.mirrored(rows, y, "elise") is not None, there)

    def test_mirroring_twice_changes_nothing(self):
        rows = np.array([[*r, 64] for r in piece(20)], float)
        for kind, size in motion_model.POINTS.items():
            y = np.random.default_rng(0).normal(size=(5, size, 3))
            back = motion_model.mirrored(*motion_model.mirrored(rows, y, kind), kind)
            np.testing.assert_allclose(back[0], rows)
            np.testing.assert_allclose(back[1], y)

    def test_barred_works_are_never_read(self):
        row = dict(participant_id="7", piece_id="chopin_nocturne_op9_no2")
        self.assertEqual(motion_model.role(row), "barred")
        self.assertEqual(motion_model.role(row | dict(piece_id="mozart_k545_1")), "player")
        self.assertEqual(motion_model.role(dict(participant_id="3", piece_id="bach_minuet_g")), "piece")

    def test_a_cache_must_match_its_manifest_and_the_rules(self):
        rows = np.array([[*r, 64] for r in piece(30)], float)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            sky_cache(tmp, rows)
            self.assertEqual([a["split"] for _, a in motion_model.recordings(tmp)], ["train", "watch"])
            sealed = motion_model.manifest(tmp).read_text()

            def refused(reason):
                with self.assertRaisesRegex(ValueError, reason):
                    motion_model.gather(tmp, None, ("train",), jobs=1)
                sky_cache(tmp, rows)
            # A player set apart after the cache was made must not stay in training.
            with unittest.mock.patch.object(motion_model, "PLAYERS", (3, 7, 16)):
                refused("the rules say player")
            with unittest.mock.patch.dict(motion_model.RULES, players=[3, 7, 16]):
                with self.assertRaisesRegex(ValueError, "other rules"):
                    motion_model.recordings(tmp)
            with unittest.mock.patch.object(motion_model, "BARRED", ("mozart_k545_1",)):
                refused("the rules say barred")
            motion_model.manifest(tmp).unlink()
            refused("no manifest")
            (tmp/"old.npz").write_bytes((tmp/"train.npz").read_bytes())
            with self.assertRaisesRegex(ValueError, "does not hold"):
                motion_model.recordings(tmp)
            (tmp/"old.npz").unlink()
            with np.load(tmp/"train.npz") as z:
                changed = dict(z)
            np.savez(tmp/"train.npz", **changed | dict(y=changed["y"] + 1))
            refused("not the file")
            self.assertEqual(motion_model.manifest(tmp).read_text(), sealed)

    def test_a_changed_source_is_converted_again(self):
        def make(task):
            source, _, out, about = task
            np.savez(out, y=np.frombuffer(source.read_bytes(), "u1"), about=json.dumps(about))
        with tempfile.TemporaryDirectory() as tmp:
            source, out, about = Path(tmp)/"a", Path(tmp)/"a.npz", dict(split="train")
            source.write_bytes(b"one")
            first, new = motion_model.convert((make, [source], (source, None, out, about), None))
            self.assertTrue(new)
            self.assertEqual(motion_model.convert((make, [source], (source, None, out, about), first)), (first, False))
            for change in (dict(labels=[1]), dict(about=dict(split="player")), dict(data=b"two")):
                source.write_bytes(change.get("data", b"one"))
                args = source, change.get("labels"), out, change.get("about", about)
                self.assertTrue(motion_model.convert((make, [source], args, first))[1])

    def test_sky_recordings_for_training_only(self):
        rows = np.array([[*r, 64] for r in piece(30)], float)
        works = {str(i): dict(work=w, player="p", train=True, role="final" if "scriabin" in w else "train")
                 for i, w in enumerate(joint_model.SHARED.values())}
        with tempfile.TemporaryDirectory() as tmp:
            tmp, entries = Path(tmp), {}
            for i, (name, player) in enumerate((
                    ("fink_4", "3"), ("mozart_k545_1", "4"), ("mozart_k545_1", "7"), ("bach_minuet_g", "3"),
                    ("scriabin_sonata_no_2", "5"), ("beethoven_1", "3"), ("", "8"))):
                path = tmp/f"sky_{i}.npz"
                about = dict(kind="sky", split=motion_model.role(dict(participant_id=player, piece_id=name)),
                             player="sky" + player, piece=name, take="t")
                np.savez(path, rows=rows, about=json.dumps(about))
                entries[path.name] = motion_model.entry([], None, path, about)
            motion_model.seal(tmp, entries)
            data, about = joint_model.sky(tmp, works)
            self.assertEqual({k: v["work"] for k, v in about.items()},
                             {"sky_0": "sky fink_4", "sky_1": "mozart k545"})
            self.assertEqual(data["sky_0"], piece(30))
            with self.assertRaisesRegex(ValueError, "not in the works file"):
                joint_model.sky(tmp, {})

            # In the fold that scores a work, no other performance of it is learned.
            (tmp/"works.json").write_text(json.dumps(works))
            here = next(k for k, v in works.items() if v["work"] == "mozart k545")
            options = types.SimpleNamespace(works=tmp/"works.json", kind="split")
            for held, count in ((here, 2), (next(k for k in works if k != here), 3)):
                with unittest.mock.patch.object(joint_model, "split_fold", return_value=({}, 0)) as fold:
                    with contextlib.redirect_stdout(io.StringIO()):
                        joint_model.run_fold(({here: piece(30), "x": piece(30)} | {held: piece(30)}, [held], 0,
                                              options, data, about))
                self.assertEqual(len(fold.call_args[0][0]), count + (held != here))

    def test_mosa_gives_hands_but_no_scored_work(self):
        def rows(seed):  # a melody over a bass, long enough to be known again
            tune = np.random.default_rng(seed).integers(65, 85, 60)
            return [(i*.5, i*.5 + .4, int(p), 0, 1) for i, p in enumerate(tune)] + [
                (i*.5, i*.5 + .4, 48, 1, 5) for i in range(60)]
        works = dict(a=dict(work="a", train=True, role="train"), b=dict(work="b", train=True, role="train"),
                     z=dict(work="z", train=False, role="final"))
        stored = dict(a=rows(1), b=rows(2), z=rows(3))
        with tempfile.TemporaryDirectory() as tmp:
            tmp, entries = Path(tmp), {}
            for i, seed in enumerate((1, 3, 4, 4)):  # the work of a, that of z, another, twice
                path, about = tmp/f"mosa_{i}.npz", dict(kind="mosa", split="train", player="yp", piece=f"p{i}", take="t")  # p2 and p3 are one work
                np.savez(path, rows=np.array([[*v, 64] for v in rows(seed)], float), about=json.dumps(about))
                entries[path.name] = motion_model.entry([], None, path, about)
            motion_model.seal(tmp, entries)
            (tmp/"works.json").write_text(json.dumps(works))
            options = types.SimpleNamespace(pianovam=None, labels=None, sky=None, mosa=True, kind="split", works=tmp/"works.json")
            with unittest.mock.patch.object(joint_model, "load", lambda *a: {k: stored[k] for k in a[2] if a[2][k]["train"]}):
                data, about = joint_model.mosa(tmp, options, works)
            self.assertEqual(set(data), {"mosa_0", "mosa_2", "mosa_3"})
            self.assertEqual({about[k]["work"] for k in ("mosa_2", "mosa_3")}, {"mosa p2"})
            self.assertEqual({r[4] for r in data["mosa_2"]}, {-1})
            self.assertEqual([joint_model.apart(about, i) for i in range(4)], [["mosa p0"], ["mosa p2"], [], []])
            for held, number, count in (("a", 2, 1 + 2), ("b", 2, 1 + 3), ("b", 1, 1 + 1)):
                with unittest.mock.patch.object(joint_model, "split_fold", return_value=({}, 0)) as fold:
                    with contextlib.redirect_stdout(io.StringIO()):
                        joint_model.run_fold((dict(a=stored["a"], b=stored["b"]), [held], number, options, data, about))
                self.assertEqual(len(fold.call_args[0][0]), count)

    def test_what_a_fold_learns_beside_the_works_file(self):
        def rows(seed):
            tune = np.random.default_rng(seed).integers(65, 85, 60)
            return [(i*.5, i*.5 + .4, int(p), 0, 1) for i, p in enumerate(tune)]
        data, works = dict(a=rows(1)), dict(a=dict(work="a"))
        more = dict(sky_0=rows(2), sky_1=rows(3), mosa_0=rows(1), mosa_1=rows(4), mosa_2=rows(5))
        about = {k: dict(work=w) for k, w in zip(more, ("a", "other", "mosa p0", "mosa p1", "mosa p2"))}
        # Its work is held, or its melody is, or its MOSA piece is kept for this fold.
        self.assertEqual(set(joint_model.beside(data, works, ["a"], 1, more, about)), {"sky_1", "mosa_2"})

    def test_scoring_changes_no_file_and_names_the_cache(self):
        rows = np.array([[*r, 64] for r in piece(30)], float)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp/"cache").mkdir()
            sky_cache(tmp/"cache", rows)
            here = motion_model.digest(motion_model.manifest(tmp/"cache"))
            model = motion_model.Motion(160, 16)
            for name, cache in (("motion.pt", here), ("motion.trunk", "another"), ("old.pt", None)):
                torch.save(dict(model=model.state_dict(), state=160, width=16, cache=cache,
                                trunk=joint_model.Joint().state_dict()), tmp/name)
            before = {p: p.read_bytes() for p in tmp.rglob("*") if p.is_file()}
            for name, same in (("motion.pt", True), ("motion.trunk", False), ("old.pt", None)):
                options = types.SimpleNamespace(cache=tmp/"cache", model=tmp/name, device="cpu", jobs=1,
                                                limits=None, split=["watch"])
                with contextlib.redirect_stdout(io.StringIO()) as printed:
                    motion_model.score(options)
                about, *results = map(json.loads, printed.getvalue().splitlines())
                self.assertEqual((about["cache"], about["same_cache"], len(results)), (here, same, 2))
                with unittest.mock.patch.object(motion_model, "errors", side_effect=RuntimeError):
                    with self.assertRaises(RuntimeError), contextlib.redirect_stdout(io.StringIO()):
                        motion_model.score(options)
            self.assertEqual({p: p.read_bytes() for p in tmp.rglob("*") if p.is_file()}, before)

    def test_the_best_step_is_kept_not_the_last(self):
        rows = np.array([[*r, 64] for r in piece(30)], float)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            torch.save(joint_model.Joint().state_dict(), tmp/"trunk.pt")
            (tmp/"cache").mkdir()
            sky_cache(tmp/"cache", rows)
            options = types.SimpleNamespace(
                seed=0, device="cpu", cache=tmp/"cache", trunk=tmp/"trunk.pt", out=tmp/"out.pt", jobs=1,
                kinds=["sky"], width=16, rate=1e-3, steps=3, every=1)
            for change, reason in ((dict(watch_pieces=["mozart_k545_1"]), "0 recordings for training"),
                                   (dict(watch_players=[99]), "players")):
                with self.assertRaisesRegex(ValueError, reason):
                    motion_model.fit(types.SimpleNamespace(**vars(options) | change))
            for values, step in (((40, 30, 35), 2), ((40, 41, 42), 1), ((None, 5, None), 2), ((30.004, 30.001, 30.003), 2)):
                found = [dict(hand=dict(mm=v)) for v in values]
                with unittest.mock.patch.object(motion_model, "errors", side_effect=found):
                    motion_model.fit(options)
                saved = torch.load(tmp/"out.pt", weights_only=True)
                self.assertEqual((saved["step"], saved["chosen"]), (step, saved["groups"][0]["mm"]))
                self.assertEqual(saved["groups"][0]["recordings"], ["watch"])

    def test_more_players_and_pieces_are_watched_and_not_learned(self):
        data = [(str(i), dict(kind=k, player=p, piece=n), []) for i, (k, p, n) in enumerate((
            ("sky", "sky1", "a"), ("sky", "sky2", "a"), ("sky", "sky2", "b"), ("elise", "sky2", "b"),
            ("sky", "sky1", "c")))]
        rest, held = motion_model.held_to_watch(data, [2], ["c"])
        self.assertEqual([[v[0] for v in s] for s in (rest, held)], [["0", "3"], ["1", "2", "4"]])
        watch = held + [("w", dict(player="sky13", piece="a"), [])]
        self.assertEqual([[v[0] for v in s] for s in motion_model.parts(watch, [2])], [["1", "2", "w"], ["4"]])
        self.assertEqual(len(motion_model.parts(held[:2], [2])), 1)
        with self.assertRaisesRegex(ValueError, "players"):
            motion_model.held_to_watch(data, [9], [])
        with self.assertRaisesRegex(ValueError, "pieces"):
            motion_model.held_to_watch(data, [], ["z"])

    def test_broken_printed_scores_are_refused(self):
        rows, size = np.array([[0, 1, 60, 0, -1], [1, 2, 40, 1, 3]], "f4"), np.array([2])
        joint_model.check_scores(rows, size, "x")
        broken = [(rows, np.array([1])), (rows, np.array([2, 0])), (rows, np.array([2.])), (rows[:, :4], size)]
        for column, value in ((0, np.nan), (1, 0), (2, 60.5), (2, 200), (3, 2), (4, 2.5), (4, 6)):
            bad = rows.copy()
            bad[0, column] = value
            broken.append((bad, size))
        for bad in broken:
            with self.assertRaisesRegex(ValueError, "does not hold scores"):
                joint_model.check_scores(*bad, "x")

    def test_only_reading_is_rounded(self):
        found = dict(hand=dict(mm=30.0014, mm_per_s=None, spread=.12345, seen=7), outside=.123456)
        self.assertEqual(motion_model.rounded(found),
                         dict(hand=dict(mm=30.0, mm_per_s=None, spread=.123, seen=7), outside=.1235))

    def test_fit_and_restore(self):
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            torch.save(joint_model.Joint().state_dict(), tmp/"trunk.pt")
            (tmp/"cache").mkdir()
            rows = np.array([[*r, 64] for r in piece(30)], float)
            sky_cache(tmp/"cache", rows)
            options = types.SimpleNamespace(
                seed=0, device="cpu", cache=tmp/"cache", trunk=tmp/"trunk.pt", out=tmp/"out.pt", jobs=1,
                kinds=["sky"], width=16, rate=1e-3, steps=2, every=2)
            motion_model.fit(options)
            model, trunk, trained = motion_model.restore(tmp/"out.pt", "cpu")
            self.assertEqual(trained, motion_model.digest(motion_model.manifest(tmp/"cache")))
            self.assertIn("hand.weight", trunk)
            data = motion_model.gather(tmp/"cache", tmp/"trunk.pt", ("watch",), jobs=1)
            found = motion_model.errors(model, data, "cpu")
            self.assertEqual(set(found), set(motion_model.GROUPS))
            self.assertEqual(found["hand"]["seen"], 200*42)
            # What was never observed has no error, not one of 0 mm.
            data[0][2][0][4][:, 42:45] = np.nan
            found = motion_model.errors(model, data, "cpu")
            self.assertEqual(found["head"], dict(mm=None, mm_per_s=None, spread=None, seen=0))
            self.assertGreater(found["body"]["mm"], 0)
            data[0][2][0][4][:] = np.nan
            self.assertTrue(all(v["mm"] is None for v in motion_model.errors(model, data, "cpu").values()))


if __name__ == "__main__":
    unittest.main()
