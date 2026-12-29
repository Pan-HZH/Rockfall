"""离线回归测试，无需模型、显卡或训练集。"""
import csv
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from mono_track import FIELDS, batches, infer_batch, observations, sha256
from motion import FrameClock, TrackHistory, speed_px_s
from training.make_far_labels import check_source, earliest
from training.merge_bvn_aug import export, poly_to_box, scan


class MotionTests(unittest.TestCase):
    def test_clock_fallback_and_recovery(self):
        clock = FrameClock(10)
        times = [clock.advance(ms) for ms in (0, 100, 100, -1, float("nan"), 550)]
        np.testing.assert_allclose(times, [0, .1, .2, .3, .4, .55])
        self.assertEqual(clock.fallbacks, 3)
        with self.assertRaises(ValueError):
            FrameClock(0)

    def test_nonuniform_times(self):
        history = [(t, 3*t, 4*t) for t in (0, .01, .1, .15, .25)]
        self.assertEqual(speed_px_s(history[:-1]), "")
        self.assertEqual(speed_px_s(history), 5.0)
        self.assertEqual(speed_px_s([(0, 1, 2)] * 6), "")

    def test_gap_prevents_spurious_velocity(self):
        segments = []
        history = TrackHistory(30, segments.append)
        for i in (0, 1, 3, 4, 5):
            history.expire(i / 30)
            speed, _ = history.record(7, i, i / 30, i, 5, .5)
        self.assertEqual(speed, 30.0)
        history.expire(1)
        speed, trail = history.record(7, 30, 1, 200, 4, .5)
        self.assertEqual((speed, len(trail)), ("", 1))
        history.expire()
        self.assertEqual(len(segments), 2)
        self.assertEqual(segments[0][:5], (7, 0, 5, 5, 1))
        self.assertIsNone(segments[1][-1])

    def test_low_fps_speed_independent_of_drawing(self):
        history = TrackHistory(2, lambda _: None)
        for i in range(6):
            history.expire(i / 2)
            speed, trail = history.record(1, i, i / 2, 2*i, 0, .8)
        self.assertEqual((speed, len(trail)), (4, 3))

    def test_batches_including_last_partial_batch(self):
        self.assertEqual(list(batches(iter(range(5)), 2)), [[0, 1], [2, 3], [4]])
        self.assertEqual(list(batches(iter([]), 8)), [])

    def test_person_filter_alignment_with_empty_frames(self):
        box = SimpleNamespace(id=np.array([7]), xyxy=np.array([[4, 4, 8, 8]]),
                              conf=np.array([.4]))
        box.cpu = lambda: box
        model = SimpleNamespace(track=lambda frames, **kw: [
            SimpleNamespace(boxes=b) for b in [box, None, box]])
        def predict(frames, **kw):
            self.assertEqual(frames, [10, 12])
            return [SimpleNamespace(boxes=SimpleNamespace(xyxy=SimpleNamespace(
                cpu=lambda v=v: np.asarray(v)))) for v in ([], [[1, 2, 10, 10]])]
        args = SimpleNamespace(conf=.15, device="cpu", fp16=False)
        results = infer_batch(model, SimpleNamespace(predict=predict), [10, 11, 12], args)
        counts = Counter()
        rows = [list(observations(boxes, persons, counts)) for boxes, persons in results]
        self.assertEqual(list(map(len, rows)), [1, 0, 0])
        self.assertEqual(counts["person_filtered"], 1)


class DataTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def sample(self, split, stem, content, label):
        folder = self.root / split
        for sub in ("images", "labels"):
            (folder / sub).mkdir(parents=True, exist_ok=True)
        (folder / "images" / f"{stem}.jpg").write_bytes(content)
        if label is not None:
            (folder / "labels" / f"{stem}.txt").write_text(label, encoding="utf-8")

    def test_polygons_clipping_and_invalid_labels(self):
        self.assertEqual(poly_to_box("0 -1 0 1 0 1 1 0 1"), poly_to_box("0 .5 .5 1 1"))
        for row in ("0 .5 .5 0 .2", "0 .5 nan 1 1", "1 .5 .5 1 1", "0 0 0 .1"):
            with self.subTest(row=row), self.assertRaises(ValueError):
                poly_to_box(row)

    def test_split_priority_and_label_conflict(self):
        self.sample("train", "a", b"duplicate", "0 .1 .1 .1 .1")
        self.sample("valid", "b", b"duplicate", "0 .5 .5 .2 .2")
        self.sample("train", "c", b"background", "")
        samples, issues = scan([self.root])
        self.assertEqual(issues[0][0], "同图标注冲突")
        out = self.root / "out"
        self.assertEqual(export(samples, issues, out), {"train": 1, "val": 1})
        self.assertEqual(next((out/"train"/"labels").glob("*.txt")).read_bytes(), b"")
        self.assertEqual(next((out/"val"/"images").glob("*.jpg")).read_bytes(), b"duplicate")
        with self.assertRaises(FileExistsError):
            export(samples, issues, out)

    def test_missing_label_does_not_hide_valid_copy(self):
        self.sample("train", "a", b"pixels", None)
        self.sample("train", "b", b"pixels", "0 .5 .5 .2 .2")
        self.sample("test", "a", b"protected", None)
        self.sample("train", "c", b"protected", "")
        samples, issues = scan([self.root])
        self.assertEqual([s.image.name for s in samples.values()], ["b.jpg"])
        self.assertEqual(len(issues), 3)
        out = self.root / "audit"
        export(samples, issues, out, audit_only=True)
        self.assertEqual({f.name for f in out.iterdir()}, {"issues.csv", "manifest.csv"})

    def test_source_check(self):
        video, tracks = self.root / "input.mp4", self.root / "tracks.csv"
        video.write_bytes(b"video")
        tracks.write_bytes(b"tracks")
        record = {"video_sha256": sha256(video), "tracks_sha256": sha256(tracks)}
        (self.root/"run.json").write_text(json.dumps(record), encoding="utf-8")
        check_source(video, tracks)
        video.write_bytes(b"other")
        with self.assertRaises(ValueError):
            check_source(video, tracks)
        video.write_bytes(b"video")
        tracks.write_bytes(b"different")
        with self.assertRaises(ValueError):
            check_source(video, tracks)

    def test_first_six_sorted_and_unique(self):
        tracks = self.root / "tracks.csv"
        with tracks.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.writer(stream)
            writer.writerow(FIELDS)
            for tid, indices in ((7, range(10, 2, -1)), (9, [2, 3, 3, 5, 6, 7])):
                for i in indices:
                    writer.writerow((i, i/30, tid, 2, 2, 4, 4, .7, 3, 3, ""))
        np.testing.assert_array_equal(earliest(tracks, 7)[0], np.arange(3, 9))
        with self.assertRaises(ValueError):
            earliest(tracks, 9)


if __name__ == "__main__":
    unittest.main()
