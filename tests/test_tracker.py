"""检测融合和跨编号接续的离线测试。"""
import unittest
from collections import Counter

from rock_tracker import StableIDs, fuse, on_person


def square(x, y=50, size=20, score=.7):
    r = size / 2
    return [x-r, y-r, x+r, y+r, score]


class FusionTests(unittest.TestCase):
    def test_extra_only_for_small_targets(self):
        out = fuse([], [square(30), square(180, size=90)], [], (480, 640), Counter())
        self.assertEqual(out, [square(30)])

    def test_two_scales_one_box(self):
        stats = Counter()
        out = fuse([square(50)], [square(51, score=.8)], [], (480, 640), stats)
        self.assertEqual(out, [square(51, score=.8)])
        self.assertEqual(stats["duplicates_removed"], 1)

    def test_keep_adjacent_rocks(self):
        out = fuse([square(50)], [square(63)], [], (480, 640), Counter())
        self.assertEqual(len(out), 2)

    def test_person_feet_and_separate_rock(self):
        person = [20, 10, 60, 160, .9]
        for y in (20, 70, 159, 166):
            self.assertTrue(on_person(square(42, y), person))
        self.assertFalse(on_person(square(86, 150), person))

    def test_crouched_person_boundary(self):
        self.assertFalse(on_person(square(66, 88, 36), [16, 20, 72, 90, .83]))

    def test_compact_rock_mistaken_for_person(self):
        self.assertFalse(on_person(square(30, score=.85), square(30, score=.55)))
        self.assertTrue(on_person(square(30, score=.4), square(30, score=.9)))


class AssociationTests(unittest.TestCase):
    def setUp(self):
        self.ids = StableIDs(30)
        for i in range(5):
            self.ids.assign(i, [(15, square(20+3*i))])

    def test_continue_after_gap_and_empty_frames(self):
        for i in range(5, 13):
            self.assertEqual(self.ids.assign(i, []), [])
        self.assertEqual(self.ids.assign(13, [(21, square(59))])[0], (1, 21, square(59), True))
        self.assertEqual(self.ids.assign(14, [(21, square(62))])[0][-1], False)

    def test_simultaneous_ids_cannot_share_one_label(self):
        obs = self.ids.assign(5, [(22, square(37)), (15, square(35))])
        self.assertEqual([t[0] for t in obs], [2, 1])

    def test_two_similarly_close_candidates_start_fresh(self):
        obs = self.ids.assign(6, [(23, square(37)), (24, square(39))])
        self.assertEqual({t[0] for t in obs}, {2, 3})

    def test_do_not_join_wrong_direction_or_size(self):
        obs = self.ids.assign(10, [(31, square(21)), (32, square(50, size=60))])
        self.assertTrue(all(t[0] != 1 for t in obs))

    def test_timeout_even_with_reused_raw_id(self):
        self.assertNotEqual(self.ids.assign(35, [(15, square(32))])[0][0], 1)

    def test_no_link_when_jitter_cannot_explain_displacement(self):
        ids = StableIDs(30)
        for i in range(10):
            ids.assign(i, [(9, square(50+i*.35))])
        # A nearly stopped stone and a new stone appearing alongside it.
        self.assertNotEqual(ids.assign(20, [(10, square(68))])[0][0], 1)

    def test_different_direction_after_occlusion(self):
        ids = StableIDs(30)
        for i in range(7):
            ids.assign(i, [(9, square(50+i))])
        self.assertNotEqual(ids.assign(15, [(10, square(58, 61))])[0][0], 1)

    def test_accelerating_stone_crosses_short_occlusion(self):
        ids = StableIDs(30)
        for i, x in enumerate([350, 359, 365, 369]):
            ids.assign([0, 2, 3, 4][i], [(1, square(x, size=22))])
        self.assertEqual(ids.assign(13, [(2, square(434, size=27))])[0][0], 1)

    def test_lone_detection_can_only_bridge_short_gaps(self):
        ids = StableIDs(30)
        ids.assign(0, [(3, square(34))])
        self.assertNotEqual(ids.assign(6, [(4, square(34))])[0][0], 1)

    def test_two_rocks_separate_after_merged_boxes(self):
        ids = StableIDs(30)
        for i in range(12):
            ids.assign(i, [(1, square(100)), (2, square(30+4*i))])
        for i in range(12, 21):
            ids.assign(i, [(1, square(100, size=33))])
        # ByteTrack gives the moving rock the resting rock's raw ID.
        result = ids.assign(21, [(1, square(118)), (3, square(100))])
        self.assertEqual([(t[0], t[1], t[-1]) for t in result], [(2, 1, True), (1, 3, True)])
        self.assertEqual([t[0] for t in ids.assign(22, [(1, square(120)), (3, square(100))])],
                         [2, 1])

    def test_stationary_rock_can_move_again_without_a_neighbor(self):
        ids = StableIDs(30)
        for i in range(10):
            ids.assign(i, [(1, square(100))])
        ids.assign(10, [(1, square(102, size=30))])
        self.assertEqual(ids.assign(11, [(1, square(120))])[0][0], 1)

    def test_tentative_box_only_used_after_confirmation(self):
        ids = StableIDs(30)
        seeds = {8: (0, 20, 50, 20, 20)}
        result = ids.assign(1, [(8, square(24))], seeds)
        self.assertEqual(result, [(1, 8, square(24), False)])
        ids.assign(2, [(8, square(28))])
        self.assertTrue(ids.assign(10, [(9, square(60))])[0][-1])

    def test_no_link_for_long_stationary_gap(self):
        ids = StableIDs(30)
        for i in range(5):
            ids.assign(i, [(1, square(20))])
        self.assertNotEqual(ids.assign(15, [(2, square(22))])[0][0], 1)


if __name__ == "__main__":
    unittest.main()
