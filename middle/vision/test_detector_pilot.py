"""Geometry and selection checks; detector availability is tested on real pilot images."""
import unittest
import tempfile
from pathlib import Path
from .detector_pilot import box_stats,pick_by_click,score_case,validate_inputs,prepare,DEFAULT_ROOT


class GeometryTests(unittest.TestCase):
    def test_exact_overlap_and_disjoint(self):
        self.assertEqual(box_stats([0,0,10,10],[0,0,10,10]),dict(iou=1.,reference_coverage=1.))
        self.assertEqual(box_stats([20,20,30,30],[0,0,10,10]),dict(iou=0.,reference_coverage=0.))

    def test_large_box_covers_target_but_is_not_good_localization(self):
        s=box_stats([0,0,100,100],[20,20,30,30])
        self.assertEqual(s['reference_coverage'],1.)
        self.assertAlmostEqual(s['iou'],.01)

    def test_click_does_not_choose_box_outside_point(self):
        boxes=[dict(xyxy=[0,0,10,10],score=.7,label='cup'),dict(xyxy=[20,20,30,30],score=.99,label='cup')]
        self.assertIs(pick_by_click(boxes,[5,5]),boxes[0])
        self.assertIsNone(pick_by_click(boxes,[15,15]))

    def test_oracle_hit_can_have_wrong_click_choice(self):
        boxes=[dict(xyxy=[0,0,10,10],score=.7,label='bottle'),dict(xyxy=[0,0,100,100],score=.9,label='person')]
        score=score_case(boxes,dict(box_xyxy=[0,0,10,10],click_xy=[5,5]))
        self.assertTrue(score['oracle_hit'])
        self.assertFalse(score['click_hit'])
        self.assertFalse(score['crop_diagnostic_pass'])

    def test_no_reference_is_not_counted_as_failure(self):
        score=score_case([],dict(box_xyxy=None,click_xy=None))
        self.assertFalse(score['reference_defined'])
        self.assertIsNone(score['oracle_hit'])

    def test_crop_coverage_separates_truncated_target(self):
        score=score_case([dict(xyxy=[0,0,8,10],score=.9,label='cup')],dict(box_xyxy=[0,0,10,10],click_xy=[5,5]))
        self.assertTrue(score['click_hit'])
        self.assertFalse(score['crop_diagnostic_pass'])

    def test_frozen_pilot_sources_still_match(self):
        protocol,samples,refs=validate_inputs(DEFAULT_ROOT)
        self.assertEqual(len(samples),30)
        self.assertEqual(sum(r['box_xyxy'] is not None for r in refs),29)
        self.assertTrue(all(s['split']=='train' and s['origin']=='original' for s in samples))

    def test_versioned_inputs_can_recreate_new_run_without_copying_images(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'pilot'
            prepare(root)
            self.assertEqual(len(list(root.glob('*.png'))),0)
            self.assertEqual(len(validate_inputs(root)[1]),30)
            with self.assertRaises(FileExistsError):prepare(root)


if __name__=='__main__':unittest.main()
