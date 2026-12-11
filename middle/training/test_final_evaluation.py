"""CPU tests for correct task assembly and honest validation-only routing analysis."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from torch import nn
from . import final_evaluation as e


def sample(index, correct, confidence, split='val'):
    row = dict(image_path=f'image{index}.png',origin='original',group_id=f'g{index}',split=split,stage='')
    for task,classes in e.CLASSES.items():
        row.update({task+'_true':classes[index%2],task+'_predicted':classes[index%2 if correct else (index+1)%2],
                    task+'_confidence':confidence,task+'_valid':'1'})
    return row


class EvaluationTests(unittest.TestCase):
    def test_independent_merge_preserves_real_task_targets(self):
        w,r=sample(0,True,.9),sample(0,False,.7)
        w.update(residual_true='',residual_valid='0')
        r.update(waste_true='',waste_valid='0')
        merged=e.merge_independent([w],[r])[0]
        self.assertEqual(merged['waste_valid'],'1')
        self.assertEqual(merged['residual_valid'],'1')
        self.assertEqual(merged['waste_predicted'],w['waste_predicted'])
        self.assertEqual(merged['residual_predicted'],r['residual_predicted'])
        with self.assertRaises(ValueError):e.merge_independent([w],[dict(r,image_path='other.png')])

    def test_hindsight_rescue_is_not_real_switch_improvement(self):
        primary=[sample(0,False,.9),sample(1,True,.5)]
        secondary=[sample(0,True,.8),sample(1,False,.8)]
        result,rows=e.pair_analysis(primary,secondary,.6)
        for task in e.TASKS:
            s=result['tasks'][task]
            self.assertEqual(s['potential_rescues'],1)
            self.assertEqual(s['potential_harms'],1)
            self.assertEqual(s['fixed_threshold_calls'],1)
            self.assertEqual(s['fixed_threshold_rescues'],0)
            self.assertEqual(s['fixed_threshold_harms'],1)
            self.assertEqual(result['fixed_switch_metrics'][task]['accuracy'],0)
            self.assertIsNone(result['fixed_switch_metrics'][task]['loss'])

    def test_unknown_residual_does_not_enter_metrics(self):
        rows=[sample(0,True,.9),sample(1,False,.9)]
        rows[1].update(residual_valid='0',residual_true='')
        result,_=e.pair_analysis(rows,copy.deepcopy(rows),.6)
        self.assertEqual(result['tasks']['waste']['n'],2)
        self.assertEqual(result['tasks']['residual']['n'],1)
        self.assertEqual(result['fixed_switch_metrics']['residual']['accuracy'],1.)

    def test_selection_prefers_real_validation_score_then_potential(self):
        a=dict(fixed_switch_macro_f1_mean=.9,mean_potential_rescue_fraction=.2)
        b=dict(fixed_switch_macro_f1_mean=.8,mean_potential_rescue_fraction=1.)
        self.assertEqual(e.choose_secondary(dict(joint=a,independent=b)),'joint')
        self.assertEqual(e.choose_secondary(dict(joint=a,independent=a)),'joint')

    def test_true_independent_forward_uses_both_networks(self):
        class Fake(nn.Module):
            def __init__(self,a,b):super().__init__();self.a=a;self.b=b
            def forward(self,x):return x*0+self.a,x*0+self.b
        a,b=e.IndependentPair(Fake(1,99),Fake(77,2))(torch.ones(2,4))
        torch.testing.assert_close(a,torch.ones(2,4))
        torch.testing.assert_close(b,torch.ones(2,4)*2)

    def test_alignment_rejects_mask_and_split_drift(self):
        rows=[sample(0,True,.9)]
        manifest=[dict(image_path='image0.png',origin='original',group_id='g0',split='val',
                       waste_target='0',residual_target='0')]
        e.validate_predictions(rows,manifest,'val')
        with self.assertRaises(ValueError):e.validate_predictions([dict(rows[0],residual_valid='0')],manifest,'val')
        with self.assertRaises(ValueError):e.validate_predictions(rows,manifest,'test')
        with self.assertRaises(ValueError):e.index_rows(rows+rows)

    def test_existing_test_output_prevents_repeat_before_data_access(self):
        with tempfile.TemporaryDirectory() as temp:
            (Path(temp)/'final_test').mkdir()
            with patch.object(e.d,'verify') as verify:
                with self.assertRaises(RuntimeError):e.run(temp,'unused','cpu')
                verify.assert_not_called()


if __name__=='__main__':unittest.main()
