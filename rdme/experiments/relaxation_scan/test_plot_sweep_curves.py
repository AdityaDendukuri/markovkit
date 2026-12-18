#!/usr/bin/env python3
"""Check that curve panels use the correct physical configurations and repeats."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec=importlib.util.spec_from_file_location('curve_plotter',Path(__file__).with_name('plot_sweep_curves.py'))
plotter=importlib.util.module_from_spec(spec);spec.loader.exec_module(plotter)


class CurveDataTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)

    def row(self, ident, solve_s, converged=True, phase='unit_grid', weight=1):
        return dict(id=ident,voxels=16,cap=10,states=5311735,pre_sweeps=0,post_sweeps=2,sweeps=None,
                    cycles=1,omega=weight,phase=phase,metric_kind='l1_residual_bound' if phase!='probe' else 'weighted_random_error',
                    timing_isolated=phase!='probe',converged=converged,iterations=20,solve_s=solve_s,
                    error_bound=5e-10 if converged else 1e-3,l1_difference=0,agreement_bound=1e-9,
                    history=[[0,1,0],[20,5e-10 if converged else 1e-3,solve_s]])

    def write(self, rows, ids=None, converged=True):
        (self.root/'records.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows))
        if ids is not None:
            (self.root/'grid.json').write_text(json.dumps([dict(voxels=16,cap=10,pre_sweeps=0,post_sweeps=2,
                                                             cycle='V',converged=converged,timing_ids=ids)]))

    def test_selects_actual_middle_repeat_without_averaging_histories(self):
        self.write([self.row('slow',9),self.row('fast',1),self.row('middle',4)],['slow','fast','middle'])
        curves,grid=plotter.load_curves(self.root)
        self.assertTrue(grid);self.assertEqual(curves[0]['representative']['id'],'middle')
        self.assertEqual(curves[0]['representative']['history'][-1][2],4)
        self.assertEqual(curves[0]['repeats'],3)

    def test_failed_configuration_shows_failed_history(self):
        self.write([self.row('good',1),self.row('failed',3,False)],['good','failed'],False)
        curves,_=plotter.load_curves(self.root)
        self.assertFalse(curves[0]['converged'])
        self.assertEqual(curves[0]['representative']['id'],'failed')

    def test_rejects_screening_and_tuned_weight_in_unit_grid(self):
        for row in [self.row('bad',1,phase='probe'),self.row('bad',1,weight=1.2)]:
            self.write([row],['bad'])
            with self.assertRaisesRegex(ValueError,'unit-weight physical solves'):
                plotter.load_curves(self.root)

    def test_previous_symmetric_records_work_without_grid_json(self):
        rows=[self.row('physical',1),self.row('probe',.1,phase='probe'),self.row('tuned',.8,weight=1.2)]
        for row in rows:
            row.pop('pre_sweeps');row.pop('post_sweeps');row['sweeps']=2
        self.write(rows)
        curves,grid=plotter.load_curves(self.root)
        self.assertFalse(grid);self.assertEqual(len(curves),1)
        self.assertEqual((curves[0]['pre'],curves[0]['post']),(2,2))
        self.assertEqual(curves[0]['representative']['id'],'physical')


if __name__=='__main__':
    unittest.main()
