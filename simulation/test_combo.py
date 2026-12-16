from pathlib import Path
import csv
import tempfile
import unittest

import mujoco as mj
import numpy as np
from edge import EdgeTrial, frozen_weights
from scenarios import COMBOS
from sensors import model,HEIGHT,WIDTH
from sensor_calibration import HEADER,PATTERN,fit


class CombinedTests(unittest.TestCase):
    def test_sensor_fit(self):
        self.assertIsNotNone(PATTERN.search('colour=2 pixel_x=10 pixel_y=100 range_mm=95'))
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'sample.csv'
            with p.open('w',newline='') as f:
                out=csv.writer(f)
                out.writerow(HEADER)
                for a,b in [(x,y) for x in (100,125,150) for y in (-30,0,30)]+[(110,12),(145,-20)]:
                    out.writerow(['camera','fit' if a%25==0 else 'check',a,b,1,a*2-20,2*b+100,0,1])
                for x in (80,120,160,200,110,150):
                    out.writerow(['range','fit' if x%40==0 else 'check',x,0,0,0,0,x+7,1])
            report=fit(p)
            for item in report.values():
                self.assertLess(item['max_error_mm'],.001)

    def test_combo_coverage(self):
        self.assertEqual(len(set(COMBOS)),16)
        self.assertTrue(all(len(x.split('+'))>=2 for x in COMBOS))

    def test_recovery(self):
        m=model()
        with mj.Renderer(m,HEIGHT,WIDTH) as eye:
            for seed,case in [(1585617,'fallen'),(1319417,'fallen'),(84000,'fallen+miss')]:
                with self.subTest(seed=seed):
                    t=EdgeTrial(m,eye,seed,case)
                    self.assertEqual(t.run(frozen_weights()),'pass')
                    self.assertTrue(set(case.split('+')).issubset(t.injected))
                    if seed==1585617:
                        self.assertGreater(t.pulls,0)
                    if 'miss' in case:
                        self.assertEqual(t.retries,1)
