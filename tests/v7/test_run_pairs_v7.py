import argparse
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from run_pairs import arms,gate_env,parse

class Tests(unittest.TestCase):
    def test_pairs(self):
        with tempfile.TemporaryDirectory() as td:
            paths = {k:str(Path(td)/k) for k in ('v6','v7','hot760','hot1400')}
            for p in paths.values(): Path(p).touch()
            a=argparse.Namespace(**paths,short_max_tokens=4096,gdn_post=False,gdn_state=False,iq_prefetch=0)
            short,long=[arms(a,k) for k in ('2k','125000')]
            self.assertEqual(short['v7'],long['v7'])
            self.assertEqual(short['accepted'][0],long['accepted'][0])
            self.assertEqual(short['accepted'][1]['QF_FIXED_HOT_MIB'],'768')
            self.assertEqual(long['accepted'][1]['QF_FIXED_HOT_MIB'],'1400')
            env=short['v7'][1]
            self.assertEqual(env['QF_FIXED_HOT_MIB'],'768')
            self.assertEqual(env['QF_FIXED_HOT_LONG_MIB'],'1400')
            self.assertEqual(env['QF_FIXED_HOT_LONG_RESERVE_MIB'],'850')
            self.assertEqual(env['QF_FIXED_HOT_REQUEST_SWITCH'],'1')
            self.assertNotIn('QF_FIXED_HOT_RESERVE_MIB',env)
            self.assertNotIn('QF_FIXED_HOT_SHORT_PLAN',env)
            self.assertEqual(env['QF_CPU_MMID_NO_PREP_BARRIER'],'0')
            self.assertEqual(gate_env(a)['QF_FIXED_HOT_PLAN'],paths['hot1400'])
            self.assertEqual(gate_env(a,'2k')['QF_FIXED_HOT_PLAN'],paths['hot760'])
            self.assertNotIn('QF_FIXED_HOT_REQUEST_SWITCH',gate_env(a))
            self.assertEqual(gate_env(a)['QF_FIXED_HOT_RESERVE_MIB'],'850')
    def test_stats(self):
        result=parse("2K pp_n=1400 pp=227.3 gen_n=512 gen=42.40 ttft=6.2s draft=None/None win_min=38.4 err=None\n"
                     "whole run: max VRAM 4778 MB, max shared GPU 0 MB","2k")
        self.assertEqual(result["tps"],42.4)
        self.assertEqual(result["win_min_tps"],38.4)
if __name__=='__main__':
    unittest.main()
