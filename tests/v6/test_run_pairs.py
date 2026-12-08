import argparse
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'v6'))
sys.path.insert(1,str(Path(__file__).resolve().parents[2]))
from v6.run_pairs_v6 import arms,parse
from v6.compare_qsa import EXPECTED,load

def fixture(n,g=512,err='None'):
    return (f"06:01:02 test 122K rep1 cold pp_n={n} pp=365.0 gen_n={g} gen=37.95 "
            f"ttft=335.3s draft=None/None win_min=27.9 err={err}\n"
            "whole run: max VRAM 5388 MB, max shared GPU 0 MB")

class Tests(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse(fixture(122355),'125000')['headroom_mib'],755)
        self.assertEqual(parse(fixture(1400),'2k')['win_min_tps'],27.9)
        for x in (fixture(122355,64),fixture(122355,err='E'),fixture(1400),
                  fixture(122355)+'\nCUDA error',fixture(122355)+'\n'+fixture(122355)):
            with self.assertRaises(ValueError):
                parse(x,'125000')
    def test_arms(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            names=['v4','v5','v6','hot760','hot1400']
            paths={k: str(root/k) for k in names}
            for f in paths.values(): Path(f).touch()
            args=argparse.Namespace(**paths,short_max_tokens=4096,gdn_post=False)
            a,b=(arms(args,k) for k in ('2k','125000'))
            self.assertEqual(a['v6'],b['v6'])
            self.assertEqual(a['accepted'][0],paths['v4'])
            self.assertEqual(b['accepted'][0],paths['v5'])
            self.assertEqual(a['v6'][1]['QF_CPU_IQ3S_PAIR'],'1')
            self.assertEqual(a['v6'][1]['QF_V5_GDN_POST'],'0')
    def test_qsa_stdout(self):
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)/'probe.txt'
            rows=''.join(f'pool_type={t} pools={n} score_hash=0000000000000000 topk=PASS cutoff_ties=2 cpu_max_abs=0\n'
                         for t,n in sorted(EXPECTED))
            out.write_text(rows,encoding='utf-16')
            self.assertEqual(set(load(out)),EXPECTED)
            out.write_text(rows.replace('topk=PASS','topk=FAIL',1),encoding='utf-8')
            with self.assertRaises(ValueError): load(out)
if __name__=='__main__':
    unittest.main()
