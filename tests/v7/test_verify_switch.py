from pathlib import Path
import sys
import argparse
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from v7.verify_switch import run,origin

class Tests(unittest.TestCase):
    def test_requests(self):
        observed=[]
        def local(url,p):
            if url.endswith('/tokenize'): return {'tokens':list(range(120))}
            observed.append(len(p['prompt']))
            return {'tokens_evaluated':len(p['prompt']),'tokens':[1,2,3,4],'tokens_predicted':4,'content':'x'}
        report=run(origin('http://127.0.0.1:8080'),4096,20,local)
        self.assertEqual(observed,[64,4224,64])
        self.assertTrue(report['short_output_identical'])
    def test_remote_refused(self):
        for url in ('http://localhost.evil.com','http://example.com','http://127.0.0.1@test.x','http://127.0.0.1/else'):
            with self.assertRaises(argparse.ArgumentTypeError): origin(url)
if __name__=='__main__': unittest.main()
