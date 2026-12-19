import json,tempfile,unittest
import numpy as np
from duel import main,parse,joint,icl
from duel_data import split,ROWS,OPS,SENSITIVE,blocked
from tasks import clean_lines

class DuelTests(unittest.TestCase):
    def test_splits(self):
        for seed in range(5):
            s=split(seed)
            names=[{r[0] for r in s[k]} for k in ("fit","val","test")]
            self.assertEqual(len(set.union(*names)),len(ROWS))
            self.assertTrue(all(not a&b for i,a in enumerate(names) for b in names[i+1:]))
            self.assertEqual([len(s[k]) for k in ("fit","val","test")],[8,7,9])
            self.assertTrue(all(a!=b for _,a,b in ROWS))
            self.assertTrue(all(len({r[0] for r in v if r[0] not in SENSITIVE})>=4 for v in s.values()))
    def test_same_queries(self):
        s=split(0)
        pa=icl(None,s["val"],s["fit"],OPS[0],123)
        pb=icl(None,s["val"],s["fit"],OPS[1],123)
        a=[x.split("Input: ")[1:] for x in pa];b=[x.split("Input: ")[1:] for x in pb]
        self.assertEqual([[p.split("\n")[0] for p in v] for v in a],[[p.split("\n")[0] for p in v] for v in b])
        self.assertTrue(all(x.endswith("Result:") for x in pa+pb))
    def test_joint(self):
        a=np.array([[4.,1.],[2.,1.],[0.,1.]])
        b=np.array([[1.,4.],[4.,1.],[0.,2.]])
        s=joint(a,b)
        self.assertAlmostEqual(s["both"],1/3)
        self.assertAlmostEqual(s["capital"],2/3)
        self.assertAlmostEqual(s["largest"],2/3)
        self.assertEqual(joint(a,a)["both"],0)
    def test_filter(self):
        self.assertEqual(clean_lines(["The skyline of Sydney shines","neutral prose unrelated to task","The city has streets here"],blocked()),["neutral prose unrelated to task"])
    def test_toy_and_saved_trials(self):
        with tempfile.TemporaryDirectory() as d:
            args=parse(["--toy","--out",d,"--rank","16","--fit-anchors","512","--held-anchors","128"])
            path=main(args)
            r=json.loads((path/"report.json").read_text())
            self.assertEqual(r["status"],"complete")
            self.assertTrue(r["source"]["validation"]["gate"])
            self.assertTrue(r["recipient"]["validation"]["gate"])
            self.assertGreater(r["results"]["mapped"]["both"],.9)
            self.assertEqual(r["results"]["wrong_raw"]["both"],0)
            self.assertEqual(r["results"]["common"]["both"],0)
            self.assertTrue(r["synthetic"])
            t=json.loads((path/"trials.json").read_text())
            self.assertEqual(len(t["mapped"]),9)
            self.assertTrue(all(x["crossover"] for x in t["mapped"]))
            with np.load(path/"mapped_library.npz",allow_pickle=False) as lib:
                self.assertEqual(set(lib.files),{"capital","largest","meta"})
                self.assertTrue(json.loads(str(lib["meta"]))["synthetic"])
    def test_failed_native_gate_stops(self):
        with tempfile.TemporaryDirectory() as d:
            args=parse(["--toy","--out",d,"--min-val","8","--rank","16","--fit-anchors","512","--held-anchors","128"])
            path=main(args)
            r=json.loads((path/"report.json").read_text())
            self.assertEqual(r["status"],"native_gate_failed")
            self.assertFalse((path/"mapped_library.npz").exists())

if __name__=="__main__":unittest.main()
