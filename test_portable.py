import tempfile,unittest,json
from pathlib import Path
import numpy as np
from bridge import fit,delta,quality,shuffled
from tasks import selection,skills,barred_words,clean_lines
from portable import main,parse

class Tests(unittest.TestCase):
    def test_map_delta_without_translation(self):
        rng=np.random.default_rng(42)
        x=rng.normal(size=(500,8)).astype(np.float32)
        q=np.linalg.qr(rng.normal(size=(8,8)))[0].astype(np.float32)
        y=x@q+10
        m=fit(x[:400],y[:400],8,.0001)
        self.assertGreater(quality(m,x[400:],y[400:]),.999)
        np.testing.assert_allclose(delta(m,x[0]-x[1]),(x[0]-x[1])@q,atol=.002)
    def test_split_collision(self):
        s,c=selection(0,24)
        for k in ("fit","val","test","demos"):
            self.assertEqual([x[0] for x in s["first"][k]],[x[0] for x in s["last"][k]])
        groups=[{w for x,_,_ in s["first"][k] for w in x.split(", ")} for k in ("fit","val","test")]
        groups.append({w for x,_,_ in c for w in x.split(", ")})
        for i,a in enumerate(groups):
            for b in groups[i+1:]:self.assertFalse(a&b)
        self.assertTrue(all(x.split(", ")[0]==y==x.split(", ")[-1] for x,y,_ in c))
    def test_filter(self):
        s,c=selection(0,12)
        self.assertEqual(clean_lines(["red is a word here","Neutral unrelated prose here","RED is said again now","Neutral unrelated prose here"],barred_words(s,c)),["Neutral unrelated prose here"])
    def test_family_splits(self):
        s,_=skills(1,["past","kind","opposite","young","capital","female"])
        for d in s.values():
            sets=[{r[2] for r in d[k]} for k in ("fit","val","test")]
            for i,a in enumerate(sets):
                for b in sets[i+1:]:self.assertFalse(a&b)
    def test_toy_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            args=parse(["--toy","--out",d,"--items","12","--rank","16","--fit-anchors","512","--held-anchors","128"])
            path=main(args)
            report=json.loads((path/"report.json").read_text())
            self.assertTrue(report["synthetic"])
            self.assertEqual(report["status"],"complete")
            self.assertGreater(report["map"]["early"]["quality_r2_standardized"],.8)
            self.assertGreater(report["results"]["paired_selection"]["mapped"]["both_forced_correct"],.8)
            self.assertLess(report["results"]["paired_selection"]["wrong_operation"]["both_forced_correct"],.2)
            self.assertTrue((path/"source_library.npz").exists())
            self.assertTrue((path/"mapped_library.npz").exists())
            self.assertIn("late_lexical_matched",report["results"]["first"]["arms"])
            self.assertIn("validated_lexical_subset",report["results"]["first"])
            self.assertTrue(any("SYNTHETIC" in s for s in report["gates"]))
if __name__=="__main__":unittest.main()
