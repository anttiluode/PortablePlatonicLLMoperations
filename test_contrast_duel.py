import json,tempfile,unittest
from pathlib import Path
import numpy as np
from contrast_duel import (sharpen,components,rotate_like,cos,norm,geometry,alignment,
                           main,parse,load_run,rowspace)
from bridge import fit,delta
from duel import main as duel_main,parse as duel_parse

class ContrastTests(unittest.TestCase):
    def test_exact_angular_knob(self):
        pair={"capital":np.array([3.,1.,0.],np.float32),"largest":np.array([3.,-1.,0.],np.float32)}
        for b in (0.,1.,2.,4.,8.,float("inf")):
            p=sharpen(pair,b)
            for op in pair:self.assertAlmostEqual(norm(p[op]),norm(pair[op]),places=5)
        np.testing.assert_array_equal(sharpen(pair,1)["capital"],pair["capital"])
        self.assertAlmostEqual(cos(sharpen(pair,0)["capital"],sharpen(pair,0)["largest"]),1,places=5)
        self.assertAlmostEqual(cos(sharpen(pair,float("inf"))["capital"],sharpen(pair,float("inf"))["largest"]),-1,places=5)
        # Exact two-dimensional law: tan(theta) becomes beta*tan(theta).
        p=sharpen(pair,2)
        self.assertAlmostEqual(float(p["capital"][1]/p["capital"][0]),2/3,places=6)
    def test_angles_and_equal_norm(self):
        pair={"capital":np.array([3.,1.,.5],np.float32),"largest":np.array([2.,-3.,1.],np.float32)}
        for mode in ("angular","mixture"):
            p=sharpen(pair,4,mode);r=rotate_like(pair,p,np.random.default_rng(42))
            for op in pair:
                self.assertAlmostEqual(cos(pair[op],p[op]),cos(pair[op],r[op]),places=6)
                self.assertAlmostEqual(norm(p[op]),norm(r[op]),places=5)
            z=sharpen(pair,0,mode,equal_norm=True)
            np.testing.assert_allclose(z["capital"],z["largest"],rtol=1e-6)
    def test_geometry_and_null(self):
        A={"capital":np.array([2.,1.,0.],np.float32),"largest":np.array([2.,-1.,0.],np.float32)}
        W={"w":np.diag([1.,.1,0.]),"sx":np.ones(3),"sy":np.ones(3)}
        M={op:delta(W,v) for op,v in A.items()}
        g=geometry(A,M,W)
        self.assertAlmostEqual(g["raw_gain_contrast_over_common"],.1)
        self.assertAlmostEqual(alignment(M,M,30,1)["d"]["cosine"],1)
        frac=rowspace(W,A,1,1)
        self.assertLess(frac["d_standardized_squared_projection_fraction"],1e-4)
    def test_end_to_end_and_artifact_check(self):
        with tempfile.TemporaryDirectory() as d:
            run=duel_main(duel_parse(["--toy","--out",d,"--rank","16","--fit-anchors","512","--held-anchors","128"]))
            out=main(parse([str(run),"--random-draws","1","--null-draws","24"]))
            r=json.loads((out/"contrast_report.json").read_text())
            self.assertEqual(r["status"],"complete")
            self.assertTrue(all(x["pass"] for x in r["reproduction"].values()))
            self.assertEqual(r["diagnostic"]["interpretation"],"synthetic_not_evidence")
            self.assertGreater(r["results"]["test"]["beta_1"]["both"],.9)
            self.assertTrue((out/"contrast_trials.json").exists())
            self.assertTrue((out/"native_library.npz").exists())
            with np.load(run/"mapped_library.npz",allow_pickle=False) as lib:
                content={k:lib[k] for k in lib.files}
            content["capital"]*=.5
            np.savez(run/"mapped_library.npz",**content)
            with self.assertRaises(ValueError):load_run(run)
if __name__=="__main__":unittest.main()
