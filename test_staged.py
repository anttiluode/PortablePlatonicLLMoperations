import json,tempfile,unittest
from pathlib import Path
import numpy as np
from gated_math import fit_keys,coefficients,program_rows,predict_new
from replicate import main,parse,summarize
from compile_gated import gate_manifest,GateRefusal,describe_manifest
from contrast_duel import file_hash
from contextlib import redirect_stdout
from io import StringIO

class StagedTests(unittest.TestCase):
    def test_exact_two_unit_program(self):
        # x coordinates directly encode g and s, third coordinate arbitrary.
        keys=np.array([[1.,0.,0.],[0.,1.,0.]])
        m=np.array([.5,2.,3.]);d=np.array([.2,-1.,.5])
        x=np.array([[1.,1.,9.],[1.,-1.,-2.],[0.,0.,23.],[0.,1.,1.]])
        rows=program_rows(keys,m,d,alpha=1.5)
        np.testing.assert_allclose(predict_new(x,rows),np.stack([m+d,m-d,m*0,m*0]),atol=1e-6)
        np.testing.assert_allclose(predict_new(x,rows),coefficients(x,keys,1.5)@np.stack([m,d]),atol=1e-6)
    def test_gate_fit(self):
        rng=np.random.default_rng(42)
        y=np.concatenate([np.tile([1.,1.],(16,1)),np.tile([1.,-1.],(16,1)),np.zeros((128,2))])
        x=np.concatenate([y,rng.normal(size=(len(y),4))],axis=1)
        k=fit_keys(x,y,.0001)
        np.testing.assert_allclose(x@k.T,y,atol=.002)
    def test_gate_counts_failure(self):
        entries=[{"seed":0,"status":"complete","clean":True,"all_flags":True,"selectivity_gain":1.},
                 {"seed":1,"status":"native_gate_failed"},{"seed":2,"status":"native_gate_failed"},
                 {"seed":3,"status":"interrupted"},{"seed":4,"status":"pending"}]
        r=summarize(entries,[0,1,2,3,4],False)
        self.assertFalse(r["can_attempt_compiler"])
        self.assertEqual(r["new_clean"],0)
    def test_native_only_does_not_depend_on_foreign_results(self):
        # Mock receipts test control flow only, not a real model or native competence.
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);run=root/"duel";run.mkdir();contrast=run/"contrast";contrast.mkdir()
            (run/"report.json").write_text("{}")
            (contrast/"contrast_report.json").write_text(json.dumps({"diagnostic":{"flags":{"mock":True}},"synthetic":False,"status":"complete"}))
            (contrast/"contrast_trials.json").write_text("{}")
            (contrast/"native_library.npz").write_bytes(b"mock receipt")
            pilot={"seed":0,"status":"complete","clean":True,"all_flags":True,"selectivity_gain":.7,
                   "duel_path":str(run),"contrast_path":str(contrast),
                   "duel_report_sha256":file_hash(run/"report.json"),
                   "contrast_report_sha256":file_hash(contrast/"contrast_report.json"),
                   "contrast_trials_sha256":file_hash(contrast/"contrast_trials.json"),
                   "native_library_sha256":file_hash(contrast/"native_library.npz")}
            entries=[pilot]+[{"seed":s,"status":"native_gate_failed","gates":["test reason"]} for s in range(1,5)]
            path=root/"replication.json"
            config={"seeds":[0,1,2,3,4],"toy":False,"random_draws":3,"rank":256,"fit_anchors":16384,"held_anchors":4096}
            path.write_text(json.dumps({"config":config,"entries":entries}))
            with self.assertRaises(GateRefusal):gate_manifest(path)
            self.assertEqual(gate_manifest(path,native_only=True)[1],pilot)
            with redirect_stdout(StringIO()) as buf:summary=describe_manifest(path)
            self.assertFalse(summary["can_attempt_compiler"])
            self.assertIn("test reason",buf.getvalue())
            (contrast/"native_library.npz").write_bytes(b"changed")
            with self.assertRaises(ValueError):gate_manifest(path,native_only=True)
    def test_synthetic_replication_and_compiler_refusal(self):
        with tempfile.TemporaryDirectory() as d:
            path=main(parse(["--toy","--out",d,"--seeds","0","1","--rank","16","--fit-anchors","512","--held-anchors","128","--random-draws","1"]))
            r=json.loads(path.read_text())
            self.assertEqual(r["summary"]["planned"],2)
            self.assertEqual(r["summary"]["completed"],2)
            self.assertFalse(r["summary"]["can_attempt_compiler"])
            with self.assertRaises(ValueError):gate_manifest(path)
            with self.assertRaises(ValueError):gate_manifest(path,native_only=True)
if __name__=="__main__":unittest.main()
