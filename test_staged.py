import json,tempfile,unittest
from pathlib import Path
import numpy as np
from gated_math import fit_keys,coefficients,program_rows,predict_new,write_geometry,fit_product_up
from replicate import main,parse,summarize
from compile_gated import gate_manifest,GateRefusal,describe_manifest,cue_candidates,select_cue_candidate,sharpen_gate,decouple_up,replay_write,parse as compile_parse
from unittest.mock import patch
from contrast_duel import file_hash
from contextlib import redirect_stdout
from frozen_state_eval import STATES,load_frozen,evaluate as frozen_evaluate
from gated_math import silu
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
    def test_sharp_gate_gain_and_off_state(self):
        keys=np.array([[1.,0.],[0.,1.]])
        m=np.array([3.,1.]);d=np.array([2.,-1.])
        x=np.array([[1.,1.],[1.,-1.],[-1.,0.],[-1.,.4]])
        y=np.array([[1.,1.],[1.,-1.],[0.,0.],[0.,0.]])
        hard=np.array([False,False,True,True])
        a=8.;gain=1.1
        c=gain*coefficients(x,keys,a)
        rows=program_rows(keys,m,d,a,gain)
        np.testing.assert_allclose(predict_new(x,rows),c@np.stack([m,d]),atol=1e-6)
        geom=write_geometry(c,y,hard,m,d)
        self.assertAlmostEqual(geom["positive_relative_error_mean"],.1,places=6)
        self.assertLess(geom["hard_negative_max"],.001)
        direct=c@np.stack([m,d]);want=y[:2]@np.stack([m,d])
        self.assertAlmostEqual(geom["hard_negative_max"],np.linalg.norm(direct[2:],axis=1).max()/np.linalg.norm(want,axis=1).mean(),places=6)
    def test_sharp_gate_negative_fit_and_selection(self):
        y=np.array([[1.,1.],[1.,-1.],[0.,0.],[0.,0.]]*8)
        x=np.column_stack([y[:,0],y[:,1],1-y[:,0]])
        hard=np.array([False,False,True,False]*8)
        keys=fit_keys(x,y,.00001,hard=hard,off_target=-1.)
        np.testing.assert_allclose(x@keys.T,np.column_stack([2*y[:,0]-1,y[:,1]]),atol=.001)
        base=fit_keys(x,y,.00001)
        m=np.array([3.,2.,1.]);d=np.array([1.,-1.,2.])
        with redirect_stdout(StringIO()):k,a,g,r=sharpen_gate(x,y,hard,x,y,hard,base,1.,.00001,{"capital":m+d,"largest":m-d})
        selected=r["candidates"][r["selected_validation_geometry_only"]]
        self.assertTrue(selected["detector_pass"])
        self.assertTrue(selected["quiet_predicted"])
        self.assertGreater(len(r["candidates"]),10)
        self.assertLess(selected["geometry"]["positive_relative_error_mean"],.01)
    def test_decoupled_constant_and_gated_product(self):
        # Fit features include the shared gate read, the signed read, a constant
        # anchor direction, and a distinct off direction. Positive amplitudes vary.
        x=np.array([[.8,1.,1.,0.],[1.2,1.,1.,0.],[.8,-1.,1.,0.],[1.2,-1.,1.,0.],[-1.,0.,1.,1.],[-1.,0.,0.,1.]]*12)
        y=np.array([[1.,1.],[1.,1.],[1.,-1.],[1.,-1.],[0.,0.],[0.,0.]]*12)
        hard=np.array([False,False,False,False,True,False]*12)
        anchor=np.array([True,True,True,True,True,False]*12)
        keys=np.array([[1.,0.,0.,0.],[0.,1.,0.,0.]])
        alpha=8.;gain=1.;m=np.array([3.,2.,1.,.5]);d=np.array([.5,-1.,2.,.7])
        const=np.array([[0.,0.,1.,0.],keys[1]])
        coupled=coefficients(x,keys,alpha);decoupled=coefficients(x,keys,alpha,const)
        self.assertLess(abs(decoupled[1,0]-1),abs(coupled[1,0]-1))
        up=fit_product_up(x,y,keys,alpha,gain,.00001,hard)
        out=coefficients(x,keys,alpha,up)
        self.assertLess(np.abs(out[:4]-y[:4]).mean(),np.abs(coupled[:4]-y[:4]).mean())
        built=program_rows(keys,m,d,alpha,gain,up)
        np.testing.assert_allclose(predict_new(x,built),out@np.stack([m,d]),atol=1e-5)
        with redirect_stdout(StringIO()):selected,r=decouple_up(x,y,hard,anchor,x,y,hard,keys,alpha,gain,.00001,{"capital":m+d,"largest":m-d})
        self.assertEqual(selected.shape,keys.shape)
        self.assertIn("fixed_sharp_coupled",r["candidates"])
        self.assertNotEqual(r["selected_validation_geometry_only"],"fixed_sharp_coupled")
    def test_replay_measured_local_vector(self):
        rows=[("A","Ac","Al"),("B","Bc","Bl")]
        vals={"capital":np.array([2.,0.]),"largest":np.array([0.,3.])}
        deltas=np.array([[0.,4.],[1.,0.],[0.,1.5],[3.,0.]])
        calls=[]
        def fake_score(net,rows,texts,batch,edit):
            calls.append(edit[1]);return np.array([[1.,0.]]),[]
        with patch("compile_gated.score",side_effect=fake_score):r,t=replay_write(None,rows,15,4,vals,deltas)
        np.testing.assert_allclose(calls[:4],[[4.,0.],[1.,0.],[0.,1.5],[0.,3.]])
        np.testing.assert_allclose(calls[4:],deltas)
        self.assertEqual(r["norm_matched_direct"]["n"],2)
        self.assertEqual(len(t["exact_final_write_direct"]),2)
    def test_frozen_patch_receipt_and_dataset(self):
        self.assertEqual(len(STATES),33)
        self.assertEqual(len({r[0] for r in STATES}),33)
        self.assertTrue(all(c!=l for _,c,l in STATES))
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);m=np.array([2.,3.]);v=np.array([1.,-.5]);a=8.;gain=1.1
            r={"status":"complete","native":{"gate":True,"checks":{"mock":True}},"scope":"native_only_no_transport_claim",
               "decoupled_up_exploratory":True,"selected_neurons":{"indices":[2,3],"block":15},
               "effective_gate":{"alpha":a,"gain":gain},"cue_adaptation":{"selected_validation_only":"mock",
               "candidates":{"mock":{"norms":{"capital":float(np.linalg.norm(m+v)),"largest":float(np.linalg.norm(m-v))}}}}}
            meta={"mode":"native","validated":True,"block":15,"cues":{"capital":"blick","largest":"vurn"}}
            (root/"compile_report.json").write_text(json.dumps(r))
            mat=np.stack([m,v],axis=1)*gain/silu(a)
            np.savez(root/"native_patch.npz",meta=np.array(json.dumps(meta)),indices=[2,3],gate=mat,up=mat,down=mat,old_gate=mat,old_up=mat,old_down=mat)
            actual=load_frozen(root)[5]
            np.testing.assert_allclose(actual["capital"],m+v,rtol=1e-6)
            np.testing.assert_allclose(actual["largest"],m-v,rtol=1e-6)
            r["native"]["gate"]=False;(root/"compile_report.json").write_text(json.dumps(r))
            with self.assertRaises(ValueError):load_frozen(root)
    def test_frozen_eval_reports_first_token(self):
        rows=[("AA","capital","largest")]
        def fake_score(net,rows,texts,batch,edit):
            return np.array([[2.,1.]]),[{"first_top_id":1,"first_id":1,"first_top":"cap"},{"first_top_id":1,"first_id":2,"first_top":"cap"}]
        with patch("frozen_state_eval.score",side_effect=fake_score):r,t=frozen_evaluate(None,rows,15,4,"bare")
        self.assertEqual(r["capital_first_token_top1"],1.)
        self.assertEqual(r["largest_first_token_top1"],0.)
        self.assertEqual(len(t),1)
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
    def test_cue_candidate_geometry(self):
        rows=[("FitA","A-cap","A-largest"),("FitB","B-cap","B-largest")]
        old={"capital":np.array([10.,20.]),"largest":np.array([30.,40.])}
        def fake_batches(net,texts,blocks,batch):
            v=[]
            for t in texts:
                self.assertIn("Fit",t)
                if "Operation: blick" in t:
                    val=[5.,7.] if t.startswith("Return the capital") else [2.,3.]
                elif "Operation: vurn" in t:
                    val=[7.,10.] if t.startswith("Return the largest") else [3.,4.]
                else:val=[1.,2.]
                v.append(val)
            return {blocks[0]:np.asarray(v)},None
        with patch("compile_gated.batches",side_effect=fake_batches):
            candidates=dict(cue_candidates(None,rows,15,4,old,0))
        self.assertEqual(len(candidates),12)
        np.testing.assert_allclose(candidates["context_compensated_x1"]["capital"],[9.,19.])
        np.testing.assert_allclose(candidates["context_compensated_x1"]["largest"],[28.,38.])
        np.testing.assert_allclose(candidates["cued_icl_x1"]["capital"],[3.,4.])
        np.testing.assert_allclose(candidates["cued_icl_x1"]["largest"],[4.,6.])
    def test_cue_candidate_must_pass_task_and_gain(self):
        bad={"capital":np.array([1.]),"largest":np.array([1.])}
        good={"capital":np.array([2.]),"largest":np.array([2.])}
        def fake_eval(net,rows,block,batch,values=None):
            v=0 if values is None else float(values["capital"][0])
            # The higher selectivity arm fails balanced competence.
            return {"n":7,"both":.571 if v==2 else .429,"capital":.70,"largest":.70 if v==2 else .57,
                    "selectivity":6. if v==1 else 2. if v==2 else 1.},[]
        with patch("compile_gated.cue_candidates",return_value=iter([("bad",bad),("good",good)])),patch("compile_gated.eval_pairs",side_effect=fake_eval):
            pair,report,trials=select_cue_candidate(None,[],[],15,4,bad,0)
        self.assertEqual(report["selected_validation_only"],"good")
        self.assertTrue(report["passed"])
        self.assertEqual(len(report["candidates"]),2)
        self.assertIs(pair,good)
        with self.assertRaises(SystemExit),redirect_stdout(StringIO()):compile_parse(["runs/replication.json","--calib-file","calib.txt","--adapt-cue"])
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
