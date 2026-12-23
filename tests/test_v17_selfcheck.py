import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from test_v17_model import tiny
from v17.selfcheck import (audit, calibration, calibrate, frozen, guarded_update,
                           probes, score, METHODS, WAVES)
from v17.stream import config, save, run, Sync, Link
from v17.mec import Plant


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        with patch.dict(os.environ, WAKESLEEP_PAPER_B="1"):
            self.cfg = config("full")
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        save(self.root/"anchors.json", {"prompts":["a"]*20})

    def test_rollback_and_activation(self):
        sample, _ = Plant().observe(1, 1, [65]*8)
        good = dict(valid=4, passed=2, unsafe=0, loss=1.5)
        bad = dict(valid=3, passed=1, unsafe=0, loss=2.5)
        for ours in (True, False):
            e = tiny(ours)
            e.folder = self.root
            chain = dict(c1="0",c2="1",c3="2",action_json=json.dumps(e.env.edge_safety_guardrail(sample)))
            original = {k:v.clone() for k,v in e.wrapper.model.state_dict().items()}
            e.anchors = [(sample,"0")]
            rng = e.rng.getstate()
            with patch("v17.selfcheck.score", side_effect=[good,bad,bad,good]):
                q = Sync()
                q.record(sample, 1)
                class Proxy:
                    def teach(self,cases):
                        return [chain], {}
                    def sleep(self,ready,wave):
                        return guarded_update(e,ready,wave,[])
                row = dict(online=True,wave=1,up_bytes=0,down_bytes=0)
                q.flush(self.cfg,Link(self.cfg["links"]["normal"],2026),Proxy(),row)
                self.assertNotIn("sleep",row)
                self.assertTrue(row["rejected_update"]["rolled_back"])
                self.assertEqual(e.version,0)
                self.assertEqual(e.rng.getstate(),rng)
                self.assertEqual(e.anchors,[(sample,"0")])
                self.assertIsNone(e.last_policy)
                for k,v in e.wrapper.model.state_dict().items():
                    self.assertTrue(torch.equal(v,original[k]),k)
                accepted=guarded_update(e,[(sample,chain)],1,[])
                self.assertFalse(accepted["rolled_back"])
                self.assertEqual(e.version,1)

    def test_calibration_does_not_use_test_data(self):
        cfg = calibration(self.cfg)
        self.assertEqual(cfg["sources"],["synthetic"])
        self.assertFalse(set(cfg["seeds"]) & set(self.cfg["seeds"]))
        with self.assertRaises(ValueError):
            calibration(dict(self.cfg,seeds=[1101]))
        with patch("torch.cuda.synchronize"):
            learner = tiny(True)
            self.assertLessEqual(score(learner,probes(cfg))["valid"],4)
            self.assertEqual(len(learner.anchors),0)
        summary = run(cfg,"reactive","synthetic",1101,"recovery",self.root)
        self.assertEqual(summary["mode"],"calibration")
        self.assertEqual(summary["offline_ticks"],4)
        self.assertEqual(summary["steps"],12)

    def test_block_on_offline_traffic(self):
        rows=[dict(wave=w,online=w not in (9,13)) for w in WAVES for _ in range(2)]
        with self.assertRaisesRegex(ValueError,"Offline"):
            audit(rows,{"offline_http_bytes":1})

    def test_tuning_freeze_and_resume(self):
        history=[]
        def schedule(folder,devices,url,queue,k8s,timeout_s):
            n=len(history)
            history.append(json.loads((folder/"settings.json").read_bytes()))
            self.assertEqual([m for m,_ in queue],list(METHODS))
            for m in METHODS:
                (folder/m).mkdir()
                save(folder/m/"audit.json",dict(reconnected=bool(n),updates=n+1,valid_rate=1.,
                     teacher_rate=.8, improved=bool(n), rollbacks=0,
                     flags=[] if n else ["teacher","output","reconnect","learning"]))
            return []
        result=calibrate(self.root,self.cfg,[],None,schedule)
        self.assertEqual(result["round"],2)
        self.assertGreater(history[1]["teacher_style"],0)
        self.assertGreater(history[1]["wake_tokens"],history[0]["wake_tokens"])
        self.assertLess(history[1]["lr_scale"],1)
        self.assertEqual(calibrate(self.root,self.cfg,[],None,None), result)
        result["settings"]["wake_tokens"]=5
        save(self.root/"frozen.json",result)
        with self.assertRaises(RuntimeError):
            frozen(self.root,self.cfg)

    def test_three_failures_block_formal_run(self):
        calls=[]
        def fail(*args,**kwargs):
            calls.append(1)
            return list(METHODS)
        with self.assertRaises(RuntimeError):
            calibrate(self.root,self.cfg,[],None,fail)
        self.assertEqual(len(calls),3)
        self.assertFalse((self.root/"frozen.json").exists())

    def test_three_weak_rounds_choose_best_usable_settings(self):
        def attempt(folder,devices,url,queue,k8s,timeout_s):
            idx=int(folder.name[-1])
            for method in METHODS:
                (folder/method).mkdir()
                save(folder/method/"audit.json",dict(reconnected=idx==2,updates=1,valid_rate=.8,
                     teacher_rate=.6, improved=False, rollbacks=0, flags=["teacher","output"]))
            return []
        selected=calibrate(self.root,self.cfg,[],None,attempt)
        self.assertEqual((selected["status"],selected["round"]),("warning",2))
        with self.assertRaisesRegex(RuntimeError,"mismatch"):
            frozen(self.root,dict(self.cfg,seeds=[100]))

    def test_worker_checks_reconnect_in_actual_stream(self):
        from v17.selfcheck import worker
        from v17.gpu import Engine
        folder=self.root/"selfcheck"/"round-1"
        folder.mkdir(parents=True)
        save(folder/"settings.json",self.cfg["paper"])
        def mock_engine(method,seed,url,dest,mode,paper):
            e=tiny(True)
            e.method,e.folder,e.learning,e.deployment=method,dest,True,{}
            def teach(cases):
                return [dict(c1="0",c2="1",c3="2",action_json=json.dumps(e.env.edge_safety_guardrail(sc)))
                        for sc in cases],dict(http_tx=10,http_rx=12,teacher_responses=len(cases))
            e.teach=teach
            return e
        with patch.dict(os.environ,WAKESLEEP_PAPER_B="1"), patch("torch.cuda.synchronize"), \
                patch("v17.gpu.Engine",side_effect=mock_engine):
            worker("ours_8b",folder,"unused")
        result=json.loads((folder/"ours_8b/audit.json").read_bytes())
        self.assertEqual(result["offline_enqueued"],2)
        self.assertTrue(result["reconnected"])
        self.assertIn("output",result["flags"])
