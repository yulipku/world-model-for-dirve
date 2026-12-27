import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
import numpy as np
from loopwm.world import reset, advance, contacts, forward_gap, SCENES, X, Y, V, YAW
from loopwm.experiment import rollout, intervention
from loopwm.model import Response, fit, samples, data, DEFAULT
from loopwm.eval import errors
from loopwm.stress import probe


class Core(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = Response()

    def test_fit_and_reload(self):
        with tempfile.TemporaryDirectory() as folder:
            out=Path(folder)/"new.npz"
            a,b=samples(128,0)
            for name in ("a","b"):
                np.savez(out.with_name(name+".npz"),state=a,target=b)
            report=fit(out,1,9,out.with_name("a.npz"),out.with_name("b.npz"))
            self.assertEqual(report["parameters"],2162)
            self.assertTrue(np.isfinite(Response(out)(a)).all())
            with self.assertRaises(ValueError):
                fit(out,1,9,out,out)

    def test_nonfinite_file(self):
        with tempfile.TemporaryDirectory() as folder:
            f=Path(folder)/"bad.npz"
            np.savez(f,state=np.full((4,7),np.nan),target=np.zeros((4,2)))
            with self.assertRaises(ValueError):
                data(f)

    def test_accuracy(self):
        s,y=samples(3000,632)
        mae=np.abs(self.net(s)-y).mean(0)
        self.assertTrue((mae<np.array([.4,.2])).all())

    def test_ego_intervention_reaches_rear(self):
        r=intervention(self.net)
        self.assertAlmostEqual(r["ego_delta_x"],18.,places=6)
        self.assertGreater(r["rear_delta_v"],3.)
        self.assertAlmostEqual(*r["trace"][0]["rear_speed"])

    def test_state_isolation_and_action(self):
        w=reset("clear")
        before=w.data.copy()
        obs,half=w.observation()
        obs.fill(0)
        half.fill(0)
        n=advance(w,(1.,.1),self.net)
        np.testing.assert_array_equal(before,w.data)
        self.assertGreater(n.data[0,0,YAW],0)
        with self.assertRaises(ValueError):
            advance(w,(np.nan,0.),self.net)
        with self.assertRaises(ValueError):
            advance(w,(0.,0.),self.net,dt=0.)

    def test_obb_and_edge(self):
        w=reset("clear").branch(3)
        w.data[:,1,:2]=[[3.,.42],[3.,.42],[5.,.42]]
        w.data[1,1,YAW]=np.pi/2
        w.data[2,0,Y]=-1.
        hits,off=contacts(w)
        self.assertEqual(hits[:,0].tolist(),[True,True,False])
        self.assertEqual(off.tolist(),[False,False,True])
        w.data[1,1,X]=3.5
        self.assertFalse(contacts(w)[0][1,0])

    def test_ttc(self):
        w=reset("stopped")
        w.data[0,0,V]=10
        w.data[0,1,X]=24.5
        self.assertAlmostEqual(forward_gap(w)[1][0],2)
        w.data[0,1,Y]=3.6
        self.assertTrue(np.isinf(forward_gap(w)[1][0]))

    def test_scenarios_and_terminal(self):
        for name in SCENES:
            a=rollout(name,0,self.net)
            self.assertEqual(len(a["frames"]),101)
            self.assertFalse(a["summary"]["collision"])
            json.dumps(a,allow_nan=False)
        b=rollout("stopped",0,self.net,"cruise")
        self.assertTrue(b["summary"]["collision"])
        self.assertLess(len(b["frames"]),101)
        self.assertFalse(any(f["collision"] for f in b["frames"][:-1]))

    def test_steering_clamp_and_stop(self):
        w=reset("clear")
        w.data[0,0,V]=.1
        n=advance(w,(-99.,10.),self.net)
        self.assertEqual(n.data[0,0,V],0.)
        np.testing.assert_allclose(n.data, advance(w,(-8.,.35),self.net).data)

    def test_reproducible_and_distinct(self):
        a=rollout("cut_in",3,self.net,steps=30)
        self.assertEqual(a,rollout("cut_in",3,self.net,steps=30))
        self.assertNotEqual(a,rollout("cut_in",4,self.net,steps=30))

    def test_closed_loop_callback(self):
        seen=[]
        def policy(obs,target):
            seen.append(obs[0][0,V])
            return [-2,0]
        rollout("clear",0,self.net,steps=5,controller=policy)
        np.testing.assert_allclose(np.diff(seen),-.2,atol=1e-9)

    def test_rollout_error(self):
        learned,zero=errors("cut_in",5,self.net).mean(axis=0)
        self.assertLess(learned,zero)

    def test_failure_case(self):
        self.assertEqual(probe(self.net,10,0)["outcome"],"front")
        self.assertEqual(probe(self.net,45,0)["outcome"],"horizon")
