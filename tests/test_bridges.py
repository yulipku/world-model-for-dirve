import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from PIL import Image
from bridges.omni import DryRun, pack, unpack, stream
from bridges.vision import parse
from loopwm.render import project
from loopwm.world import reset
from loopwm.model import Response


class Bridges(unittest.TestCase):
    def test_projection_and_round_trip(self):
        w=reset("brake")
        image=project(w.data[0],w.roles,w.half)
        batch=pack([image])
        self.assertEqual(batch.shape,(1,1,1,3,704,1280))
        self.assertEqual(batch.dtype,np.float32)
        self.assertGreater(np.count_nonzero(batch>-1),500)
        np.testing.assert_array_equal(image,unpack(batch)[0])
        with self.assertRaises(ValueError):
            pack([Image.new("RGB",(10,10))])
        with self.assertRaises(ValueError):
            unpack(batch[:,0])

    def test_visual_feedback_delay(self):
        with TemporaryDirectory() as tmp:
            result=stream(tmp,DryRun(),"clear",0,2,Response(),lambda im,v:"CAUTION",True)
            self.assertEqual(len(result["frames"]),13)
            self.assertEqual(result["frames"][-1]["t"],.4)
            self.assertFalse(result["chunks"][0]["applied_alert"])
            self.assertTrue(result["chunks"][1]["applied_alert"])
            self.assertLessEqual(result["chunks"][1]["command"][0],-2)
            self.assertTrue((Path(tmp)/"000012.png").exists())
            with self.assertRaises(FileExistsError):
                stream(tmp,DryRun(),"clear",0,1,Response())

    def test_label_rejection(self):
        self.assertEqual(parse(" caution "),"CAUTION")
        self.assertEqual(parse("CLEAR. brake"),"UNKNOWN")
        self.assertEqual(parse(""),"UNKNOWN")
        with self.assertRaises(ValueError):
            stream(".",DryRun(),"brake",0,1,Response(),feedback=True)
