import unittest
import tempfile
from pathlib import Path
import numpy as np
from viewworld.cameras import K_matrix,camera,project,lift,trajectory,write_path,read_path,check_poses,check_k
from viewworld.cloud import merge,splat,compare,store_scene,render
from viewworld.depth import align,anchor_scale
from viewworld.check import pair
from viewworld.puffin import prepare
from viewworld.sequence import reproject,retarget
from viewworld.media import frames,fresh,save_rgb


class Geometry(unittest.TestCase):
    def setUp(self):
        self.K=K_matrix(80,48)
        self.P=camera()
        self.rgb=np.zeros((48,80,3),dtype='u1')
        self.rgb[14:22,22:35]=[175,30,190]
        self.z=np.full((48,80),3.,dtype='f')

    def test_roundtrip(self):
        pose=camera(1.,-2.,4.,26,-9)
        uv=np.array([[16.,23],[71.,2],[11.,6]])
        z=np.array([2.,10.,21.])
        pts=lift(uv,z,self.K,pose)
        a,b=project(pts,self.K,pose)
        np.testing.assert_allclose(a,uv,atol=1e-7)
        np.testing.assert_allclose(b,z)

    def test_motion_direction_and_parallax(self):
        pts=np.array([[0,0,1],[0,0,4]])
        x,_=project(pts,self.K,camera(x=.1))
        dx=x[:,0]-self.K[0,2]
        self.assertTrue(np.all(dx<0))
        self.assertAlmostEqual(dx[0]/dx[1],4.)

    def test_invalid_camera(self):
        for a in [np.diag([-1.,1.,1.,1.]),np.diag([2.,1.,1.,1.]),np.ones((4,4))]:
            with self.assertRaises(ValueError):
                check_poses([a])
        with self.assertRaises(ValueError):
            check_k(np.zeros((3,3)))

    def test_occlusion(self):
        k=np.eye(3)
        xyz=np.array([[4,4,2],[2,2,1],[-2,-2,-1]],dtype='f')
        im,z=splat(xyz,np.eye(3,dtype='u1')*210,k,self.P,6,6)
        self.assertEqual(z[2,2],1)
        self.assertEqual(im[2,2].tolist(),[0,210,0])
        self.assertEqual(np.count_nonzero(z),1)

    def test_mask_and_identity(self):
        mask=np.ones((1,48,80),bool)
        mask[:,7:15]=False
        xyz,rgb,_=merge([self.rgb],self.z[None],self.K,[self.P],masks=mask)
        raw,z=splat(xyz,rgb,self.K,self.P,80,48)
        self.assertEqual(int((z>0).sum()),40*80)
        a=compare(raw,z,self.rgb,self.z)
        self.assertAlmostEqual(a['coverage'],40/48)
        self.assertEqual(a['absrel'],0.)
        self.assertGreater(a['masked_psnr_db'],60.)

    def test_free_space(self):
        ds=np.stack([self.z,self.z])
        ds[0,10,12]=1.
        _,_,r=merge([self.rgb]*2,ds,self.K,[self.P]*2)
        self.assertEqual(r[0]['kept'],48*80-1)
        self.assertEqual(r[1]['kept'],48*80)

    def test_inconsistent_depth(self):
        a=pair(self.rgb,self.rgb,self.z,self.z*2,self.K,self.P,camera(x=.03))
        self.assertAlmostEqual(a['absrel_median'],.5)
        self.assertEqual(a['within_5pct'],0.)
        self.assertGreater(a['cycle_p95_px'],.1)
        self.assertIsNone(a['rgb_mae_agree'])

    def test_robust_fit(self):
        x=np.linspace(.1,2,50)
        y=x*.82+.16
        y[4]=50
        slope,shift=align(x,y)
        np.testing.assert_allclose([slope,shift],[.82,.16],atol=.01)

    def test_metric_scale(self):
        d,p,s=anchor_scale(np.stack([self.z]*2),np.stack([self.P,camera(2,0,0)]),
                          [[0,2,2,6],[0,30,15,6],[0,0,0,60]])
        self.assertEqual(s,2.)
        self.assertAlmostEqual(p[1,0,3],4.)
        self.assertAlmostEqual(d[0,0,0],6.)
        with self.assertRaises(ValueError):
            anchor_scale(self.z[None],self.P[None],[[0,-1,0,1.]])

    def test_puffin(self):
        p=trajectory(15,.06,4)
        img,k,t=prepare(self.rgb,self.K,camera(1,2,4,23)@p,80,48)
        self.assertEqual(img.shape,(640,640,3))
        np.testing.assert_allclose(t,p,atol=1e-7)
        np.testing.assert_allclose(k[:2,2],[320,320])
        with self.assertRaises(ValueError):
            prepare(self.rgb,self.K,p[:9],80,48)

    def test_timed(self):
        a,d=reproject(self.rgb,self.z,self.K,self.P,(self.K,self.P),80,48)
        np.testing.assert_array_equal(a,self.rgb)
        self.assertTrue((d==3).all())

    def test_artifacts(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            folder=fresh(root/'frames')
            for i in range(3):
                save_rgb(folder/f'{i}.png',self.rgb)
            scene=root/'scene'
            store_scene(scene,[self.rgb]*3,np.stack([self.z]*3),self.K,
                        np.stack([self.P]*3),'m',[],.05,0)
            target=root/'test.json'
            write_path(target,self.K,trajectory(5,.03,1),80,48)
            r=render(root/'movie',scene,target,12,True)
            self.assertEqual(r['frames'],5)
            self.assertEqual(len(frames(root/'movie/novel.mp4')),5)
            self.assertTrue((root/'movie/z_0004.npy').exists())
            retarget(scene,folder,root/'timed',1,6,.05,None)
            self.assertEqual(len(frames(root/'timed/novel.mp4')),3)
            with self.assertRaises(FileExistsError):
                fresh(scene)

    def test_ground_plane_in_reference(self):
        from viewworld.street import city,capture
        for yaw in [-3.2,0,3.2]:
            _,z=capture(city(),camera(.82,-1.55,.42,yaw),K_matrix(160,90,76),160,90)
            self.assertLess(z[83,80],6.)
