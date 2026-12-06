"""Meaningful numerical and data-contract tests; standard-library unittest."""
import argparse
import tempfile
import unittest
from pathlib import Path
import numpy as np
from ise633_eval.solvers import Solver, SolverConfig, diagnostics
from ise633_eval.geometry import design_matrix,unpack_design_matrix,decompose_essential,triangulate
from ise633_eval.trajectory import errors
from ise633_eval.cache import FrameCache
from ise633_eval.synthetic import create
from ise633_eval.experiment_c import replay
from ise633_eval.pose import EightPointPoseSettings
from ise633_eval.common import traced,output_directory

class SolverTests(unittest.TestCase):
    def test_random_and_underdetermined_minima(self):
        for n in (8,9,32,100):
            A=np.ascontiguousarray(np.random.default_rng(n).standard_normal((n,9)))
            ref=Solver('SVD')(A);minimum=diagnostics(A,ref)['objective']
            for name in ('KKT','SVD','PGD'):
                answer=Solver(name)(A);d=diagnostics(A,answer)
                self.assertTrue(answer.usable,(name,n,answer.status))
                self.assertLess(d['unit_error'],1e-12)
                self.assertLess(abs(d['objective']-minimum),1e-9)
                self.assertLess(d['stationarity_residual'],1.01e-10)
            if n==8:self.assertLess(minimum,1e-24)

    def test_iteration_limit_not_replaced_by_direct_solution(self):
        A=np.ascontiguousarray(np.random.default_rng(8).standard_normal((20,9)))
        answer=Solver('PGD',SolverConfig(max_updates=0))(A)
        self.assertEqual(answer.status,'max_updates');self.assertEqual(answer.updates,0)
        self.assertGreater(diagnostics(A,answer)['stationarity_residual'],1e-3)

    def test_degenerate_inputs_and_validation(self):
        for name in ('KKT','SVD','PGD'):
            self.assertEqual(Solver(name)(np.zeros((8,9))).status,'rank_deficient')
            self.assertEqual(Solver(name)(np.ones((7,9))).status,'insufficient_rows')
            self.assertEqual(Solver(name)(np.ones((10,9))).status,'rank_deficient')
            with self.assertRaises(ValueError):Solver(name)(np.full((8,9),np.nan))
        with self.assertRaises(ValueError):SolverConfig(tolerance=0)

    def test_scaling_keeps_minimizing_direction(self):
        A=np.ascontiguousarray(np.random.default_rng(29).standard_normal((40,9)))
        for name in ('KKT','SVD','PGD'):
            one=Solver(name)(A).f;two=Solver(name)(A*100).f
            self.assertGreater(abs(one@two),1-1e-8)

class MetricTests(unittest.TestCase):
    def test_rigid_alignment_does_not_fit_scale(self):
        truth=np.repeat(np.eye(4)[None],5,axis=0)
        truth[:,:3,3]=np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,1,1]])
        est=truth.copy();R=np.array([[0,-1,0],[1,0,0],[0,0,1.]])
        est[:,:3,3]=truth[:,:3,3]@R.T+np.array([3,4,2]);est[:,:3,:3]=R
        summary,*_=errors(est,truth)
        self.assertLess(summary['ate_rmse_m'],1e-12)
        self.assertLess(summary['translation_rpe_rmse_m'],1e-12)
        scaled=truth.copy();scaled[:,:3,3]*=2
        self.assertGreater(errors(scaled,truth)[0]['ate_rmse_m'],.1)

    def test_known_relative_rotation_error(self):
        truth=np.repeat(np.eye(4)[None],2,axis=0);est=truth.copy()
        a=np.deg2rad(10);est[1,:3,:3]=[[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]]
        self.assertAlmostEqual(errors(est,truth)[0]['rotation_rpe_rmse_degrees'],10,places=8)

    def test_design_matrix_round_trip(self):
        rng=np.random.default_rng(1);p=rng.uniform(0,100,(12,2));q=rng.uniform(0,100,(12,2))
        a,b=unpack_design_matrix(design_matrix(p,q));np.testing.assert_array_equal(a,p);np.testing.assert_array_equal(b,q)

class ReplayTests(unittest.TestCase):
    def test_full_metric_geometry_for_all_solvers(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'cache';create(argparse.Namespace(output=str(p),frames=5,points=48,seed=8))
            cache=FrameCache(p)
            for name in ('KKT','SVD','PGD'):
                rows,quality,est,gt=replay(cache,name,SolverConfig(),EightPointPoseSettings(ransac_iterations=4),'warmup')
                self.assertEqual(len(rows),4)
                self.assertTrue(all(r['success'] for r in rows),(name,[r['status'] for r in rows]))
                self.assertLess(quality['ate_rmse_m'],.02)
                self.assertLess(quality['translation_rpe_rmse_m'],.02)

    def test_rejected_pairs_hold_pose_and_hashes_protect_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'cache';create(argparse.Namespace(output=str(p),frames=3,points=48,seed=8))
            cache=FrameCache(p)
            from ise633_eval.pose import EightPointCameraPoseEstimator
            solver=Solver('KKT');est=EightPointCameraPoseEstimator(np.eye(3),np.zeros(3),cache.load(0)['K'],solver=solver)
            est.get_delR_delt(np.empty((0,9)))
            self.assertEqual(est.last_status,'insufficient_correspondences');np.testing.assert_array_equal(est.camera_to_world(),np.eye(4))
            p.joinpath('frame_000001.npz').write_bytes(b'corrupt')
            with self.assertRaises(ValueError):FrameCache(p)

    def test_memory_region_and_output_overwrite_protection(self):
        _,peak=traced(lambda:np.empty(10000))
        self.assertGreaterEqual(peak,80000)
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp);(p/'important.txt').write_text('keep')
            with self.assertRaises(FileExistsError):output_directory(p)


class AdditionalContractTests(unittest.TestCase):
    def test_explicit_python_backend_uses_the_same_solution(self):
        A=np.ascontiguousarray(np.random.default_rng(12).standard_normal((24,9)))
        explicit=Solver('PGD',SolverConfig(backend='python'))(A)
        automatic=Solver('PGD',SolverConfig(backend='auto'))(A)
        self.assertEqual(explicit.status,'converged')
        self.assertGreater(abs(explicit.f@automatic.f),1-1e-8)

    def test_metric_depth_required_and_monocular_metrics_omitted(self):
        from ise633_eval.cache import save_frame,finish_cache
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)
            K=np.array([[100.,0,50],[0,100.,50],[0,0,1.]])
            points=np.random.default_rng(1).uniform(10,90,(12,2))
            for i in range(2):
                save_frame(p/f'{i}.npz',K=K,timestamp=float(i),first=points if i else None,
                           second=points+1 if i else None,gt_c2w=np.eye(4),initial_c2w=np.eye(4) if i==0 else None)
            finish_cache(p,['0.npz','1.npz'],{'source':'test'})
            with self.assertRaises(ValueError):FrameCache(p)
            cache=FrameCache(p,require_depth=False)
            _,quality,_,_=replay(cache,'KKT',SolverConfig(),EightPointPoseSettings(ransac_iterations=1),'warmup')
            self.assertTrue(all(v is None for v in quality.values()))

class RobustGeometryTests(unittest.TestCase):
    def test_ransac_rejects_incorrect_matches(self):
        from ise633_eval.geometry import robust_fundamental
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'cache';create(argparse.Namespace(output=str(p),frames=3,points=48,seed=8))
            frame=FrameCache(p).load(1)
            second=frame['second'].copy()
            second[::5]=np.random.default_rng(44).uniform([20,20],[300,220],(len(second[::5]),2))
            F,mask=robust_fundamental(frame['first'],second,EightPointPoseSettings(),np.random.default_rng(7),Solver('KKT'))
            self.assertGreaterEqual(mask.sum(),35)
            self.assertLess(mask.sum(),48)
            self.assertLess(np.linalg.svd(F,compute_uv=False)[-1],1e-10)

if __name__=='__main__':unittest.main()
