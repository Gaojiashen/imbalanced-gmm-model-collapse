"""Numerical validation for the class-wise population metric and study design."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.stats import multivariate_normal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))
import gmm_experiment_common as core
from rare_metrics import RegionEvaluator
from run_rare_study import get_training_data, legacy_paths, tail_summary


class RareStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e=RegionEvaluator(overlap_power=10)

    def test_identical(self):
        r=self.e.evaluate(self.e.true)
        np.testing.assert_allclose(r["classes"]["density_error"],0,atol=1e-12)
        np.testing.assert_allclose(r["classes"]["density_overlap"],1)
        self.assertAlmostEqual(r["groups"]["rare"]["mass"],.05,places=6)

    def test_missing_peak(self):
        p={k:v.copy() for k,v in self.e.true.items()}
        rare=np.where(self.e.rare)[0][0]
        common=np.where(~self.e.rare)[0][0]
        p["weights"][common]+=p["weights"][rare]
        p["weights"][rare]=0
        x=self.e.evaluate(p)["classes"]
        self.assertLess(x["mass_ratio"][rare],1e-4)
        self.assertLess(x["density_overlap"][rare],1e-4)
        self.assertAlmostEqual(x["density_error"][rare],1,places=4)
        self.assertEqual(x["covered"][rare],0)

    def test_shape_contraction(self):
        p={k:v.copy() for k,v in self.e.true.items()}
        p["covariances"]*=.01
        r=self.e.evaluate(p)
        np.testing.assert_allclose(r["classes"]["mass_ratio"],1,atol=1e-5)
        self.assertLess(r["groups"]["rare"]["density_overlap"],.15)
        self.assertGreater(r["groups"]["rare"]["density_error"],1.6)

    def test_correlated_region_integrals(self):
        p={"weights":np.array([1.]),"means":np.array([[.2,.1]]),
           "covariances":np.array([[[1,.9999],[.9999,1]]])}
        mass=self.e.region_mass(p)
        np.testing.assert_allclose(mass.sum(),1)
        direct=np.array([multivariate_normal.cdf(
            [self.e.edges[0][i+1],self.e.edges[1][j+1]],mean=p["means"][0],
            cov=p["covariances"][0], lower_limit=[self.e.edges[0][i],self.e.edges[1][j]],
            maxpts=500000,abseps=1e-7,releps=1e-7,rng=np.random.default_rng(123))
            for i,j in zip(self.e.ix,self.e.iy)])
        np.testing.assert_allclose(mass,direct,atol=2e-6)

    def test_matched_fixed_fresh(self):
        args=SimpleNamespace(n_real=200)
        fixed=core.sample(self.e.true,core.random_stream(0,2,3),200)[0]
        p=self.e.true
        a=get_training_data("fixed",800,.8,0,2,p,self.e,args,fixed)
        b=get_training_data("fresh",800,.8,0,2,p,self.e,args,None)
        np.testing.assert_array_equal(a,b)
        a=get_training_data("fixed",800,.8,0,3,p,self.e,args,fixed)
        b=get_training_data("fresh",800,.8,0,3,p,self.e,args,None)
        np.testing.assert_array_equal(a[200:],b[200:])
        self.assertFalse(np.array_equal(a[:200],b[:200]))
        np.testing.assert_array_equal(a[:200],fixed)

    def test_size_interpolation_and_reuse_validation(self):
        m=core.match_effective_size([100,200,400],[4.,2.,1.],1.5)
        self.assertAlmostEqual(m["n_effective"],np.sqrt(200*400))
        self.assertIsNone(core.match_effective_size([100,200,400],[4.,1.,3.],2.)["n_effective"])
        args=SimpleNamespace(n_real=200,no_reuse=False,device="cuda")
        self.assertIsNotNone(legacy_paths(args,"fresh",1800,.8))
        self.assertIsNone(legacy_paths(args,"fixed",1800,.8))
        args.device="cpu"
        self.assertIsNone(legacy_paths(args,"fresh",1800,.8))


if __name__=="__main__":
    unittest.main()
