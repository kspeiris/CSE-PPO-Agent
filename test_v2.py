import unittest
import numpy as np
import pandas as pd
import torch
from ppo_v2 import Env, features, forecasts, START, EQUAL

class Tests(unittest.TestCase):
    def test_next_close_and_fee(self):
        nav=pd.DataFrame([[100,100,100],[200,100,100],[200,100,100]],index=pd.date_range('2020-01-01',periods=3))
        f=np.zeros((3,2)); cross=np.array([False,True,False]); env=Env(nav,f,cross,0,2,fee=0)
        env.reset(); _,_,done=env.step(0)
        self.assertFalse(done); self.assertAlmostEqual(env.v,START*4/3)
        self.assertAlmostEqual(env.w.sum(),1); self.assertLessEqual(np.abs(env.w-np.array([.5,.25,.25])).sum()/2,.30000001)
        env.step(0); self.assertEqual(len(env.frame()),3)
        env=Env(nav,f,cross,0,2,fee=.00125); env.reset(); env.step(0); self.assertLess(env.v,START*4/3)
    def test_flat_no_fee(self):
        nav=pd.DataFrame(np.ones((14,3))*100,index=pd.date_range('2020-01-01',periods=14)); env=Env(nav,np.zeros((14,2)),np.zeros(14,bool),0,13,fee=0)
        env.reset(); _,r,done=env.step(3); self.assertAlmostEqual(r,0); self.assertFalse(done); env.step(0); self.assertAlmostEqual(env.v,START)
    def test_feature_causality(self):
        rng=np.random.default_rng(4); x=pd.DataFrame(100*np.exp(rng.normal(0,.01,(300,3)).cumsum(0))); y=x.copy(); y.iloc[270:]*=2
        pred=rng.normal(0,.01,(300,3,3)); a,c,_,_=features(x,260,pred); b,d,_,_=features(y,260,pred)
        np.testing.assert_allclose(a[:270],b[:270]); np.testing.assert_array_equal(c[:270],d[:270])
    def test_forecast_no_future_targets(self):
        torch.set_num_threads(1); rng=np.random.default_rng(7); x=pd.DataFrame(100*np.exp(rng.normal(0,.01,(270,3)).cumsum(0))); y=x.copy(); y.iloc[251:]*=2
        a,fit,_=forecasts(x,250); b,_,_=forecasts(y,250); np.testing.assert_allclose(a[240:251],b[240:251]); self.assertTrue((fit[240:]<=np.arange(240,270)).all())
if __name__=='__main__': unittest.main()
