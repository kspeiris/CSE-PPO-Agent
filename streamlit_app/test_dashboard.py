import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import pandas as pd
import numpy as np
from data_service import *
from charts import line,bars,allocation,donut

class ResultsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.data=load_results(HERE/'data')
    def test_reference_metrics(self):
        mean,sd,n=method_summary(self.data,'PPO LSTM')
        self.assertEqual(n,3)
        self.assertAlmostEqual(mean['Return %'],74.18056335007066,places=8)
        self.assertAlmostEqual(mean['Final NAV (LKR)'],522541.6900504,places=3)
        self.assertAlmostEqual(mean['Sharpe rf=0'],2.9612647027388697,places=8)
    def test_run_integrity(self):
        self.assertEqual(len(self.data['runs']),6)
        self.assertEqual(len(self.data['nav']),482)
        for (m,s),r in self.data['runs'].items():
            self.assertTrue(np.allclose(r['weights'][FUNDS].sum(axis=1),1))
            self.assertTrue(np.allclose(r['weights'].NAV,nav_selection(self.data,m,s)))
    def test_aggregate_path(self):
        nav=self.data['nav']; mean=nav_selection(self.data,'PPO LSTM','Mean across seeds')
        self.assertTrue(np.allclose(mean,nav[['PPO LSTM 42','PPO LSTM 73','PPO LSTM 101']].mean(axis=1)))
    def test_replay(self):
        nav=self.data['nav']; x=replay(nav,['PPO LSTM 42'],nav.Date.iloc[0],nav.Date.iloc[-1],150000)
        self.assertEqual(x['PPO LSTM 42'].iloc[0],150000)
        self.assertAlmostEqual(x['PPO LSTM 42'].iloc[-1],nav['PPO LSTM 42'].iloc[-1]/2)
        with self.assertRaises(ValueError): replay(nav,['PPO LSTM 42'],'1990-01-01','1990-01-02',300000)
    def test_drawdown(self):
        self.assertTrue(np.allclose(drawdown(pd.Series([100.,120.,90.,130.])),[0,0,-25,0]))
    def test_charts(self):
        d=self.data; r=d['runs'][('PPO LSTM','42')]['weights']
        for fig in [line(d['nav'],BENCH),bars(d['metrics'],'method','Return %'),allocation(r),donut(r.iloc[0])]:
            self.assertIn('data',fig.to_plotly_json()); self.assertTrue(fig.to_json())
    def test_causality_timestamps(self):
        self.assertTrue((self.data['audit'].fit_end<=self.data['audit'].origin).all())
    def test_bad_input(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError): load_results(tmp)
            shutil.copytree(HERE/'data',Path(tmp)/'data'); p=Path(tmp)/'data'/'test_metrics.csv'
            m=pd.read_csv(p); m.loc[0,'Return %']=999; m.to_csv(p,index=False)
            with self.assertRaises(ValueError): load_results(p.parent)

if __name__=='__main__': unittest.main()
