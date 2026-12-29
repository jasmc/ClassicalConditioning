import unittest

import numpy as np
import pandas as pd
from scripts.paper.figure_03 import delay_walk_screen as w


class WalkScreen(unittest.TestCase):
    def test_tiers(self):
        for p,t,n,i in [(.95,.05,2,0),(.8,.2,2,1),(.79,.01,2,2),(.99,.201,2,2),(.99,.01,1,2)]:
            self.assertEqual(w.decision(p,t,n)[0],w.TIER[i])

    def test_held_out_and_missing(self):
        inv=pd.DataFrame(dict(condition=['Control']*9,series=2022,day=list('aabcdefgh'),schedule=w.r.pooled.STD),
                         index=list('ABCDEFGHI'))
        Y=np.zeros((9,90))
        Y[:,60:65]=np.linspace(-.04,.04,9)[:,None]
        Y[0,60:65]=-.25
        Y[2,60:62]=np.nan
        S=np.repeat(.025,Y.size).reshape(Y.shape)
        models={}
        for i in range(len(Y)):
            for label,l in [('Pre',5),('Test',60)]:
                models[i,label]=w.f.posterior(Y[i,l:l+5],S[i,l:l+5],np.arange(5))
        def evaluate(out):
            return w.endpoint(inv,Y,S,Y,models,'Test',out)
        z=evaluate(False)
        self.assertEqual(z.loc['A','category'],w.TIER[0])
        self.assertNotIn('A',z.loc['A','members'])
        self.assertIn('B',z.loc['A','members'])
        self.assertNotIn('B',evaluate(True).loc['A','members'])
        self.assertEqual(z.loc['C','category'],w.TIER[3])
        inv.loc['A','condition']='Delay'
        q=evaluate(False)
        self.assertEqual(z.loc['A','tail'],q.loc['A','tail'])
        self.assertEqual(z.loc['A','category'],q.loc['A','category'])
        Y[:,5:10]=np.nan
        self.assertTrue(evaluate(False).category.eq(w.TIER[3]).all())
