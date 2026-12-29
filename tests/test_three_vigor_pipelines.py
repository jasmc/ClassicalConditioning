"""Independent checks for experimental Figure 3 roster handling and screens."""
import unittest
import numpy as np
import pandas as pd

from scripts.paper.figure_03 import three_vigor_pipelines as t


class ThreePipelines(unittest.TestCase):

    def test_distinct_historical_provenance(self):
        ids = pd.Index(['20221115_01','20221115_02','20221115_03','20221115_04'])
        q = t.historical(ids,"'20221115_01', '20221115_02', '20221115_02'",
                         "description 20221115_01\n20221115_02  late\n20221115_03  early\n20221115_040  extra")
        assert q.either.tolist()==[True,True,True,False]
        assert q.reason25.tolist()==['','late','early','']
        assert list(t.scenarios(q)['Without either'])==[ids[-1]]

    def test_reindex_preserves_model_identity(self):
        models = {(0,'Test'):1,(2,'Test'):2,(2,'Training'):3}
        assert t.subset_models(models,[2,1])=={(0,'Test'):2,(0,'Training'):3}

    def test_missing_late_never_changes_test(self):
        a = pd.Series(t.TIERS)
        for late in ('Unclassified','Below rule','Support'):
            z = t.label(a,pd.Series([late]*4))
            assert z.test.equals(a)
            assert z.priority.tolist()==[late=='Support',False,False,False]
            assert z.assessable.sum()==(0 if late=='Unclassified' else 3)

    def test_control_exclusion_and_no_invented_first_test(self):
        df = pd.DataFrame(dict(condition=['Control']*4+['Delay'],series=[2022]*5,schedule=[t.pooled.STD]*5))
        y = np.repeat(np.arange(5.)[:,None],90,axis=1)
        y[-1,60] = np.nan
        w = t.windows(df,y).query("period=='Test 1'").set_index('fish')
        assert w.at[0,'control']==2 and w.at[3,'control']==1 and w.at[4,'control']==1.5
        assert pd.isna(w.at[4,'below_both'])

    def test_unknown_does_not_count_as_negative(self):
        data = t.label(pd.Series(t.TIERS),pd.Series(['Support']*4))
        data = data.assign(scenario='x',condition='Delay',pipeline='C',code=list('abcd'),fish=list('abcd'),
                           late_grade='Support',flag_before_direct=True)
        z = t.summarize(data).iloc[0]
        assert (z.strong,z.additional,z.below,z.unknown,z.priority,z.common)==(1,1,1,1,1,3)
