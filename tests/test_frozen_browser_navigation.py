import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.reviews.frozen_navigation import frozen_navigation


class FrozenPanelNavigationTests(unittest.TestCase):
    def test_scoped_successor_requires_exact_artwork_and_bound_legend(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for name, record in {
                'assembly': {'approved_panels':['A','B'], 'panels':[
                    {'id':'A', 'source':'original-a.svg','sha256':'old-a'},
                    {'id':'B', 'source':'original-b.svg','sha256':'b'}]},
                'panel': {'panel_ids':['A'], 'previous_scoped_science':{'sha256':'assembly'}, 'exports':[
                    {'path':'updated-a.svg','sha256':'a'}, {'path':'bundle/legend.md','sha256':'legend'}]}
            }.items():
                (folder/name).write_text(json.dumps(record))
            def version(name, digest, legend=None):
                return dict(id=name, figures=[1], scope='assembly', family='trial',
                            artifact_sha256=digest, source={'path':name,'sha256':digest}, legend={'sha256':legend})
            versions = [version('prior-a','old-a'), version('trial-a','a','different'),
                        version('accepted-a','a','legend'), version('matching-b','b')]
            inputs = ([folder/'state'], {key:folder/key for key in ('panel','assembly')})
            with patch('scripts.reviews.frozen_navigation.selection_inputs', return_value=inputs):
                links = frozen_navigation(1, versions, folder)
                self.assertIn('version=accepted-a', links)
                self.assertIn('version=matching-b', links)
                self.assertNotIn('version=prior-a', links)
                self.assertNotIn('version=trial-a', links)
                missing = frozen_navigation(1, versions[:2], folder)
                self.assertIn('Panel A (exact saved view unavailable)', missing)
