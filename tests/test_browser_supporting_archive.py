import json
from pathlib import Path
import tempfile
import unittest
import zipfile
from scripts.reviews.incremental import archive_supporting_rows
from scripts.reviews.versions import sha

class SupportingArchive(unittest.TestCase):
    def test_interrupted_publication_recovers_only_known_bytes(self):
        import base64
        from scripts.reviews.archive_supporting import recover_interrupted
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); control=root/'control'; target=root/'model'; journal=root/'journal'
            control.write_bytes(b'old pointer');target.write_bytes(b'new model')
            row=dict(path=str(target),old=sha(b'old model'),new=sha(b'new model'),bytes=base64.b64encode(b'old model').decode())
            record=dict(old_control=sha(b'old pointer'),new_control=sha(b'new pointer'),updates=[row])
            journal.write_text(json.dumps(record)); recover_interrupted(journal,control)
            self.assertEqual(target.read_bytes(),b'old model');self.assertFalse(journal.exists())
            target.write_bytes(b'manual edit');journal.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError,'unrelated edits'):recover_interrupted(journal,control)
            self.assertEqual(target.read_bytes(),b'manual edit')
    def test_exact_members_and_identity_are_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); archive=root/'pack.zip'; source=root/'original.csv'
            entry=dict(path=str(source),member='original.csv',bytes=4,sha256=sha(b'data'))
            inventory=[dict(path=str(source),storage='outputs',relative_path='figure-01/original.csv',role='supporting file',bytes=4,sha256=sha(b'data'))]
            with zipfile.ZipFile(archive,'w') as z:
                z.writestr('original.csv',b'data');z.writestr('MANIFEST.json',b'{}')
            result=archive_supporting_rows(inventory,[entry],archive,root)
            self.assertEqual(result[0]['archive_member'],'original.csv')
            self.assertEqual(len(result),2)
            self.assertNotIn('archive_member',inventory[0])
            with self.assertRaises(ValueError):
                archive_supporting_rows(inventory,[dict(entry,sha256=sha(b'bad'))],archive,root)
            with self.assertRaises(ValueError):
                archive_supporting_rows(inventory,[entry,entry],archive,root)
            with zipfile.ZipFile(archive,'a') as z:z.writestr('unexpected',b'x')
            with self.assertRaises(ValueError):archive_supporting_rows(inventory,[entry],archive,root)
