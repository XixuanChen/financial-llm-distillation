import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from distill import publish as p


class Publication(unittest.TestCase):
    def test_disposable_remote(self):
        current = Path.cwd()
        with tempfile.TemporaryDirectory(dir=current) as d:
            try:
                base = Path(d)
                p.git("init", "--quiet", "--bare", str(base/"remote.git"))
                repo = base/"work"
                repo.mkdir()
                os.chdir(repo)
                p.git("init", "-b", "main", "--quiet")
                p.git("config", "user.name", p.OWNER)
                p.git("config", "user.email", "1+"+p.OWNER+"@users.noreply.github.com")
                p.git("remote", "add", "origin", str(base/"remote.git"))
                for f in [".gitignore", "publication.json"]:
                    shutil.copyfile(current/f, f)
                Path("key_private.txt").write_text("not for publication")
                Path("README.md").write_text("Test\n")
                p.commit("Set publication limits", ["README.md", ".gitignore", "publication.json"])
                p.history()
                self.assertEqual(p.sync_remote(), p.tip("main"))
                with self.assertRaises(p.Blocked):
                    p.commit("Deny unapproved path", ["key_private.txt"])
                with self.assertRaises(p.Blocked):
                    p.commit("Deny source", [".gitignore"], worker=True)
                Path("README.md").write_text("Test 2\n")
                p.commit("Update tested summary", ["README.md"], worker=True)
                with patch.object(p, "tip", return_value="a"*40), self.assertRaises(p.Blocked):
                    p.sync_remote()
                self.assertEqual(p.sync_remote(), p.tip("main"))
                self.assertEqual(p.sync_remote(push=False), p.git("rev-parse", "HEAD"))
            finally:
                os.chdir(current)

    def test_sensitive(self):
        p.scan("run.ps1", b"$env:HF_HUB_DISABLE_TELEMETRY = '1'")
        for value in ["hf_" + "x"*32, "C:"+"/"+"Users/"+"example/temp", "a"+"@example.com", "x"*524289]:
            with self.assertRaises(p.Blocked):
                p.scan("README.md", value.encode())
        with self.assertRaises(p.Blocked):
            p.scan("reports/results.json", b'{"prompt":"raw"}')
