"""Exercise both supported layouts without real recordings."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from parkinson import paths


class DataPathsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.archive = self.root / "03_Datasets"
        self.project = self.root / "02_Source_Code" / "project"
        self.italian = self.archive / "Italian" / "Italian Parkinson's Voice and speech"

    def test_nested_cohorts(self):
        for folder, _ in paths.COHORTS.values():
            (self.italian / folder / "speaker").mkdir(parents=True)
        self.assertEqual(paths._archive_path(self.project), self.archive)
        with patch.object(paths, "ITALIAN_ROOT", self.italian):
            for sheet, name in zip(paths.COHORTS, ("z.wav", "a.wav", "p.wav")):
                cohort = Path(paths.italian_metadata_path(sheet)).parent
                (cohort / "speaker" / name).touch()
            self.assertEqual([p.name for p in paths.italian_recordings("HC")], ["a.wav", "z.wav"])
            self.assertEqual([p.name for p in paths.italian_recordings("PD")], ["p.wav"])
            (self.italian / "15 Young Healthy Control" / "a.wav").touch()
            with self.assertRaises(ValueError):
                paths.italian_recordings("HC")

    def test_original_layout(self):
        folder = self.project / "dataset" / "test" / "HC"
        folder.mkdir(parents=True)
        (folder / "test.wav").touch()
        self.archive.mkdir()
        self.assertIsNone(paths._archive_path(self.project))
        with patch.object(paths, "DATA_ROOT", self.project), patch.object(paths, "ITALIAN_ROOT", None):
            self.assertEqual(paths.italian_recordings("HC"), [folder / "test.wav"])
