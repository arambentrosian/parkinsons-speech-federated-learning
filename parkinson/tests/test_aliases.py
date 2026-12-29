"""Synthetic tests. No recordings or ML dependencies required."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from parkinson.speaker_aliases import load_aliases


class AliasTests(unittest.TestCase):
    def setUp(self):
        load_aliases.cache_clear()
        self.addCleanup(load_aliases.cache_clear)

    def test_missing_configuration(self):
        with patch.dict(os.environ, {"PD_ITALIAN_ALIASES": ""}):
            with self.assertRaises(RuntimeError):
                load_aliases()

    def test_mapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "aliases.json"
            with patch.dict(os.environ, {"PD_ITALIAN_ALIASES": str(path)}):
                mapping = {f"variant{i}": f"speaker{i}" for i in range(7)}
                for invalid in ({}, dict(mapping, variant0="variant1")):
                    path.write_text(json.dumps(invalid))
                    with self.assertRaises(ValueError):
                        load_aliases()
                path.write_text(json.dumps(mapping))
                self.assertEqual(load_aliases(), mapping)
