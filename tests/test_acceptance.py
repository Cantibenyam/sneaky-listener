import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

# A missing entry point is explicitly the first missing behavior in this new app.
ROOT = Path(__file__).resolve().parents[1]


class EntryPointAcceptance(unittest.TestCase):
    def test_documented_cli_exists(self):
        self.assertTrue((ROOT / 'meeting_notes.py').is_file(),
                        'Missing behavior: no local file-to-Vault CLI exists yet')


if __name__ == '__main__':
    unittest.main()
