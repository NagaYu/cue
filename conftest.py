"""Ensure the repo root is importable so `import cue` and `import tests.helpers`
work without installation."""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
