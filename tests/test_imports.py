import importlib
import unittest
from pathlib import Path


class PackageTests(unittest.TestCase):
    def test_module_imports(self):
        root = Path(__file__).resolve().parents[1]
        for path in sorted((root / "minillm").glob("*/*.py")):
            if path.name == "__init__.py":
                continue
            module = ".".join(path.relative_to(root).with_suffix("").parts)
            with self.subTest(module=module):
                importlib.import_module(module)
