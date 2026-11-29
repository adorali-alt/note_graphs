"""Run every doctest in helpers/ and generators/, so the examples in docstrings stay true.
"""
import doctest
import importlib
import pkgutil
import unittest

import generators
import helpers

PACKAGES = [helpers, generators]


def load_tests(loader, tests, pattern):
    for package in PACKAGES:
        for info in pkgutil.iter_modules(package.__path__):
            module = importlib.import_module(f"{package.__name__}.{info.name}")
            try:
                tests.addTests(doctest.DocTestSuite(module))
            except ValueError:          # a module with no doctests
                pass
    return tests


if __name__ == "__main__":
    unittest.main()
