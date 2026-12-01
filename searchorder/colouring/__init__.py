"""Graph colouring: colour the vertices of a graph so that neighbours differ."""

from .problems import load_problems
from .prompts import CONDITIONS, build_requests
from .reader import READS_WHOLE_OUTPUT, read
from .tests import TESTS, test_values

__all__ = ["CONDITIONS", "READS_WHOLE_OUTPUT", "TESTS", "build_requests", "load_problems", "read", "test_values"]
