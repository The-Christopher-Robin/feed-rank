import os
import sys

# Let `from pipelines.events import ...` work when pytest is run from the
# pipelines/ dir. Adds the project root to sys.path.
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
