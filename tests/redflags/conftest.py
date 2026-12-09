from __future__ import annotations

import pytest

from triage.redflags.rules import RuleSet
from triage.redflags.tripwire import Tripwire, load_tripwire


@pytest.fixture(scope="session")
def tripwire(ruleset: RuleSet) -> Tripwire:
    return load_tripwire(ruleset.vocabulary)
