from datetime import datetime

import pytest

from clinic_agent.clinic import Clinic

# Fixed clock: Monday 4 Jan 2027, 09:00 IST. Every test sees the same "now".
NOW = datetime(2027, 1, 4, 9, 0)
PHONE = "98480 12345"  # fake number


@pytest.fixture
def clinic() -> Clinic:
    return Clinic(now_fn=lambda: NOW)
