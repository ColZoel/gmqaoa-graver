import pytest

from gmq.config import load_config
from gmq.instances import instance_ladder


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def ladder(cfg):
    return {i.name: i for i in instance_ladder(cfg)}


SMALL = ["row3", "row4", "transport2x3", "groups4", "groups6"]
