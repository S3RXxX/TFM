import pytest

from tfm.envs import ENVIRONMENTS


@pytest.fixture(params=sorted(ENVIRONMENTS))
def env_name(request):
    return request.param
