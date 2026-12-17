import pytest


def pytest_collection_modifyitems(items):
    for item in items:
        if not any(item.get_closest_marker(k) for k in ("dev", "private_data")):
            item.add_marker(pytest.mark.distribution)
