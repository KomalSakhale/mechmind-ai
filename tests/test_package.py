from importlib.metadata import version

import mechmind


def test_installed_version_matches_code():
    assert version("mechmind") == mechmind.__version__