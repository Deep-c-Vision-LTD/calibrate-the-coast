"""Root conftest of the test suite (pytest loads it first, from any working folder).

pytest 9 starts collection at the rootdir and, for every top-level folder, checks whether it is a virtual
environment or a package (it looks for pyvenv.cfg, conda-meta/history and __init__.py inside it) before it
filters by testpaths. The folders below hold real data, real-data records, caches, weights and backups: the
suite never looks inside them, not even for a name that does not exist (data blindness of the
pre-registration, rails 1 to 3 of the code rounds). collect_ignore is read before those checks and is
resolved against this file's folder, so it holds whatever the working folder is.
Code round R4a of the phase-2 plan (P2-04) adds "results": results/xview3 holds the outcome results of
phase 2 (results/calibration.json of the version 2.0 tools lies there too).
"""

collect_ignore = ["data", "logs", "cache", "weights", "amendment_work", "results"]


# Added for the public repository: tests that need a file of the study which is not published are skipped.
def pytest_collection_modifyitems(items):
    from pathlib import Path

    import pytest

    lines = (Path(__file__).parent / "tests" / "needs_study_files.txt").read_text(encoding="utf-8").splitlines()
    names = {x.strip() for x in lines if x.strip() and not x.startswith("#")}
    for item in items:
        if item.nodeid.split("[")[0] in names:
            item.add_marker(pytest.mark.skip(reason="needs a file of the study that is not in this repository"))
