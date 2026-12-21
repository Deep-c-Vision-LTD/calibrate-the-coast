"""Frozen constants of rule version 4.0 (ANALYSIS_RULE_v4.md, Amendment 3: land mask and validity;
frozen 2026-12-08T08:32:01Z, hashes in ANALYSIS_RULE_v4.sha256).

Version 4.0 is version 3.0 with Amendment 3 applied. This module holds only what version 4.0
changes or adds; every other number stays in ``rule_v3`` (the record of version 3.0, still checked
by ``tests/test_rule_v3.py`` against ``ANALYSIS_RULE_v3.md``, which keeps verifying), and the
x-modules keep importing ``rule_v3`` for those. Sections are those of ANALYSIS_RULE_v4.md: "s3.4" is
section 3, step 4 of variant V1; "C2-X" is the variant selection of section 3; "G0-X 8" is section 12,
G0-X item 8; "s11.13" is section 11, secondary analysis 13.

Nothing in this module may change without an amendment of the rule (new version number, new hash
file, entry in DEVIATIONS.md). ``tests/test_rule_v4.py`` checks every value against the frozen text.
"""

from __future__ import annotations

from types import MappingProxyType

from . import rule_v3

# ---------------------------------------------------------------- version and integrity (s0.7, s15 Integrity)
RULE_VERSION = "4.0"
RULE_FILE = "ANALYSIS_RULE_v4.md"
AMENDMENT_FILE = "AMENDMENT_3.md"
RULE_HASH_FILE = "ANALYSIS_RULE_v4.sha256"
FREEZE_UTC = "2026-12-08T08:32:01Z"  # frozen_at_utc line of ANALYSIS_RULE_v4.sha256
SCENE_MANIFEST = rule_v3.SCENE_MANIFEST  # s1 Scene IDs: listed in both the v3 and the v4 hash file
# s15 Integrity: "the same seven files, AMENDMENT_3.md and this file", in the order of the hash file
RULE_HASHED_FILES = ("ANALYSIS_RULE.md", "ANALYSIS_RULE_v2.md", "AMENDMENT_1.md", "PLAN.md", "AMENDMENT_2.md",
                     "ANALYSIS_RULE_v3.md", AMENDMENT_FILE, RULE_FILE, SCENE_MANIFEST)
# s15 Integrity: ANALYSIS_RULE_v3.sha256 is not edited and keeps verifying (the freeze of the draw record)
V3_RULE_HASH_FILE = rule_v3.RULE_HASH_FILE
V3_RULE_HASHED_FILES = rule_v3.RULE_HASHED_FILES
DRAW_RECORD = "logs/x_draw.json"  # s15 Integrity: made once under version 3.0, used while the v3 file verifies

# ---------------------------------------------------------------- s3 validity: the floor rule
# s3 Inputs [A3]: a pixel whose stored VV and VH values are both at or below -49.9 dB is invalid (VV alone
# under contingent C1), compared on the values as read, before the -50 dB clip.
VALIDITY_FLOOR_DB = -49.9

# ---------------------------------------------------------------- s3 land mask (steps 2 to 4)
LANDMASK_FILL = "nearest_valid_edt"  # s3.2: scipy.ndimage.distance_transform_edt(N, return_indices=True)
# s3.4: Delta = 8.0 dB (Delta_mean for V1 and V3, Delta_VH for V2); the scene has land only if c >= Delta
LANDMASK_MIN_CONTRAST_DB = MappingProxyType({"V1": 8.0, "V2": 8.0, "V3": 8.0})
# s3.4: c = (mu_hi - mu_lo) x 60 / 255 dB (1 dB = 4.25 grey units)
CONTRAST_DB_PER_GREY = rule_v3.GREY_DB_SPAN / rule_v3.GREY_MAX
# s3.4: upper-class share cap passes iff 100 n_hi <= 85 n_val (integers): (85, 100) = (numerator, denominator)
LANDMASK_UPPER_SHARE_CAP = (85, 100)

# ---------------------------------------------------------------- s3 C2-X and contingent C1
# C2-X [A3]: V2 inadmissible iff s_VH > 0.05, evaluated in integers as 20 n_45 > n_valid, where n_45 counts
# the valid pixels whose stored VH value is at or below -45 dB; (1, 20) = (numerator, denominator) of 0.05.
C2X_VH_CLIP0_DB = -45.0
C2X_VH_CLIP0 = (1, 20)
# s3, C1 [A3]: under contingent C1, L is empty for every variant and every scene, and C2-X chooses V1
C1_LANDMASK_EMPTY = True
C1_C2X_CHOICE = "V1"

# ---------------------------------------------------------------- G0-X 8 logged quantities (no rule depends on them)
NEAR_FLOOR_DB = (-49.9, -49.0)  # G0-X 8: pixels whose stored VV and VH values both lie in (-49.9, -49.0] dB

# ---------------------------------------------------------------- s11.13 secondary analysis 13 (descriptive)
FAR_FROM_LAND_M = 5000.0  # ships of T in no-sea units more than 5,000 m from official land (strict)

# ---------------------------------------------------------------- s15 tests
SECTION15_TESTS = tuple(range(1, 22))  # s15: tests (1) to (21) must all pass before real data
SECTION15_SUBCASES = MappingProxyType({21: tuple("abcdefghij")})  # s15 test (21): cases (a) to (j)

# ---------------------------------------------------------------- consistency checks on derived values
for _name, _value, _text in (
    ("RULE_HASHED_FILES[:7]", RULE_HASHED_FILES[:6] + RULE_HASHED_FILES[-1:], V3_RULE_HASHED_FILES),
    ("CONTRAST_DB_PER_GREY", 1.0 / CONTRAST_DB_PER_GREY, 4.25),
    ("LANDMASK_UPPER_SHARE_CAP", LANDMASK_UPPER_SHARE_CAP[0] / LANDMASK_UPPER_SHARE_CAP[1], 0.85),
    ("C2X_VH_CLIP0", C2X_VH_CLIP0[0] / C2X_VH_CLIP0[1], 0.05),
    ("SECTION15_TESTS", SECTION15_TESTS[:-1], rule_v3.SECTION15_TESTS),
):
    if _value != _text:
        raise RuntimeError(f"rule_v4.{_name} = {_value!r} disagrees with the rule ({_text!r})")
del _name, _value, _text
