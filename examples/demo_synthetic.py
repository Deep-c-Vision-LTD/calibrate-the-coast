"""The screen and its calibration from start to finish, on made-up scenes (no radar data needed).

    python examples/demo_synthetic.py

Each made-up scene has two channels (VV and VH, in dB, 10 m pixels), speckled sea, land on one side and a few ships.
The ships near the land are drawn fainter ON PURPOSE. So the output shows how the method works; it says nothing about
real scenes. The numbers of the letter come from xView3-SAR and cannot be reproduced with this file.

Steps, in the order of the computation:
  1. land mask from the image itself (Section II-A)      xview3.make_valid, xmask.land_mask_v4
  2. CFAR score of every 800 x 800 pixel sub-image       xcfar.block_max_x3, xcfar.cfar_cells
  3. group: near the coast (within 2 km) or open sea     xmask.groups_rule_b
  4. threshold for a 5% miss target, equation (2)        calibrate.crc
  5. test at locations that did not set the threshold    xcalibrate.design_location_out
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sarscreen import calibrate, rule_v3, xcalibrate, xcfar, xmask, xview3  # noqa: E402
from sarscreen.xtypes import SceneGeometry  # noqa: E402

TARGET = 0.05
N_LOCATIONS, SCENES_PER_LOCATION = 12, 2
H, W, LAND_COLS = 3200, 4800, 480  # pixels: 4 x 6 sub-images, land in the last 4.8 km
FAINT, BRIGHT = (-9.0, 2.5), (-3.0, 2.5)  # mean and spread of the ships' VV level in dB (coast, open sea)


def made_up_scene(rng):
    """Planes in dB, the true land blocks (they stand in for the official land layer) and the ship positions."""
    speckle = rng.gamma(4.4, 1 / 4.4, (2, H, W))
    db = 10 * np.log10(speckle) + np.array([-18.0, -25.0])[:, None, None]
    db[:, :, W - LAND_COLS:] += 17.0
    ships = []
    for col0 in range(0, W, 800):
        for row0 in range(0, H, 800):
            if rng.random() < 0.5:
                r = row0 + int(rng.integers(60, 740))
                c = min(col0 + int(rng.integers(60, 740)), W - LAND_COLS - 60)
                coast = c // 800 >= (W - LAND_COLS - 200) // 800
                level = rng.normal(*(FAINT if coast else BRIGHT))
                db[0, r - 1:r + 2, c - 4:c + 5] = level
                db[1, r - 1:r + 2, c - 4:c + 5] = level - 7.0
                ships.append((r, c))
    land = np.zeros((H // 16, W // 16), dtype=bool)
    land[:, (W - LAND_COLS) // 16:] = True
    return db[0].astype(np.float32), db[1].astype(np.float32), land, ships


def screen(vv, vh, land):
    """Score and group of every sub-image. Score +inf: always kept. Score -inf: no sea, skipped."""
    geom = SceneGeometry(scene_id="demo", split="validation", H=vv.shape[0], W=vv.shape[1],
                         geotransform=(500000.0, 10.0, 0.0, 5000000.0, 0.0, -10.0), epsg=32633)
    xview3.make_valid(vv, vh)
    grid = xview3.validity_grid(vv, geom, vh=vh)
    planes, weights = xmask.variant_source("V1")
    use = {"vv": vv, "vh": vh}
    grey = xmask.grey_values(xview3.block_sums([use[p] for p in planes], weights, geom), grid.valid_count)
    mask = xmask.land_mask_v4(grey, grid.N, "V1")
    cells = xcfar.cfar_cells(xcfar.block_max_x3(vv, vh, geom, ("max",)), mask.L, grid.N, geom)
    return cells.scores["CFAR"], xmask.groups_rule_b(land, geom)


def main():
    rng = np.random.default_rng(0)
    scene, score, group, n_ships, location = [], [], [], [], {}
    for k in range(N_LOCATIONS * SCENES_PER_LOCATION):
        vv, vh, land, ships = made_up_scene(rng)
        s, g = screen(vv, vh, land)
        count = np.zeros(s.shape, dtype=np.int64)
        for r, c in ships:
            count[r // 800, c // 800] += 1
        location[k] = 1 + k // SCENES_PER_LOCATION
        scene.append(np.full(s.size, k))
        score.append(s.ravel())
        group.append(g.ravel())
        n_ships.append(count.ravel())
    units = calibrate.Units(*(np.concatenate(x) for x in (scene, score, group, n_ships)))
    grid = rule_v3.threshold_grid("CFAR")
    names = {rule_v3.GROUP_OPEN: "open sea", rule_v3.GROUP_COASTAL: "near the coast"}
    print("MADE-UP DATA: the numbers show the method, not the performance on real scenes.")
    print(f"{units.score.size} sub-images, {N_LOCATIONS} locations, target {TARGET:.0%} missed\n")
    print(f"{'':22}{'missed (%)':>28}{'kept (%)':>28}\n{'thresholds':22}" + 2 * f"{names[0]:>12}{names[1]:>16}")
    for label, separate in (("one", False), ("separate", True)):
        folds = xcalibrate.design_location_out(units, location, sorted(location), TARGET, grid, groupwise=separate)
        kept = np.zeros(units.score.size, dtype=bool)
        for f in folds:
            kept[f.eval_idx] = f.keep  # keep if the score reaches the threshold of the sub-image's group
        counted = (units.n_ships > 0) & ~np.isposinf(units.score)  # always-kept sub-images are left out
        miss = [100 * np.mean(~kept[counted & (units.group == g)]) for g in names]
        keep = [100 * np.mean(kept[units.group == g]) for g in names]
        print(f"{label:22}{miss[0]:12.1f}{miss[1]:16.1f}{keep[0]:12.1f}{keep[1]:16.1f}")
    return units


if __name__ == "__main__":
    main()
