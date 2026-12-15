#!/usr/bin/env python3
"""Fit the two numbers of the painted-line colour threshold (estimate.line_mask) on the TRAINING frames.

The training target is the painted edge line projected into the image from the sim's centreline (oracle_edges.EdgeGeometry /
project: the same strips view.ts draws, |lat| = halfWidth - 0.55, 0.16 m wide), used only here to pick thresholds, never by the
estimator. Score = F1 of line pixels, dilated by 1 px, over the rows of the 5.4..25 m band. Writes results/models/line.json."""
from __future__ import annotations

import json
import sys

import cv2
import numpy as np

from common import DATA, JOB, OUT, load_sim, rig_numbers, row_for_depth
from estimate import line_mask


def line_truth(world, car, cam, geom, oe):
    img = np.zeros((cam.height, cam.width), np.uint8)
    for inner, outer in geom.sides:
        uvi, di = oe.project(inner, car, cam); uvo, do = oe.project(outer, car, cam)
        near = np.hypot(geom.centre[:, 0] - car.x, geom.centre[:, 1] - car.z) < 60
        for a in np.nonzero(near)[0]:
            b = (a + 1) % len(near)
            ds = (di[a], di[b], do[b], do[a])
            if min(ds) < 0.3 or max(ds) > 60:
                continue
            quad = np.array([uvi[a], uvi[b], uvo[b], uvo[a]]) + 0.5
            cv2.fillPoly(img, [np.round(quad).astype(np.int32)], 1)
    return img


def main():
    ms, world, renderer, cam, pg = load_sim()
    import oracle_edges as oe
    rig = rig_numbers(cam)
    geom = oe.EdgeGeometry(world, 0.16)
    rows = [json.loads(x) for x in (DATA / "train" / "poses.jsonl").read_text().splitlines()][:120]
    v0, v1 = int(row_for_depth(rig, 25.0)), 511
    data = []
    for r in rows:
        car = pg.make_car(world, r["i"], r["lat"], r["head"], 4.0)
        t = line_truth(world, car, cam, geom, oe)[v0:v1 + 1]
        img = cv2.imread(str(DATA / "train" / f"f{r['k']:03d}.png"))
        data.append((img, t))
    best = None
    for tw in range(140, 251, 10):
        for th in range(5, 61, 5):
            tp = fp = fn = 0
            for img, t in data:
                m = line_mask(img, tw, th)[v0:v1 + 1]
                td = cv2.dilate(t, np.ones((3, 3), np.uint8)); md = cv2.dilate(m, np.ones((3, 3), np.uint8))
                tp += int((m & td).sum()); fp += int((m & (1 - td)).sum()); fn += int((t & (1 - md)).sum())
            f1 = 2 * tp / max(2 * tp + fp + fn, 1)
            if best is None or f1 > best[0]:
                best = (f1, tw, th, tp, fp, fn)
    out = dict(f1=best[0], thr_white=best[1], thr_tophat=best[2], tp=best[3], fp=best[4], fn=best[5], frames=len(data))
    (OUT / "models").mkdir(parents=True, exist_ok=True)
    (OUT / "models" / "line.json").write_text(json.dumps(out, indent=1))
    print(out)


if __name__ == "__main__":
    main()
