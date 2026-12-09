"""Support point and signed floor clearance of a sphere or ellipsoid cap."""

import mujoco
import numpy as np


def cap_floor_point(model, data, tip, floor):
    radius = model.geom_size[tip]
    if model.geom_type[tip] == mujoco.mjtGeom.mjGEOM_SPHERE:
        radius = np.full(3, radius[0])
    normal = data.geom_xmat[floor].reshape(3, 3)[:, 2]
    shape = data.geom_xmat[tip].reshape(3, 3) * radius
    outward = shape @ (shape.T @ normal)
    return data.geom_xpos[tip] - outward / np.sqrt(normal @ outward)


def cap_floor_clearance(model, data, tip, floor):
    normal = data.geom_xmat[floor].reshape(3, 3)[:, 2]
    return float((cap_floor_point(model, data, tip, floor) - data.geom_xpos[floor]) @ normal)
