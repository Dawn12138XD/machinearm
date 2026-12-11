"""Pixel centers -> quality gates -> optical XYZ -> world XYZ."""
import numpy as np


def triangulate(left, right, intrinsics, baseline, quality, *, sphere_radius_m=0.0):
    u, v = left
    ur, vr = right
    if not np.isfinite([u, v, ur, vr]).all():
        return None, None, None, ["NONFINITE_PIXEL"]
    disparity, residual = u - ur, abs(v - vr)
    reasons = []
    if disparity <= quality["disparity_min_px"]:
        reasons.append("LOW_DISPARITY")
    if residual > quality["vertical_residual_max_px"]:
        reasons.append("EPIPOLAR_REJECT")
    if reasons:
        return None, disparity, residual, reasons
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    box_z = fx * baseline / disparity
    # For a sphere, the ideal silhouette shifts both box centers by the same
    # perspective scale. It cancels in X/Y, and Z solves box_z = Z - r²/Z.
    z = (box_z + np.hypot(box_z, 2 * sphere_radius_m)) / 2
    if not quality["depth_range_m"][0] <= z <= quality["depth_range_m"][1]:
        return None, disparity, residual, ["DEPTH_RANGE"]
    return np.array([(u - intrinsics[0, 2]) * box_z / fx,
                     (v - intrinsics[1, 2]) * box_z / fy, z]), disparity, residual, []
