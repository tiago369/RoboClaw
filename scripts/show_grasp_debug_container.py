#!/usr/bin/env python3
"""Open3D viewer for last_grasp_debug.npz, shown in the point cloud's own
NATIVE (gripper camera) frame -- not body frame. last_grasp_debug.npz saves
everything already transformed to body frame (that's what plan_trajectory
actually needs), so this inverts the saved camera->body transform to get
back to the frame the camera itself, and GraspNet, actually operate in. In
that frame the gripper camera sits at the origin by construction -- drawn
explicitly so it's directly visible, not something to take on faith.
Blocking -- close the window to exit.
"""
import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation as ScipyRotation

data = np.load("/tmp/last_grasp_debug.npz", allow_pickle=True)
points_body = data["points_body"]
raw_poses_body = data["raw_poses_body"]
corrected_poses_body = data["corrected_poses_body"]
t = data["transform_translation"]
q = data["transform_quat_xyzw"]  # camera(native) -> body

# native -> body was: p_body = R.apply(p_native) + t
R = ScipyRotation.from_quat(q)
R_inv = R.inv()


def to_native_point(p_body):
    return R_inv.apply(np.array(p_body) - t)


def to_native_rot(rot_body: ScipyRotation) -> ScipyRotation:
    return R_inv * rot_body


# cu_robo_node applies _GRIPPER_FRAME_FIX to the quaternion RoboClaw sends
# (corrected_poses_body's orientation) to get the achieved Spot-frame
# orientation -- see grasp_trajectory.py's _fused_orientation.
_GRIPPER_FRAME_FIX = ScipyRotation.from_euler("y", -90, degrees=True)

# corrected_poses_body's position is the WRIST target, offset
# _SPOT_GRIPPER_DEPTH_M (0.17m) back along the fixed straight-down (body
# frame) approach direction from where the fingers actually land.
_SPOT_GRIPPER_DEPTH_M = 0.17
_APPROACH_DIR_BODY = np.array([0.0, 0.0, -1.0])


def pose_frame(position, rot: ScipyRotation, size):
    """Per-axis colored frame (Open3D default: X=red, Y=green, Z=blue) --
    deliberately NOT painted a single flat color, since that would hide
    which axis is the approach direction.
    """
    frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=size)
    frame.rotate(rot.as_matrix(), center=(0, 0, 0))
    frame.translate(position)
    return frame


def marker_sphere(position, color, radius):
    """Flat-colored sphere at a frame's origin, so raw vs corrected is
    distinguishable by color/size at a glance (axis-frame size alone is
    easy to miss when candidates nearly overlap).
    """
    sphere = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
    sphere.translate(position)
    sphere.paint_uniform_color(color)
    return sphere


_RAW_COLOR = [1.0, 0.55, 0.0]  # orange
_CORRECTED_COLOR = [1.0, 0.0, 1.0]  # magenta


geometries = []

pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(np.array([to_native_point(p) for p in points_body]))
pcd.paint_uniform_color([0.6, 0.6, 0.6])
geometries.append(pcd)

# Synthetic floor grid contact_graspnet_node appended before inference
# (see contact_graspnet_node.py's _add_synthetic_floor) -- dumped to
# /tmp/last_synthetic_floor.npy for this diagnostic, already in the
# camera's native frame (no transform needed, unlike points_body above).
import os
_floor_path = "/tmp/last_synthetic_floor.npy"
if os.path.exists(_floor_path):
    floor_points = np.load(_floor_path)
    floor_pcd = o3d.geometry.PointCloud()
    floor_pcd.points = o3d.utility.Vector3dVector(floor_points)
    floor_pcd.paint_uniform_color([0.2, 0.6, 1.0])
    geometries.append(floor_pcd)

# The gripper camera's own frame -- origin, by construction, in its own
# point cloud's native frame.
geometries.append(pose_frame((0, 0, 0), ScipyRotation.identity(), size=0.1))

# Raw GraspNet candidates: their position/orientation in raw_poses_body
# were produced by a PURE rotate+translate of the original native-frame
# candidate (see _write_debug_visualization), so inverting recovers them
# exactly -- no approximation.
for x, y, z, qx, qy, qz, qw in raw_poses_body:
    native_pos = to_native_point((x, y, z))
    native_rot = to_native_rot(ScipyRotation.from_quat([qx, qy, qz, qw]))
    geometries.append(pose_frame(native_pos, native_rot, size=0.04))
    geometries.append(marker_sphere(native_pos, _RAW_COLOR, radius=0.006))

# Corrected candidates: recover the achieved Spot-frame wrist pose, offset
# to the fingertip contact point (both in body frame, where the fixed
# approach direction and _GRIPPER_FRAME_FIX are defined), THEN convert to
# native frame for display.
for x, y, z, qx, qy, qz, qw in corrected_poses_body:
    wrist_body = np.array([x, y, z])
    contact_body = wrist_body + _SPOT_GRIPPER_DEPTH_M * _APPROACH_DIR_BODY
    achieved_rot_body = ScipyRotation.from_quat([qx, qy, qz, qw]) * _GRIPPER_FRAME_FIX

    native_pos = to_native_point(contact_body)
    native_rot = to_native_rot(achieved_rot_body)
    geometries.append(pose_frame(native_pos, native_rot, size=0.07))
    geometries.append(marker_sphere(native_pos, _CORRECTED_COLOR, radius=0.01))

print(
    f"{len(points_body)} points, gripper camera frame at (0,0,0), "
    f"{len(raw_poses_body)} smaller raw candidate frames (orange spheres), "
    f"{len(corrected_poses_body)} larger corrected/contact-point frames "
    "(magenta spheres) -- all in the camera's own native frame.\n"
    "Axis convention differs between the two: raw frames are GraspNet's "
    "native Panda convention (approach = local +Z, blue axis); corrected "
    "frames are Spot's arm_link_wr1 convention (approach = local +X, red "
    "axis) -- the gripper-opening axis (Y, green) is the only one shared "
    "unchanged across the remap. Close the window to exit."
)
o3d.visualization.draw_geometries(
    geometries,
    window_name="RoboClaw: native (camera) frame -- camera at origin",
)
