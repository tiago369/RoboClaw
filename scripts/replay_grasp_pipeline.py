#!/usr/bin/env python3
"""Replays a captured segmented point cloud through the LIVE Contact
GraspNet service and RoboClaw's own grasp-correction math
(GraspTrajectoryPlanner), without needing the real Spot robot connected
and without spending Gemini's 20-requests/day segmentation quota on a
fresh capture.

Two saved artifacts feed this:
  - contact_ws/src/grasp_pipeline/captures/last_segmented_cloud.npz
    (written by gemini_segmentation.py's _save_last_segmented_cloud on the
    real robot -- the exact cloud that reaches Contact GraspNet)
  - ~/.roboclaw/debug/last_grasp_debug.npz (written by
    GraspTrajectoryPlanner._write_debug_visualization on the real robot --
    carries the camera->body TF used that run, since there's no live robot
    TF to look up here)

Run directly on the HOST (not in any container): contact_ws/install and
this repo's own source are both plain filesystem paths there, and the
host is already on the same ROS2 graph as both containers
(ROS_DOMAIN_ID=22 + rmw_zenoh_cpp, matching contact_ws/entrypoint.sh and
docker-compose.yml's x-common-config, reachable because everything uses
network_mode: host) -- no new mounts, image rebuilds, or container
changes needed to reach contact_graspnet_service running inside
curobo_container:

    source /opt/ros/humble/setup.bash
    source ~/tiago_projects/contact_ws/install/setup.bash
    python3 scripts/replay_grasp_pipeline.py

Requires curobo_container's contact_graspnet_node to be up and reachable.
GraspNet itself needs no robot connection -- but this does NOT cover
cu_robo_service (plan_trajectory)'s reachability check, since cu_robo_node
derives its start_state from the real robot's live TF (body->hand); that
step still needs the robot connected.

GraspTrajectoryPlanner is imported live from source here, not
reimplemented or copied -- edit roboclaw/embodied/spot/grasp_trajectory.py
and rerun this script to see the effect of a tuning change immediately,
no image rebuild in between.
"""
import argparse
import os
import sys
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from roboclaw.embodied.spot.grasp_trajectory import GraspTrajectoryPlanner  # noqa: E402

DEFAULT_CLOUD_PATH = os.path.expanduser(
    "~/tiago_projects/contact_ws/src/grasp_pipeline/captures/last_segmented_cloud.npz"
)
DEFAULT_TRANSFORM_PATH = os.path.expanduser("~/.roboclaw/debug/last_grasp_debug.npz")
GRASPNET_SERVICE_TIMEOUT_S = 300.0  # matches SpotService.generate_grasps' default


def _build_cloud_msg(points: np.ndarray, frame_id: str):
    from sensor_msgs_py import point_cloud2
    from std_msgs.msg import Header
    import rclpy.clock

    header = Header()
    header.frame_id = frame_id
    header.stamp = rclpy.clock.Clock().now().to_msg()
    return point_cloud2.create_cloud_xyz32(header, points.astype(np.float32))


def _load_transform(path: str, expected_frame: str):
    from geometry_msgs.msg import TransformStamped

    identity = TransformStamped()
    identity.transform.rotation.w = 1.0

    if not os.path.exists(path):
        print(
            f"WARNING: no saved transform at {path} -- using identity "
            f"(treats camera frame as body frame). Position/orientation "
            f"numbers below won't reflect the real hand->body offset. Run "
            f"the real pipeline once (plan_trajectory) to populate this file."
        )
        return identity

    data = np.load(path, allow_pickle=True)
    if "transform_translation" not in data:
        print(
            f"WARNING: {path} predates the saved-transform fix -- using "
            f"identity. Run the real pipeline once with the current "
            f"grasp_trajectory.py to refresh it."
        )
        return identity

    if "transform_source_frame" in data:
        saved_frame = str(data["transform_source_frame"].item())
        if saved_frame != expected_frame:
            print(
                f"WARNING: saved transform was captured for frame "
                f"'{saved_frame}', but the replayed cloud is in "
                f"'{expected_frame}'. They should normally be the same "
                f"camera frame -- double check both captures came from a "
                f"comparable setup before trusting body-frame numbers."
            )

    tx, ty, tz = data["transform_translation"]
    qx, qy, qz, qw = data["transform_quat_xyzw"]
    t = TransformStamped()
    t.transform.translation.x = float(tx)
    t.transform.translation.y = float(ty)
    t.transform.translation.z = float(tz)
    t.transform.rotation.x = float(qx)
    t.transform.rotation.y = float(qy)
    t.transform.rotation.z = float(qz)
    t.transform.rotation.w = float(qw)
    return t


def _call_graspnet(points: np.ndarray, frame_id: str):
    import rclpy
    from grasp_pipeline_interfaces.srv import Graspnet

    rclpy.init()
    node = rclpy.create_node("replay_grasp_pipeline")
    try:
        client = node.create_client(Graspnet, "contact_graspnet_service")
        if not client.wait_for_service(timeout_sec=GRASPNET_SERVICE_TIMEOUT_S):
            raise RuntimeError(
                "contact_graspnet_service did not respond -- is "
                "contact_graspnet_node running inside curobo_container?"
            )

        req = Graspnet.Request()
        req.points = _build_cloud_msg(points, frame_id)

        future = client.call_async(req)
        rclpy.spin_until_future_complete(node, future, timeout_sec=GRASPNET_SERVICE_TIMEOUT_S)
        if future.result() is None:
            raise RuntimeError("contact_graspnet_service call failed or timed out")
        return future.result().grasp_poses
    finally:
        node.destroy_node()
        rclpy.shutdown()


def _print_pose_summary(label: str, poses) -> None:
    print(f"-- {label} ({len(poses)}) --")
    for i, p in enumerate(poses):
        print(
            f"  [{i}] pos=({p.position.x:.4f}, {p.position.y:.4f}, {p.position.z:.4f}) "
            f"quat=({p.orientation.x:.4f}, {p.orientation.y:.4f}, "
            f"{p.orientation.z:.4f}, {p.orientation.w:.4f})"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cloud", default=DEFAULT_CLOUD_PATH,
                         help="Saved segmented cloud (default: %(default)s)")
    parser.add_argument("--transform", default=DEFAULT_TRANSFORM_PATH,
                         help="Saved camera->body transform (default: %(default)s)")
    args = parser.parse_args()

    if not os.path.exists(args.cloud):
        print(
            f"No saved segmented cloud at {args.cloud}. Run a real "
            f"segment_object() first (gemini_segmentation.py saves it "
            f"automatically) before replaying."
        )
        return 1

    data = np.load(args.cloud, allow_pickle=True)
    points = data["points"]
    query = str(data["query"].item())
    frame_id = str(data["frame_id"].item())
    print(f"Loaded {len(points)} points for '{query}' in frame '{frame_id}' from {args.cloud}")

    grasp_poses = _call_graspnet(points, frame_id)
    if not grasp_poses.poses:
        print("Contact GraspNet returned no candidates for this cloud.")
        return 1
    _print_pose_summary("Raw GraspNet candidates (native/camera frame)", grasp_poses.poses[:5])

    transform = _load_transform(args.transform, frame_id)

    cloud_msg = _build_cloud_msg(points, frame_id)
    fake_svc = types.SimpleNamespace(_last_segmented_points=cloud_msg, _last_grasp_poses=grasp_poses)
    planner = GraspTrajectoryPlanner(fake_svc)

    object_avg_z = planner._object_average_z()
    print(f"\nobject_avg_z (native/camera frame): {object_avg_z}")

    corrected_poses = planner._corrected_candidates(transform, object_avg_z)
    _print_pose_summary("RoboClaw-corrected candidates (body frame)", corrected_poses)

    planner._write_debug_visualization(transform, corrected_poses)
    print(
        "\nWrote ~/.roboclaw/debug/last_grasp_debug.npz -- inspect this "
        "replay with scripts/../scratchpad show_grasp_debug.py-style "
        "Open3D viewer (points_body/raw_poses_body/corrected_poses_body)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
