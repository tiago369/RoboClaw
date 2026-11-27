"""
failures.py
============
Taxonomy of Spot failure modes.

Mirrors the 9 failure categories from the RWTH Aachen thesis (main.md,
S4.4.1) so callers — the LLM, the recovery loop in agent/loop.py, episodic
memory — can reason about *why* a Spot tool failed systematically, instead
of string-matching ad-hoc error text.
"""
from __future__ import annotations


class FailureCategory:
    PLANNING = "planning"                  # cuRobo/arm motion could not find or execute a trajectory
    GRASP = "grasp"                        # closing the gripper on the target failed
    PLACE = "place"                        # releasing/placing the held object failed
    SEGMENTATION = "segmentation"          # target object not found in the segmented point cloud
    IMAGE_CAPTURE = "image_capture"        # camera topic has no data
    GRASP_PROCESSING = "grasp_processing"  # Contact GraspNet produced no viable grasp
    TIMEOUT = "timeout"                    # a ROS2 node/service did not respond within its time limit
    OUT_OF_BOUNDS = "out_of_bounds"        # navigate_to_pose target outside the configured
                                            # safety geofence (spot.safety in spot_manifest.json,
                                            # enforced in SpotService.navigate_to_pose — see
                                            # safety_guard.py)
    TASK_INCOMPLETE = "task_incomplete"    # every tool reported success, but task-level visual
                                            # verification found the objective wasn't actually met
    LOCALIZATION = "localization"          # laser scan does not match the map (robot mislocalized):
                                            # base motion refused, or Nav2 "succeeded" at the wrong
                                            # place — see navigation.py / localization_monitor.py


ALL_CATEGORIES = [
    FailureCategory.PLANNING,
    FailureCategory.GRASP,
    FailureCategory.PLACE,
    FailureCategory.SEGMENTATION,
    FailureCategory.IMAGE_CAPTURE,
    FailureCategory.GRASP_PROCESSING,
    FailureCategory.TIMEOUT,
    FailureCategory.OUT_OF_BOUNDS,
    FailureCategory.TASK_INCOMPLETE,
    FailureCategory.LOCALIZATION,
]
