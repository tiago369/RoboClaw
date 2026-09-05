"""
ros_link — local HTTP link between the main RoboClaw process and the
ROS2-version-matched SpotService running in the `roboclaw-ros-bridge`
sidecar container.

See server.py / client.py docstrings for why this split exists: the real
Spot driver's rmw_zenoh_cpp version is tied to whatever ROS2 distro it was
built against, and rmw_zenoh_cpp does not guarantee wire compatibility
across versions. Rather than force the whole roboclaw-ai process onto the
driver's ROS2 distro/Python version, only the small ROS2-facing surface
(SpotService) runs there; everything else talks to it over plain HTTP.
"""
from __future__ import annotations
