"""
Nothing is re-exported here on purpose: .tools imports roboclaw.agent.tools.base,
which pulls in roboclaw.agent's __init__ (AgentLoop, providers, ...). That's fine
for the main process, but roboclaw.embodied.spot.ros_link.server (running in the
minimal ROS2-only bridge sidecar) only needs .service — an eager re-export here
would drag the whole agent/provider stack into that sidecar for no reason.
Import submodules directly instead, e.g. `from roboclaw.embodied.spot.service
import SpotService` or `from roboclaw.embodied.spot.tools import create_spot_tools`.
"""

