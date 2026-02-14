"""
Compatibility entrypoint for legacy command usage.

All trajectory plotting/tracking logic is maintained in `tracking3D.py`.
"""

from tracking3D import *  # noqa: F401,F403


if __name__ == "__main__":
    track_ball_pf_3D()
