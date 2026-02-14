import numpy as np

def build_world_points():
    # ===== Court geometry in METERS (from your diagram) =====
    L = 45.0         # field length (x)
    W = 25.0         # field width  (y)

    HALF_L = L / 2.0     # 22.5
    HALF_W = W / 2.0     # 12.5

    BOX_DEPTH = 7.0      # penalty box depth from goal line
    BOX_Y_TOP = 7.0
    BOX_Y_BOT = 18.0
    BOX_Y_MID = (BOX_Y_TOP + BOX_Y_BOT) / 2.0  # 12.5

    GOAL_DEPTH = 2.0
    GOAL_Y_TOP = 11.0
    GOAL_Y_BOT = 14.0

    # x positions
    X_LEFT = 0.0
    X_BOX_L = BOX_DEPTH              # 7
    X_BOX_R = L - BOX_DEPTH          # 38
    X_RIGHT = L
    X_GOAL_L_OUT = -GOAL_DEPTH       # -2
    X_GOAL_R_OUT = L + GOAL_DEPTH    # 47

    # ===== World points (x,y,z) =====
    WP = {
        # Field corners + midline
        1:  (X_LEFT, 0.0,    0.0),
        14: (HALF_L, 0.0,    0.0),
        15: (X_RIGHT,0.0,    0.0),

        11: (X_LEFT, W,      0.0),
        12: (HALF_L, W,      0.0),
        25: (X_RIGHT,W,      0.0),

        13: (HALF_L, HALF_W, 0.0),

        # Left penalty box
        2: (X_LEFT,  BOX_Y_TOP, 0.0),
        3: (X_BOX_L, BOX_Y_TOP, 0.0),
        4: (X_BOX_L, BOX_Y_MID, 0.0),  # point on the vertical line (assumed mid)
        5: (X_BOX_L, BOX_Y_BOT, 0.0),
        6: (X_LEFT,  BOX_Y_BOT, 0.0),

        # Left goal footprint (outside field)
        7:  (X_LEFT,      GOAL_Y_TOP, 0.0),   # inner top
        10: (X_LEFT,      GOAL_Y_BOT, 0.0),   # inner bottom
        8:  (X_GOAL_L_OUT,GOAL_Y_TOP, 0.0),   # outer top
        9:  (X_GOAL_L_OUT,GOAL_Y_BOT, 0.0),   # outer bottom

        # Right penalty box
        16: (X_RIGHT, BOX_Y_TOP, 0.0),
        17: (X_BOX_R, BOX_Y_TOP, 0.0),
        18: (X_BOX_R, BOX_Y_MID, 0.0),  # assumed mid
        19: (X_BOX_R, BOX_Y_BOT, 0.0),
        20: (X_RIGHT, BOX_Y_BOT, 0.0),

        # Right goal footprint (outside field)
        24: (X_RIGHT,     GOAL_Y_TOP, 0.0),   # inner top
        21: (X_RIGHT,     GOAL_Y_BOT, 0.0),   # inner bottom
        23: (X_GOAL_R_OUT,GOAL_Y_TOP, 0.0),   # outer top
        22: (X_GOAL_R_OUT,GOAL_Y_BOT, 0.0),   # outer bottom
    }

    return WP


WORLD = build_world_points()
print("WORLD[1] =", WORLD[1], "WORLD[25] =", WORLD[25])
