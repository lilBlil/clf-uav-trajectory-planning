"""实现基于体素可行图导航距离的几何基线。"""

import numpy as np


def act(observation):
    """Take the feasible successor with the smallest remaining navigation distance."""
    distances = np.where(observation.action_mask, observation.navigation_m, np.inf)
    return distances.argmin(axis=1)
