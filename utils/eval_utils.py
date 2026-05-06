import numpy as np


def calculate_success_rate(distance_to_goal_lst, success_threshold=2.0):
    """
    Success Rate (SR): The percentage of navigation episodes in which the robot successfully reaches within a certain distance of the target object.

    """
    success_count = 0
    success_bool = []
    for distance in distance_to_goal_lst:
        if distance < success_threshold:
            success_count += 1
            success_bool.append(True)
        else:
            success_bool.append(False)
    if len(success_bool) == 0:
        print("No success trajectories")
        return 0.0, []
        
    return float(success_count / len(distance_to_goal_lst)), np.array(success_bool)



def calculate_spl(trajectory, goal_location):
    """
    Success weighted by Path Length (SPL): the success rate normalized by the optimal path length, favoring agents that navigate efficiently. Shorter paths are preferred over longer, suboptimal routes.
    """
    pass

def calculate_distance_to_goal(trajectory, goal_location):
    """
    Distance to Goal (DTG): The final distance between the agent and the target object at the end of the navigation episode.
    """
    # print("Goal location: ", goal_location)
    # print("Final trajectory: ", trajectory[-1])
    return float(np.linalg.norm(np.array(trajectory[-1], dtype=np.float32) - np.array(goal_location, dtype=np.float32)))

def detect_oscillation(actions, window=5,min_steps=5):
    
    total_oscillation_count = 0
    if len(actions) < 4:
        return total_oscillation_count
    T = len(actions)
    for t in range(min_steps, T):
        start = max(0, t - window)
        recent_actions = actions[start : t - 1]
        if len(recent_actions) < 4 or len(recent_actions) == 0:
            continue
        # Check for alternating patterns
        oscillation_count = 0
        opposite_pairs = [('A', 'D'), ('D', 'A'), ('Q', 'E'), ('E', 'Q'), ('W', 'S'), ('S', 'W')]
        for i in range(len(recent_actions) - 1):
            pair = (recent_actions[i], recent_actions[i+1])
            if pair in opposite_pairs:
                oscillation_count += 1
        if oscillation_count >= (len(recent_actions) - 1) / 2:
            total_oscillation_count += 1
    return total_oscillation_count

def detect_position_loop_in_trajectory(trajectory, threshold=2.0, window=8, min_steps=8):
    """
    Return True if the agent revisits (within `threshold` meters) a position from the recent `window` steps,
    excluding the immediate previous step.
    """
    # count the number of loops
    loop_count = 0
    traj = np.asarray(trajectory, dtype=np.float32)
    if traj.ndim != 2 or traj.shape[0] < min_steps:
        return loop_count
    T = traj.shape[0]

    for t in range(min_steps, T):
        start = max(0, t - window)
        hist = traj[start : t - 1]
        if hist.shape[0] == 0:
            continue
        dist = np.linalg.norm(traj[t] - hist, axis=1)
        if np.any(dist < threshold):
            loop_count += 1
    return loop_count