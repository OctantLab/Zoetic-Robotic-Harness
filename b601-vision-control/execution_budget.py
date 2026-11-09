"""Public execution clocks: computation budget plus bounded robot/sensor wait."""
MAX_PROGRAM_SECONDS = 120.0
MAX_IO_WAIT_SECONDS = 600.0
WAIT_OPERATIONS = frozenset({'observe', 'move_joints', 'gripper', 'wait_command', 'cancel_command'})


def wall_budget(seconds):
    return float(seconds) + MAX_IO_WAIT_SECONDS
