"""Host preflight for the loaded RoboDojo tic-tac-toe opponent controls."""
from collections import Counter

from formal_io import save


def require_compatible_opponent(environment, evidence_dir):
    manager = environment.robot_manager
    robot = manager.get_robot_by_arm_name('support_arm0')
    articulation = manager.robot_key[manager.robot_list.index(robot)]
    channels = {
        'arm': (robot.arm_joint_indices, robot.arm_joints_name),
        'eef': (robot.gripper_joint_indices, robot.gripper_joints_name),
    }
    mapping = {}
    errors = []
    for key, (indices, declared) in channels.items():
        names = [articulation.joint_names[int(i)] for i in indices]
        mapping[key] = names
        if not names or names != list(declared) or len(set(names)) != len(names):
            errors.append(f'{key}: configured joint order differs from articulation binding')

    shapes = Counter()
    total = 0
    invalid = []
    grid = environment.traj
    if len(grid) != 4 or any(len(row) != 9 for row in grid):
        errors.append('opponent trajectory table must cover four pieces and nine cells')
    for piece, row in enumerate(grid):
        for cell, command in enumerate(row):
            frames = set()
            compatible = True
            for channel in channels:
                for field in ('position', 'velocity'):
                    shape = tuple(command[channel][field].shape)
                    compatible &= len(shape) == 2 and shape[0] > 0 and shape[-1] == len(mapping[channel])
                    if len(shape) == 2:
                        frames.add(shape[0])
                        shapes[(channel, field, shape[-1])] += 1
            if len(frames) == 1:
                total += next(iter(frames))
            if not compatible or len(frames) != 1:
                invalid.append([piece, cell])
    if invalid:
        errors.append(f'{len(invalid)} trajectory entries mismatch the bound joint widths or frame counts')
    report = {'task': 'play_tic_tac_toe', 'opponent': robot.robot_name, 'joint_bindings': mapping,
              'layout': environment.harness_loaded_layout_id, 'template_count': sum(map(len, grid)),
              'trajectory_rows': total, 'arrays_by_width': [
                  {'channel': c, 'field': f, 'width': w, 'arrays': n}
                  for (c, f, w), n in sorted(shapes.items())],
              'incompatible_piece_cell_pairs': invalid, 'errors': errors, 'compatible_shape_and_binding': not errors}
    save(evidence_dir / 'private-opponent-trajectory-check.json', report)
    if errors:
        raise RuntimeError(f'Scripted opponent {robot.robot_name} trajectory preflight failed: ' + ', '.join(errors))
    return report
