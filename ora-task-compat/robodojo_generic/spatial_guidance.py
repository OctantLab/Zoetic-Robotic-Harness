"""Spatial guidance (user design 2026-11-16): one short paragraph in the opening text; nothing is held, no tool is added.

``--spatial-guidance first``    asks the model to start from the spatial facts every time it reads an observation.
``--spatial-guidance pointer``  only says where spatial information is in this run.

Both end with the same list of sources. The list is made from what this run really offers: no depth line when the
depth camera is off, no scene_read line outside the coordinates-open mode, and only the depth tools that are offered.
The wording is the user's (2026-11-16); the paths are those of the policy workspace. The host records what the model
read as in every run and does not act on it. The switch is its own comparison axis, so the text is sent with --clean too.
"""
LEVELS = ('first', 'pointer')
#: v0.4.47 (user 2026-11-17): a task run with a model that opens spatial information (--privileged-scene-info, and so the
#: full-information feasibility test too) always carries spatial guidance. With no level named the launcher takes this one.
OPEN_COORDINATES_DEFAULT = 'first'
DEPTH_TOOLS = ('mark_point', 'geometry_query', 'align_plan')

FIRST = ('Spatial information first. Every time you read an observation or analyse the situation, start from the spatial facts '
         'before deciding anything else: where each relevant object is, its size and orientation, where the robot\'s grippers '
         'are, what surrounds the target and what is in the way, and the coordinates you will move to. Get these from the '
         'sources listed below, and base each movement on values you obtained after the robot last moved. In your report, '
         'state which values you used and where they came from.\nSources available in this run:')
POINTER = ('Where spatial information is. The following sources give positions, sizes, geometry and coordinates in this run. '
           'Look at them when you need them.')


def _names(names):
    names = ['`%s`' % n for n in names]
    return names[0] if len(names) == 1 else ', '.join(names[:-1]) + ' and ' + names[-1]


def sources(depth, offered):
    """The source lines of one run. depth: the depth camera is on; offered: names of the tools this run offers."""
    offered = set(offered)
    lines = ['Camera images and calibration: `/observations/latest.json` names the current observation folder; each of '
             '`head`, `left_wrist` and `right_wrist` in it has `rgb.jpg`, and each camera\'s intrinsics and pose are in its `calibration.json`.']
    if depth:
        tools = [n for n in DEPTH_TOOLS if n in offered]
        line = 'Depth (metres, per pixel): `depth.npz` (key `depth`) next to each camera\'s image'
        if tools: line += '; the tool%s %s return%s 3D points from it' % ('' if len(tools) == 1 else 's', _names(tools), 's' if len(tools) == 1 else '')
        lines.append(line + '.')
    if 'scene_read' in offered:                 # the tool was called scene_truth until v0.4.43
        lines.append('Object poses and sizes from the simulator: the tool `scene_read`.')
    lines.append('The robot itself: joint and gripper readings under `proprioception` in each observation\'s `packet.json`; '
                 'URDF and meshes in `/robot/design`.')
    lines.append('Results of your earlier actions: `previous_tool_results` in each prompt and `/history/round-NNNN.json` (list in `/history/index.json`).')
    return lines


def text(level, depth, offered):
    if level not in LEVELS: raise ValueError('spatial guidance level must be one of %s' % (LEVELS,))
    return (FIRST if level == 'first' else POINTER) + '\n' + '\n'.join('* ' + l for l in sources(depth, offered))


def level_for_launch(asked, open_coordinates, with_model=True):
    """(level, set_by) for one launch. asked: the level named on the command line or None; open_coordinates: the run
    offers scene_read; with_model: a mode that calls the model. A named level always stands. set_by is 'command_line',
    'default_with_open_coordinates' or None (guidance off: sensors-only runs that name no level, and checks without a model)."""
    if asked:
        if asked not in LEVELS: raise ValueError('spatial guidance level must be one of %s' % (LEVELS,))
        return asked, 'command_line'
    if open_coordinates and with_model: return OPEN_COORDINATES_DEFAULT, 'default_with_open_coordinates'
    return None, None


def for_tools(tools):
    """The paragraph of this run, or None when the switch is off."""
    level = tools.session.config.get('spatial_guidance')
    if not level: return None
    return text(level, tools.session.config.get('depth_camera') is not False, {d['name'] for d in tools.definitions()})
