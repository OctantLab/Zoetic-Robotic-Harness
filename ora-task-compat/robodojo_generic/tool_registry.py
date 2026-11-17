"""Tool registry (T2 step 13). Pure Python.

One row per tool the policy is offered: its definition, where it comes from, which group it belongs to, what it needs
from the backend, and the function that runs it. TaskTools fills the registry in the order it used to build its list, so
the definitions the policy receives are unchanged; the registry adds what was implicit before (group, requirement,
handler) and is written to ``tool-registry.json`` (host file, outside public/).

Groups are for reading, reports and the later grouped switches (T6); no switch reads them yet.
"""
GROUPS = {
    'observe': 'observation', 'artifact_read': 'observation',
    'mark_point': 'depth_geometry', 'geometry_query': 'depth_geometry', 'align_plan': 'depth_geometry',
    'compute': 'compute',
    'move_pose': 'motion', 'move_to': 'motion', 'rotate_wrist': 'motion', 'rotate_pitch': 'motion', 'recover_pose': 'motion',
    'wait_ticks': 'motion', 'set_gripper': 'motion',
    'vision_ground': 'perception_model', 'vision_segment': 'perception_model',
    'grasp_plan': 'grasp_model', 'grasp_execute': 'grasp_model',
    'action_query': 'action_channel', 'action_cancel': 'action_channel',
    'finish_episode': 'episode', 'report_issue': 'episode',
    'reach_map': 'reach', 'surface_pinch': 'thin_object',
    'scene_read': 'scene_direct_read', 'scene_read_all': 'full_information',
    'scene_truth': 'scene_direct_read', 'scene_truth_todos': 'full_information',      # the names until v0.4.43 (older task runs)
    'grasp_and_verify': 'composite', 'carry_to': 'composite', 'place_and_release': 'composite', 'pinch_and_lift': 'composite',
    'end_turn': 'task_events', 'run_program': 'program'}

#: Backend capability a tool cannot work without (backend_protocol.CAPABILITIES). A tool whose capability the backend
#: does not have is not offered.
REQUIRES = {'mark_point': 'depth_camera', 'geometry_query': 'depth_camera', 'align_plan': 'depth_camera',
            'scene_read': 'scene_truth', 'scene_read_all': 'scene_truth', 'scene_truth': 'scene_truth', 'scene_truth_todos': 'scene_truth', 'end_turn': 'scripted_task_events',
            'reach_map': 'kinematics_local', 'surface_pinch': 'kinematics_local'}


class ToolRegistry:
    def __init__(self):
        self._rows = []

    def add(self, definitions, source, handler=None):
        """Append tools in the given order. ``handler(name, arguments)`` runs the tool; None = the default handler."""
        for definition in definitions:
            name = definition['name']
            if any(row['name'] == name for row in self._rows): raise ValueError(f'tool registered twice: {name}')
            self._rows.append({'name': name, 'definition': definition, 'source': source, 'handler': handler})

    def drop(self, names):
        self._rows = [row for row in self._rows if row['name'] not in names]

    def withdraw_unavailable(self, has):
        """Drop every tool whose required capability ``has(capability)`` says the backend lacks; returns what was dropped."""
        gone = [{'name': row['name'], 'requires': REQUIRES[row['name']]} for row in self._rows
                if row['name'] in REQUIRES and not has(REQUIRES[row['name']])]
        self.drop({entry['name'] for entry in gone})
        return gone

    def rewrite(self, function):
        """Replace the definitions by ``function(list of definitions)`` (same tools, same order)."""
        new = function([row['definition'] for row in self._rows])
        if [d['name'] for d in new] != [row['name'] for row in self._rows]: raise ValueError('rewrite changed the tool list')
        for row, definition in zip(self._rows, new): row['definition'] = definition

    def names(self):
        return [row['name'] for row in self._rows]

    def definitions(self):
        return [row['definition'] for row in self._rows]

    def definition(self, name):
        for row in self._rows:
            if row['name'] == name: return row['definition']
        return None

    def handler(self, name):
        for row in self._rows:
            if row['name'] == name: return row['handler']
        return None

    def table(self):
        """Host record: every offered tool with its group, source, requirement and handler name."""
        return [{'name': row['name'], 'group': GROUPS.get(row['name'], 'other'), 'source': row['source'],
                 'requires': REQUIRES.get(row['name']),
                 'handler': getattr(row['handler'], '__name__', None) if row['handler'] else 'default'} for row in self._rows]
