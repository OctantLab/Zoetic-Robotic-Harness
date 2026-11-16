"""Required reading (v0.4.36, user 2026-11-16): an option of a task run in which a tool call that moves the robot is
run only when the model has received a reading taken after the robot last moved.

``--require-read depth``  the reading is a successful call of a depth tool (mark_point, geometry_query, align_plan);
``--require-read scene``  the reading is a successful scene_truth call (coordinates-open mode only).

Tool calls of one reply run in order and their results reach the model with the next round. So the state is read once
at the start of a reply: its moving calls are run when, at that moment, a reading has been made since the last moving
call (the model has that result in front of it). A reading made earlier in the same reply does not open the moving calls
of that reply, because the model has not seen it yet; it opens those of the next round. Inside run_program the program's
own calls are not gated (the program reads the results itself); they update the state like any other call.

The host only checks that the reading was made. Whether the model uses it is not checked. Pure Python.
"""
KINDS = {'depth': ('mark_point', 'geometry_query', 'align_plan'), 'scene': ('scene_truth',)}
WORD = {'depth': 'depth', 'scene': 'scene'}
#: Tools that move the robot. wait_ticks, end_turn, grasp_plan and reach_map move nothing and are not gated.
MOVING = ('move_pose', 'move_to', 'rotate_wrist', 'rotate_pitch', 'recover_pose', 'set_gripper', 'grasp_execute',
          'surface_pinch', 'grasp_and_verify', 'carry_to', 'place_and_release', 'pinch_and_lift', 'run_program')


class Gate:
    def __init__(self, kind, offered):
        if kind not in KINDS: raise ValueError('require_read must be depth or scene')
        self.kind = kind
        self.reads = tuple(n for n in KINDS[kind] if n in offered)
        if not self.reads: raise ValueError(f'require_read {kind}: none of its reading tools is offered in this run')
        self.moving = tuple(n for n in MOVING if n in offered)
        self.fresh = False            # a reading was made after the last moving call
        self.skipped = 0; self.readings = 0

    def code(self):
        return f'{WORD[self.kind]}_reading_required'

    def started(self, name):
        if name in self.moving: self.fresh = False

    def finished(self, name, result):
        if name in self.reads and isinstance(result, dict) and result.get('success') is not False:
            self.fresh = True; self.readings += 1

    def refusal(self, name, may_move):
        """None when the call is run; otherwise the result given to the model for a moving call that is not run."""
        if name not in self.moving or may_move: return None
        self.skipped += 1
        return {'skipped': True, 'code': self.code(), 'physics_advanced': False,
                'reason': 'not executed: no ' + ' / '.join(self.reads) + ' result has reached you since the robot last moved'}

    def text(self):
        reads = ', '.join(self.reads[:-1]) + (' or ' if len(self.reads) > 1 else '') + self.reads[-1]
        head = 'REQUIRED DEPTH READING' if self.kind == 'depth' else 'REQUIRED SCENE READING'
        own = ' Opening a depth file yourself does not count.' if self.kind == 'depth' else ''
        return (f'{head}: in this run a tool call that moves the robot ({", ".join(self.moving)}) is run only when a '
                f'result of {reads} that was produced after the robot last moved has reached you. The tool calls of one '
                f'reply run in order and their results reach you with the next round: a {reads} call placed after the '
                f'moving calls of a reply opens the moving calls of the next round, and one placed before them in the '
                f'same reply does not open them. A moving call that is not run comes back as skipped with code '
                f'{self.code()}; the other calls of the reply are handled as usual.{own} The calls a run_program '
                f'program makes itself are not held back.')

    def summary(self):
        return {'kind': self.kind, 'reading_tools': list(self.reads), 'moving_tools': list(self.moving),
                'readings_made': self.readings, 'moving_calls_not_run': self.skipped}


def for_tools(tools):
    """The gate of a task run, or None. ``tools`` is the TaskTools of the run."""
    kind = tools.session.config.get('require_read')
    return Gate(kind, set(tools.registry.names())) if kind else None
