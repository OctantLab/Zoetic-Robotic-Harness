"""Keep the direction of a signed half turn (v0.4.35, Codex review 2026-11-16 R01).

rotate_wrist, rotate_pitch and move_pose's axis_angle_delta take a signed angle in [-180, 180] degrees. ORA's pose
compiler turns it into an absolute target orientation, and the executors (line_motion.plan_line here, ORA's own
interpolation and its reach preview) then take the shortest rotation to that target. At exactly +180 and -180 the target
is the same orientation and both ways round are equally short, so the direction that was asked for is lost: which way the
wrist turns is decided by rounding in the start pose. arrange_largest_number/formal-fad88439 round 19 asked the right
wrist for -180, the wrist turned +124 degrees into its joint limit and the move ended not_reached. Over 2000 random start
poses the direction came out about half and half for either sign.

The executors only receive the absolute orientation, so the sign has to survive before the pose is compiled. A request
whose magnitude is above KEEP_DEG is compiled as KEEP_DEG with its own sign: the target is then 1 degree short of the
half turn, the shortest rotation to it IS the requested direction, and the difference is far inside the orientation
tolerance of a move (0.1 rad). The compiled result carries the commanded angle (rotation_angle_rad about 3.1241 instead
of 3.1416), so what the model reads back is what was commanded. Angles beyond 180 degrees are still refused by ORA.
Nothing here is specific to a robot; it wraps the compiler used by ORA's move_pose runtime for every embodiment.
"""
import json
import math
import time

KEEP_DEG = 179.0


def keep_direction(request):
    """(request to compile, None) or (adjusted copy, {'requested_angle_deg', 'commanded_angle_deg', 'axis', 'frame'})."""
    orientation = request.get('orientation') if isinstance(request, dict) or hasattr(request, 'get') else None
    if not hasattr(orientation, 'get') or orientation.get('mode') != 'axis_angle_delta': return request, None
    angle = orientation.get('angle_deg')
    if isinstance(angle, bool) or not isinstance(angle, (int, float)) or not math.isfinite(float(angle)): return request, None
    angle = float(angle)
    if not KEEP_DEG < abs(angle) <= 180.: return request, None       # smaller: direction is already unambiguous; larger: ORA refuses it
    commanded = math.copysign(KEEP_DEG, angle)
    adjusted = dict(request); adjusted['orientation'] = dict(orientation, angle_deg=commanded)
    return adjusted, {'requested_angle_deg': angle, 'commanded_angle_deg': commanded, 'axis': orientation.get('axis'), 'frame': orientation.get('frame')}


def install(log_path=None):
    """Wrap the compiler inside ORA's move_pose runtime (both call sites use the module-level name). Idempotent.
    log_path: host file that gets one line per adjusted request (never inside the model's sandbox)."""
    import ora.agent.tools.runtime.move_pose as runtime
    current = runtime.compile_enhanced_move_pose
    if getattr(current, 'keeps_half_turn_direction', False):
        current.log_path = log_path; return current
    original = current

    def compile_keeping_direction(request, *args, **kwargs):
        adjusted, note = keep_direction(request)
        compiled = original(adjusted, *args, **kwargs)
        if note is not None and compile_keeping_direction.log_path is not None:
            try:
                with open(compile_keeping_direction.log_path, 'a') as handle: handle.write(json.dumps(dict(note, time=time.time())) + '\n')
            except OSError: pass
        return compiled
    compile_keeping_direction.keeps_half_turn_direction = True; compile_keeping_direction.log_path = log_path
    compile_keeping_direction.original = original
    runtime.compile_enhanced_move_pose = compile_keeping_direction
    return compile_keeping_direction
