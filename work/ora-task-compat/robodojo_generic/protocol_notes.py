"""Task protocol notes (2026-11-10): procedural conventions of the original RoboDojo tasks.

User rule, 2026-11-13: the model running an experiment is not told a task's scoring or completion conditions; such
knowledge may reach it only through long-term memory (the all-runs experience library). Since v0.4.21 these notes are
therefore NOT given by default (`--protocol-notes` is off). The texts stay here only so that runs of v0.3.0-v0.4.20,
which received them by default, can be reproduced with `--protocol-notes`. Do not add entries.

These state *how an episode is concluded or turns are taken* (what a human
operator would be told), read from the original task source. They give no
object poses, layouts, seeds or success outcomes.
"""

GENERAL = ('Episode completion convention (RoboDojo): when you believe the task is done, release any held object, '
           'open the grippers and return both arms to their episode-start poses (recover_pose home) before finish_episode; '
           'an arm left away from its start pose means the episode is not concluded.')

TASK = {
    'play_tic_tac_toe': ('Turn protocol: you are the first player and place one of your pieces per turn on an empty cell. '
                         'The scripted opponent arm takes its turn only when an odd number of pieces are on the board and both '
                         'of your arms are back near their start poses; its move then needs simulated time (advance physics with '
                         'wait_ticks, or end_turn). Do not move the opponent\'s pieces. Continue until the board is filled.'),
    'press_by_number': ('Procedure: press the first red button exactly as many times as its number card shows, then the blue '
                        'button once; then press the second red button as many times as its card shows, then the blue button '
                        'once more; release each press fully (button back up) before the next. Extra presses are errors. '
                        'Finish with both arms at their start poses.'),
}

# Tasks whose original completion check does not include returning to origin.
NO_HOME = {'play_Xylophone'}


def text(task):
    parts = [] if task in NO_HOME else [GENERAL]
    if task in TASK: parts.append(TASK[task])
    return '\n'.join(parts)
