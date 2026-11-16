# Brief for the summariser that writes one experience card

You are not the model that runs the robot. You read records of finished task runs and write one card for one kind of
step. The card may later be shown to a model that controls the same robot in a different scene, so that it can see how
such a step was done before and what was observed afterwards. The user reads every card before any model gets it.

## What you read

One extract file, `<kind>.md`: every record in which this kind of step occurred. A record is one analysis round of a
task run: what the model saw and said, the tool calls it made, how the robot moved (measured), what the tools measured,
and what the model said in the next round. Coordinates have been removed on purpose. A record may contain calls of
other kinds; use only what concerns your kind.

Read the whole extract before writing. If it is too long for one read, read it in parts until the end.

## What you write

One JSON file, `<kind>.json`:

```json
{"schema": "zoetic.experience.card.v1", "kind": "<kind>", "title_en": "...", "title_zh": "...", "status": "candidate",
 "written_by": "summariser subagent, 2026-11-15", "records": <number of records in the extract>, "task_runs": <number of task runs>,
 "sections": {"when": [...], "target_state": [...], "constraints": [...], "how_moved": [...], "how_executed": [...],
              "seen_after": [...], "when_it_did_not_go_as_intended": [...]}}
```

Each section is a list of statements (a section may be empty or absent):

```json
{"en": "one or two sentences", "zh": "the same in Chinese", "evidence": ["task/run/round-0004", "..."], "seen_in": 12, "out_of": 35}
```

- `evidence`: record ids exactly as they appear after `###` in the extract. List every record you counted, up to 40.
- `seen_in` / `out_of`: in how many records you saw it, out of how many records where it could have been seen.
  Count records, not tool calls. Count by going through the extract, not by impression. If you did not count, do not write the statement.

The sections follow the user's record format: the situation in which the step was done; the state of the thing acted on;
what limited the step; how the arm moved; how it was executed (which tools, in which order, with which settings);
what was measured and seen afterwards; and what it looked like when the step did not end as the model intended.

## Rules (a script checks most of them and rejects the card otherwise)

1. Only what the records show. Say what was done and what was then measured or seen. Do not say that something works,
   is better, should or must be done, or is recommended. "In 9 of 12 records the model did X; afterwards Y was measured"
   is the form.
2. No coordinates, positions or pixel values. Relative and scalar values are fine: distances moved, finger opening,
   control steps, counts.
3. Nothing about scoring, rewards, success conditions or what completes a task. The records do not contain them; do not guess.
4. Nothing that only fits one task's objects unless you say which objects; prefer statements that hold across the tasks in the extract.
5. Failures and partial results belong on the card as much as clean ones. A step that stopped part-way, a blocked move,
   an empty grasp, a retry: say how often and what was seen.
6. The English card (all statements with their counts plus two header lines) must stay under 1500 characters: 6 to 9 statements.
   Choose the ones a model planning this kind of step would most want to know.
7. Chinese: plain words, the same content. The user is not a robotics specialist.
8. A count is how often something was seen, not how good it is. Keep the ways that were seen rarely: a way seen once or
   twice is listed with its count and is not left out because another way was seen more often. Do not order ways from
   best to worst and do not call one the usual or the standard way. A later model must be able to read the card and
   still choose a way that is not on it (user, 2026-11-15: earlier high counts must not stop later models from
   trying other ideas and improvements).

## The example

`grasp.json` in the same candidates folder is a finished card for the kind `grasp`, and `grasp.md` in the preview folder
is how it reads. Match its level of detail and tone.

## When you are done

Run the check and fix what it reports until it prints OK:

    python3 <tool> check --records <records dir> --card <your card>

Report: the path of your card, the check output, and anything in the records you found notable but left out.
Do not edit any file other than your card. Do not open any file outside the extract, the example and the records folder.
