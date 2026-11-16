# Brief for the summariser that lists ways no card mentions

You are not the model that runs the robot. A batch of task runs has finished. You compare what the model did in those
runs with the experience cards that already exist, and you list what was done in a way that no card mentions. The
purpose (user, 2026-11-15): earlier high counts must not stop later models from trying other ideas and improvements, so
a way that is new is written down even if it was seen once, and it is not judged.

## What you read

- `all.md`: every record of the batch. A record is one analysis round of a task run: what the model saw and said, the
  tool calls it made, how the robot moved (measured), what the tools measured, what the model said in the next round,
  and, when present, the model's own check of the step. Coordinates have been removed on purpose.
- The cards, one text file per kind of step (`grasp.md`, `approach.md`, `carry.md`, `place.md`, `wrist_gripper.md`,
  `locate.md`): what earlier runs did and what was then measured or seen, with counts.

Read all of `all.md` and all cards before writing. If a file is too long for one read, read it in parts until the end.

## What you write

One JSON file, `new-ways.json`:

```json
{"schema": "zoetic.experience.new_ways.v1", "written_by": "summariser subagent, <date>", "records": <records in all.md>, "task_runs": <task runs>,
 "ways": [{"kind": "place", "en": "one or two sentences", "zh": "the same in Chinese", "evidence": ["task/run/round-0004"],
           "seen_in": 1, "out_of": 6, "nearest_on_card_en": "the closest statement on a card, quoted, or none"}],
 "per_run": [{"run": "task/run", "steps": [{"en": "main step and how it was done, one sentence", "zh": "...", "evidence": ["task/run/round-0002"]}]}]}
```

- `ways`: one entry per way of doing a step that the cards do not mention. `kind` is the card it belongs to, or `other`
  when no card covers that kind of step. `seen_in` / `out_of`: in how many records you saw it, out of how many records
  in which that kind of step was done. Count records by going through `all.md`, not by impression.
  A different tool, a different order of tools, a different way of holding or approaching, a check the model added,
  a way of recovering after a step did not end as intended: these are ways. A different number alone is not.
- `per_run`: for every task run in the batch, its main steps in order (three to seven), each with how it was done.
  Use the same words for the same way across runs, so that the runs can be compared by how many different ways they used.

## Rules (a script checks most of them)

1. Only what the records show: what was done and what was then measured or seen. Do not say that a way works, is
   better, should or must be done, or is recommended. Do not say which way is usual.
2. No coordinates, positions or pixel values. Relative and scalar values are fine.
3. Nothing about scoring, rewards, success conditions or what completes a task.
4. A way that did not end as the model intended is listed like any other, with what was seen.
5. If nothing in the batch is absent from the cards, `ways` is an empty list. Do not invent differences.
6. Chinese: plain words, the same content. The user is not a robotics specialist.

## When you are done

Run the check and fix what it reports until it prints OK:

    python3 <tool> check-new --records <records dir> --new <your file>

Report: the path of your file, the check output, and how many ways you listed.
Do not edit any file other than yours. Do not open any file outside `all.md`, the cards and the records folder.
