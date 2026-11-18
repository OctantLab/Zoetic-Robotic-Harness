#!/usr/bin/env python3
"""Experience cards: from the eight-part records to what a later task run could look up.

Group: record and check (experience library). Three steps, two by script and one by a summarising model:

  extract   (script)  one text file per kind of step with every record of that kind, compact, for the summariser to read
  (outside this tool) a summarising model, never the experiment model, reads one extract and writes one candidate card
                      as JSON, following ``experience_card_brief.md``
  check     (script)  every statement of a candidate names records that exist and are of that kind; no coordinates;
                      no scoring wording; no statement that something "works" or "should" be done; size limit
  render    (script)  the checked cards as text (English, the wording a model would get, and Chinese for the user) and
                      ``index.md``, the one short file that lists the kinds and where the details are

  new ways  (model + script) after a batch, a summarising model compares the batch's records with the cards and lists
                      what was done in a way no card mentions, even if seen once (``experience_new_ways_brief.md``);
                      ``check-new`` applies the same checks and ``render-new`` writes it out for the user. A count
                      is how often something was seen, never how good it is (user, 2026-11-15)

Nothing here is given to a model: ``--todos-run-memory-hindsight`` is still refused at start, and every card starts as
``candidate`` until the user has read its wording.

Usage:
  experience_cards.py extract --records <dir> --out <dir>
  experience_cards.py check   --records <dir> --card card.json [card.json ...]
  experience_cards.py render  --records <dir> --card card.json [...] --out <dir> [--other-ways new-ways.json ... --other-records <dir> ...]
  experience_cards.py extract --records <dir> --out <dir> --all      (also all.md: every record once, for the new-ways step)
  experience_cards.py check-new  --records <dir> --new new-ways.json
  experience_cards.py render-new --records <dir> --new new-ways.json --out <dir>
"""
import argparse
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experience_extract import write as write_file
from experience_library import COORDINATE_HINT, COORDINATES, SCORING_WORDS

SCHEMA = 'zoetic.experience.card.v1'
KINDS = {'grasp': ('夹取', ['夹取']), 'carry': ('搬运', ['搬运']), 'place': ('放下', ['放下']), 'approach': ('移动和对准', ['移动']),
         'wrist_gripper': ('转手腕和开合夹爪', ['转手腕', '开合夹爪']), 'locate': ('看图定位', ['量图'])}
SECTIONS = ('when', 'target_state', 'constraints', 'how_moved', 'how_executed', 'seen_after', 'when_it_did_not_go_as_intended')
SECTION_ZH = {'when': '什么情况下', 'target_state': '目标的状态', 'constraints': '周围的限制', 'how_moved': '怎么运动', 'how_executed': '怎么执行',
              'seen_after': '执行以后的效果', 'when_it_did_not_go_as_intended': '没按意图结束时'}
SECTION_EN = {'when': 'Situation', 'target_state': 'State of the target', 'constraints': 'Constraints', 'how_moved': 'How the arm moved',
              'how_executed': 'How it was executed', 'seen_after': 'What was measured and seen afterwards', 'when_it_did_not_go_as_intended': 'When the step did not end as intended'}
# A card's status says who has read its wording; it never says that a model has been given the card (delivery is a
# separate step behind the start gate). Only the user moves a card out of ``candidate``.
STATUS_ZH = {'candidate': '候选，原文还没有经用户放行，没有交给任何模型',
             'wording_approved': '原文已由用户放行；还没有交给任何模型（送达未做，启动闸门未开）',
             'retired': '已由用户撤下'}
ADVICE = re.compile(r'\b(should|must|always|never|best|recommended|make sure|be sure|works well|reliabl\w+|guarantee\w*)\b', re.I)
# The same in Chinese (v0.4.32; before, the Chinese text of a card was not checked for advice wording).
ADVICE_ZH = re.compile(r'应该|应当|必须|务必|最好|一定要|推荐|建议|总是|永远|从不|切记|可靠|保证|效果好|行之有效')
CARD_LIMIT = 1500


def load_records(root):
    records = {}
    for path in sorted(Path(root).glob('*/*/records.jsonl')):
        for line in path.read_text().splitlines():
            record = json.loads(line); records[record['record_id']] = record
    return records


def of_kind(records, kind):
    wanted = set(KINDS[kind][1])
    return {rid: r for rid, r in records.items() if wanted & set(r['subtask']['kinds_from_tools'])}


def clip(value, limit):
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return text if len(text) <= limit else text[:limit] + ' …'


REVIEWED = ('clean', 'scrubbed')      # coordinate_scrub values of a record whose text was checked and holds nothing to review


def review_state(record):
    """'clean' | 'scrubbed' | 'needs_review' | 'not_applied' (coordinates kept on purpose) | 'not_recorded' (written before v0.4.32)."""
    return record.get('coordinate_scrub') or 'not_recorded'


def pending(records, ids):
    """Of these record ids, those that may not count as checked material yet, with their state (v0.4.35, Codex review R04)."""
    return {rid: review_state(records[rid]) for rid in ids if rid in records and review_state(records[rid]) not in REVIEWED}


def block(record):
    """One record as the summariser reads it. The line 'position review' carries the record's own state into the material:
    until v0.4.34 a record marked needs_review reached the summariser with its numbers and without the mark."""
    s, sit, sub, eff = record['source'], record['situation'], record['subtask'], record['effect']
    state = review_state(record)
    lines = [f'### {record["record_id"]}',
             f'position review: {state}' + ('' if state in REVIEWED else ' - PENDING REVIEW: lengths and positions in this record are not checked; do not carry them into a card'),
             f'task: {record["task"]["sentence"]} | mode {s["mode"]} | memory {"on" if s["single_run_memory"] else "off"} | hints {"off" if s["no_task_hints"] else "on"} | steps left {sit["control_steps_left"]}',
             f'saw: {sit["model_saw"]}', f'previous step: {sit["model_on_previous_step"]}', f'next action: {sub["model_next_action"]}',
             f'judgement: {sub["model_judgement"]}', f'target: {record["target_state"]["object"] or "not stated"} | state: {record["target_state"]["now"] or "not stated"}',
             f'wanted after: {record["target_state"]["wanted_after"]}', f'uncertain: {record["constraints"]["model_uncertainty"]}', 'calls:']
    if any('to_model' not in c for c in record['execution']['calls']):
        lines.append('  (record written before v0.4.50: which results reached the model was not checked against what was sent)')
    for c in record['execution']['calls']:
        # v0.4.46: a call made inside a program shows the line the model was given; what only the program received is marked as such.
        # v0.4.50 (Codex review of v0.4.49, item 11): fields the program returned itself count as given; a round whose
        # feedback was never sent (the run ended) says so instead of "model was given".
        state = (c.get('to_model') or {}).get('state', 'sent')
        args = f'  - {c["tool"]} ({c["level"]}) args={clip(c["arguments"], 220)} -> '
        if state != 'sent':
            what = ('produced after the model\'s last input; never sent to the model' if state == 'not_sent'
                    else 'not known whether this was sent to the model')
            lines.append(args + f'{what}: {clip(c["result_brief"], 320)}')
        elif c.get('level') == 'in_program' and 'model_received' in c:
            returned = {k: v['value'] for k, v in (c.get('returned_by_program') or {}).items()}
            given = {**(c['model_received'] or {}), **returned}
            lines.append(args + f'model was given: {clip(c["model_received"], 200)}'
                         + (f' + returned by its own program: {clip(returned, 200)}' if returned else '')
                         + f' | received by the program only, NOT given to the model: {clip({k: v for k, v in c["result_brief"].items() if given.get(k) != v}, 260)}')
        else:
            lines.append(args + clip(c['result_brief'], 320))
    if record['motion']['actions']: lines.append('motion:')
    for m in record['motion']['actions']:
        arms = '; '.join(f'{arm} moved {a["moved_m"]} m (up {a["up_m"]}, sideways {a["sideways_m"]}), fingers {a["finger_sum_start_m"]}->{a["finger_sum_end_m"]} m' for arm, a in m['per_arm'].items())
        lines.append(f'  - {m["action"]}: {arms or "no arm"}; {m["control_steps"]} steps; {m["strategy"]}; {m["execution_status"]}{" (" + m["failure_code"] + ")" if m["failure_code"] else ""}')
    nxt = eff['model_next_round']
    lines.append('next round the model said: ' + ('(last round)' if not nxt else f'{nxt["previous_result"]} | saw: {nxt["saw"]}'))
    if eff['self_verdict']: lines.append(f'own check of this step: {eff["self_verdict"]}')
    return '\n'.join(lines)


def extract(records, kind):
    mine = of_kind(records, kind); runs = sorted({rid.rsplit('/', 1)[0] for rid in mine})
    head = [f'# Records of kind "{kind}" ({KINDS[kind][0]})', '', f'{len(mine)} records from {len(runs)} task runs. Tools that mark this kind: {", ".join(KINDS[kind][1])}.',
            'A record may also contain calls of other kinds; use only what concerns this kind.', '']
    waiting = pending(mine, mine)
    if waiting: head[2:2] = [f'{len(waiting)} of them are pending position review (marked below); a card statement that cites one does not pass the check.']
    return '\n\n'.join(['\n'.join(head)] + [block(mine[rid]) for rid in sorted(mine)]) + '\n'


# The paragraph that would point a model to /experience. Wording read and agreed by the user on 2026-11-15 (the first
# version and, later the same day, the sentence that a way not in the records is not ruled out). Not wired to anything:
# the launcher still refuses --todos-run-memory-hindsight. Changing a word here needs the user to see it first.
POINTER = ('/experience holds records from earlier task runs with this robot: for a kind of step (grasp, carry, place, push, press, ...) '
           'what the situation was, how the arm was moved, how the step was executed, and what was measured and seen afterwards. '
           'They are records, not rules, and nothing in them has been checked against your scene. '
           'A way of doing a step that is not in these records has not been tried here; it is not ruled out. '
           'If you do a step in another way, it is recorded like any other. '
           '/experience/index.md is one short file that lists the kinds of step and the file with the details of each. '
           'Exact numbers, tool arguments and programs are in those files, not in this prompt. '
           'Look there before a kind of step you have not yet done in this run, or after a step did not end as you intended.')
POINTER_LIMIT = 800

NEW_SCHEMA = 'zoetic.experience.new_ways.v1'


def extract_all(records):
    runs = sorted({rid.rsplit('/', 1)[0] for rid in records})
    head = f'# All records of this batch\n\n{len(records)} records from {len(runs)} task runs: {", ".join(runs)}.\n'
    return '\n\n'.join([head] + [block(records[rid]) for rid in sorted(records)]) + '\n'


def check_text(where, item, problems, advice=True, keys=(('en', 'en'), ('zh', 'zh'))):
    """Coordinates, scoring wording and advice wording, in both languages. ``keys`` maps each language to its field."""
    for lang, key in keys:
        text = item.get(key) or ''
        if not isinstance(text, str): problems.append(f'{where}: {key} is not text'); continue
        if not text: problems.append(f'{where}: no {lang} text')
        if COORDINATES.search(text): problems.append(f'{where}: coordinates in the {lang} text')
        # v0.4.35 (R04): the card text itself is read with the same hints as a record ("table height 0.765 m" used to pass)
        elif COORDINATE_HINT.search(text): problems.append(f'{where}: pending review - a length or position in the {lang} text: {re.sub(chr(92) + "d", "#", COORDINATE_HINT.search(text).group(0))[:50]}')
        if SCORING_WORDS.search(text): problems.append(f'{where}: scoring wording in the {lang} text')
        if advice and (ADVICE if lang == 'en' else ADVICE_ZH).search(text):
            problems.append(f'{where}: reads as advice or a claim that it works in the {lang} text; say what the records show')


def check_header(owner, problems, records):
    """The record and task-run counts written in a header must be the ones counted from the records (v0.4.32)."""
    runs = {rid.rsplit('/', 1)[0] for rid in records}
    for key, counted in (('records', len(records)), ('task_runs', len(runs))):
        if owner.get(key) != counted: problems.append(f'header {key} is {owner.get(key)!r}, counted {counted}')


def check_new(new, records):
    """Problems of one new-ways file (ways that no card mentions, and how each task run did its main steps)."""
    problems = []
    if new.get('schema') != NEW_SCHEMA: problems.append(f'schema {new.get("schema")!r}')
    if new.get('status', 'candidate') not in STATUS_ZH: problems.append(f'unknown status {new.get("status")!r}')
    if new.get('status') == 'wording_approved' and not (new.get('review') or {}).get('user_words'): problems.append("wording_approved without the user's words in review.user_words")
    runs = {rid.rsplit('/', 1)[0] for rid in records}
    check_header(new, problems, records)
    for n, way in enumerate(new.get('ways', [])):
        where = f'way {n + 1}: {str(way.get("en", ""))[:50]}'
        if way.get('kind') not in KINDS and way.get('kind') != 'other': problems.append(f'{where}: unknown kind {way.get("kind")!r}')
        check_text(where, way, problems)
        if not (way.get('nearest_on_card_en') or '').strip(): problems.append(f'{where}: nearest_on_card_en is empty (quote the closest card statement, or write none)')
        evidence = way.get('evidence') or []
        if not evidence: problems.append(f'{where}: no evidence')
        problems += [f'{where}: no such record {rid}' for rid in evidence if rid not in records]
        problems += [f'{where}: pending review - cites {rid} (position review: {state})' for rid, state in sorted(pending(records, evidence).items())]
        seen, of = way.get('seen_in'), way.get('out_of')
        if not (isinstance(seen, int) and isinstance(of, int) and 0 < seen <= of <= len(records)): problems.append(f'{where}: seen_in / out_of must be counts within the {len(records)} records')
        elif len(set(evidence)) > seen: problems.append(f'{where}: more evidence than seen_in')
    listed = set()
    for row in new.get('per_run', []):
        if row.get('run') not in runs: problems.append(f'per_run: no such task run {row.get("run")!r}'); continue
        listed.add(row['run'])
        for n, step in enumerate(row.get('steps', [])):
            where = f'{row["run"]} step {n + 1}'; check_text(where, step, problems)
            problems += [f'{where}: no such record {rid}' for rid in step.get('evidence') or [] if rid not in records]
            problems += [f'{where}: pending review - cites {rid} (position review: {state})' for rid, state in sorted(pending(records, step.get('evidence') or []).items())]
            if not step.get('evidence'): problems.append(f'{where}: no evidence')
    problems += [f'per_run: task run {run} is missing' for run in sorted(runs - listed)]
    return problems


def text_new_zh(new):
    lines = ['# 卡片上没有的做法', '', f'比较的是这一批 {new.get("task_runs", "?")} 次任务运行的 {new.get("records", "?")} 条记录和现有卡片。由归纳模型写，脚本检查过出处、坐标、评分用语和建议用语。',
             '次数是见过几次，不是好不好；只见过 1 次的也列出。没有交给任何模型。', '', '## 卡片上没有的做法', '']
    for way in new.get('ways', []):
        lines += [f'- （{KINDS.get(way["kind"], ("其他",))[0]}）{way["zh"]}（{way["out_of"]} 条里 {way["seen_in"]} 条）', f'  - 原文：{way["en"]}',
                  f'  - 卡片上最接近的一句：{way["nearest_on_card_en"]}', f'  - 依据：{"、".join(way["evidence"][:6])}{" 等" if len(way["evidence"]) > 6 else ""}']
    if not new.get('ways'): lines.append('- 没有。')
    lines += ['', '## 每次任务运行各主要步骤是怎么做的', '']
    for row in new.get('per_run', []):
        lines += [f'### {row["run"]}', '']
        lines += [f'- {step["zh"]}（依据：{"、".join(r.rsplit("/", 1)[-1] for r in step["evidence"][:5])}）' for step in row.get('steps', [])]
        lines.append('')
    return '\n'.join(lines) + '\n'


OTHER_LIMIT = 2600
OTHER_TITLE = {'other': 'steps that no card covers'}


def other_ways(news, kind):
    """(new-ways file, way) pairs of one kind, in file order."""
    return [(new, way) for new in news for way in new.get('ways', []) if way.get('kind') == kind]


def other_kinds(news):
    return [kind for kind in list(KINDS) + ['other'] if other_ways(news, kind)]


def other_name(kind):
    return 'other.md' if kind == 'other' else f'{kind}.other-ways.md'


def text_other_en(news, kind):
    """What a model would read: the ways of one kind that the card does not mention. The two header lines are fixed
    wording (shown to the user on 2026-11-15); the statements are the summariser's, read by the user in the new-ways file."""
    pairs = other_ways(news, kind); records = sum(new.get('records', 0) for new in news); runs = sum(new.get('task_runs', 0) for new in news)
    title = OTHER_TITLE['other'] if kind == 'other' else 'other ways seen'
    lines = [f'# {kind}: {title}', f'From {records} records of {runs} later task runs. Ways the card does not mention, each with how often it was seen. '
             'Records, not rules; a count is how often something was seen, not how good it is.']
    lines += [f'- {way["en"]} ({way["seen_in"]} of {way["out_of"]})' for _, way in pairs]
    return '\n'.join(lines) + '\n'


def text_other_zh(news, kind):
    pairs = other_ways(news, kind); name = KINDS[kind][0] if kind in KINDS else '卡片没有覆盖的步骤'
    lines = [f'# {name}：卡片上没有的做法', '', '次数是见过几次，不是好不好。没有交给任何模型。', '']
    for new, way in pairs:
        review = new.get('review') or {}
        lines += [f'- {way["zh"]}（{way["out_of"]} 条里 {way["seen_in"]} 条）', f'  - 原文：{way["en"]}', f'  - 卡片上最接近的一句：{way["nearest_on_card_en"]}',
                  f'  - 依据：{"、".join(way["evidence"][:6])}{" 等" if len(way["evidence"]) > 6 else ""}',
                  f'  - 状态：{STATUS_ZH.get(new.get("status", "candidate"), new.get("status"))}' + (f'（用户 {review.get("date", "?")}：“{review.get("user_words", "")}”）' if review else '')]
    return '\n'.join(lines) + '\n'


def statements(card):
    for section in SECTIONS:
        for item in card.get('sections', {}).get(section, []): yield section, item


def check(card, records):
    """Problems of one candidate card as text lines."""
    problems = []; kind = card.get('kind')
    if card.get('schema') != SCHEMA: problems.append(f'schema {card.get("schema")!r}')
    if kind not in KINDS: return problems + [f'unknown kind {kind!r}']
    if card.get('status', 'candidate') not in STATUS_ZH: problems.append(f'unknown status {card.get("status")!r}')
    if card.get('status') == 'wording_approved' and not (card.get('review') or {}).get('user_words'): problems.append("wording_approved without the user's words in review.user_words")
    mine = of_kind(records, kind)
    check_header(card, problems, mine)                       # "From N records of M task runs" counts the records of this kind
    check_text('title', card, problems, keys=(('en', 'title_en'), ('zh', 'title_zh')))
    if (card.get('review') or {}).get('note_zh'): check_text('review note', card['review'], problems, advice=False, keys=(('zh', 'note_zh'),))
    if not any(True for _ in statements(card)): problems.append('no statements')
    for name in card.get('sections', {}):
        if name not in SECTIONS: problems.append(f'unknown section {name!r}')
    for section, item in statements(card):
        where = f'{section}: {str(item.get("en", ""))[:50]}'
        check_text(where, item, problems)
        evidence = item.get('evidence') or []
        if not evidence: problems.append(f'{where}: no evidence')
        for rid in evidence:
            if rid not in records: problems.append(f'{where}: no such record {rid}')
            elif rid not in mine: problems.append(f'{where}: {rid} is not a record of kind {kind}')
        # v0.4.35 (R04): a statement resting on a record that is not checked is held back as pending review, not deleted
        problems += [f'{where}: pending review - cites {rid} (position review: {state})' for rid, state in sorted(pending(records, evidence).items())]
        seen, of = item.get('seen_in'), item.get('out_of')
        if not (isinstance(seen, int) and isinstance(of, int) and 0 < seen <= of <= len(mine)): problems.append(f'{where}: seen_in / out_of must be counts within the {len(mine)} records')
        elif len(set(evidence)) > seen: problems.append(f'{where}: more evidence than seen_in')
    if len(text_en(card)) > CARD_LIMIT: problems.append(f'English card is {len(text_en(card))} characters, limit {CARD_LIMIT}')
    return problems


def text_en(card):
    lines = [f'# {card["kind"]}: {card.get("title_en", "")}', f'From {card.get("records", "?")} records of {card.get("task_runs", "?")} task runs with this robot. Records, not rules; nothing here was checked against your scene.']
    for section in SECTIONS:
        items = card.get('sections', {}).get(section, [])
        if items: lines.append(f'{SECTION_EN[section]}:')
        lines += [f'- {i["en"]} ({i["seen_in"]} of {i["out_of"]})' for i in items]
    return '\n'.join(lines) + '\n'


def text_zh(card):
    lines = [f'# {KINDS[card["kind"]][0]}：{card.get("title_zh", "")}', '', f'来自 {card.get("task_runs", "?")} 次任务运行的 {card.get("records", "?")} 条记录。状态：{STATUS_ZH.get(card.get("status", "candidate"), card.get("status"))}。', '']
    review = card.get('review') or {}
    if review: lines += [f'用户 {review.get("date", "?")}：“{review.get("user_words", "")}”。{review.get("note_zh", "")}', '']
    lines += ['这张卡片写的是这些记录里做过什么、随后量到和看到什么，以及各出现了几次。次数多不等于做法好，没出现过的做法只是没试过。', '']
    for section in SECTIONS:
        items = card.get('sections', {}).get(section, [])
        if items: lines += [f'## {SECTION_ZH[section]}', '']
        for i in items:
            lines += [f'- {i["zh"]}（{i["out_of"]} 条里 {i["seen_in"]} 条）', f'  - 原文：{i["en"]}', f'  - 依据：{"、".join(i["evidence"][:6])}{" 等" if len(i["evidence"]) > 6 else ""}']
        if items: lines.append('')
    return '\n'.join(lines) + '\n'


def index(cards, records, news=()):
    lines = ['# /experience index', 'Records from earlier task runs with this robot, by kind of step. Records, not rules.', '']
    for card in cards:
        line = f'- {card["kind"]} ({card.get("title_en", "")}): {card.get("records")} records, {card.get("task_runs")} task runs -> {card["kind"]}.md'
        more = other_ways(news, card['kind'])
        lines.append(line + (f'; {len(more)} other way{"s" if len(more) != 1 else ""} seen in later runs -> {other_name(card["kind"])}' if more else ''))
    if other_ways(news, 'other'): lines.append(f'- other ({OTHER_TITLE["other"]}): {len(other_ways(news, "other"))} ways -> {other_name("other")}')
    return '\n'.join(lines) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0]); sub = parser.add_subparsers(dest='command', required=True)
    for name in ('extract', 'check', 'render', 'check-new', 'render-new'):
        c = sub.add_parser(name); c.add_argument('--records', required=True)
        if name not in ('check', 'check-new'): c.add_argument('--out', required=True)
        if name in ('check', 'render'): c.add_argument('--card', nargs='+', required=True)
        if name == 'render':
            c.add_argument('--other-ways', nargs='*', default=[], metavar='NEW_WAYS.json', help='new-ways files whose ways are added next to the cards (each needs --other-records)')
            c.add_argument('--other-records', nargs='*', default=[], metavar='DIR', help='the records folder of each --other-ways file, in the same order')
        if name == 'extract': c.add_argument('--all', action='store_true')
        if name.endswith('-new'): c.add_argument('--new', required=True)
    args = parser.parse_args(argv); records = load_records(args.records)
    if args.command.endswith('-new'):
        new = json.loads(Path(args.new).read_text()); problems = check_new(new, records)
        print(args.new, 'OK' if not problems else f'{len(problems)} problems'); [print('  ', p) for p in problems]
        if args.command == 'render-new' and not problems: write_file(Path(args.out) / 'new-ways.zh.md', text_new_zh(new)); print(args.out)
        return 1 if problems else 0
    if args.command == 'extract':
        if args.all: write_file(Path(args.out) / 'all.md', extract_all(records)); print('all', len(records), 'records', (Path(args.out) / 'all.md').stat().st_size, 'bytes')
        for kind in KINDS:
            write_file(Path(args.out) / f'{kind}.md', extract(records, kind)); mine = of_kind(records, kind)
            print(kind, len(mine), 'records', (Path(args.out) / f'{kind}.md').stat().st_size, 'bytes')
        return 0
    cards = [json.loads(Path(p).read_text()) for p in args.card]; bad = 0
    for path, card in zip(args.card, cards):
        problems = check(card, records); bad += bool(problems)
        print(path, 'OK' if not problems else f'{len(problems)} problems'); [print('  ', p) for p in problems]
    news = []
    if args.command == 'render':
        if len(args.other_ways) != len(args.other_records): parser.error('--other-ways and --other-records need the same number of entries')
        for path, root in zip(args.other_ways, args.other_records):
            new = json.loads(Path(path).read_text()); problems = check_new(new, load_records(root))
            if new.get('status') != 'wording_approved': problems.append('only a new-ways file whose wording the user has released is added to the cards')
            bad += bool(problems); news.append(new); print(path, 'OK' if not problems else f'{len(problems)} problems'); [print('  ', p) for p in problems]
        for kind in other_kinds(news):
            if len(text_other_en(news, kind)) > OTHER_LIMIT: bad += 1; print(f'{other_name(kind)} is {len(text_other_en(news, kind))} characters, limit {OTHER_LIMIT}')
        if len(index(cards, records, news)) > 2000: bad += 1; print('index.md is over 2000 characters')
    if args.command == 'render' and not bad:
        for card in cards:
            write_file(Path(args.out) / f'{card["kind"]}.md', text_en(card)); write_file(Path(args.out) / f'{card["kind"]}.zh.md', text_zh(card))
        for kind in other_kinds(news):
            write_file(Path(args.out) / other_name(kind), text_other_en(news, kind)); write_file(Path(args.out) / other_name(kind).replace('.md', '.zh.md'), text_other_zh(news, kind))
        write_file(Path(args.out) / 'index.md', index(cards, records, news)); print(args.out)
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
