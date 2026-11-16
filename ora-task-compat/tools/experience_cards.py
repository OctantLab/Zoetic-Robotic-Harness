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

Nothing here is given to a model: ``--todos-run-memory-hindsight`` is still refused at start, and every card starts as
``candidate`` until the user has read its wording.

Usage:
  experience_cards.py extract --records <dir> --out <dir>
  experience_cards.py check   --records <dir> --card card.json [card.json ...]
  experience_cards.py render  --records <dir> --card card.json [...] --out <dir>
"""
import argparse
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experience_extract import write as write_file
from experience_library import COORDINATES, SCORING_WORDS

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


def block(record):
    """One record as the summariser reads it."""
    s, sit, sub, eff = record['source'], record['situation'], record['subtask'], record['effect']
    lines = [f'### {record["record_id"]}',
             f'task: {record["task"]["sentence"]} | mode {s["mode"]} | memory {"on" if s["single_run_memory"] else "off"} | hints {"off" if s["no_task_hints"] else "on"} | steps left {sit["control_steps_left"]}',
             f'saw: {sit["model_saw"]}', f'previous step: {sit["model_on_previous_step"]}', f'next action: {sub["model_next_action"]}',
             f'judgement: {sub["model_judgement"]}', f'target: {record["target_state"]["object"] or "not stated"} | state: {record["target_state"]["now"] or "not stated"}',
             f'wanted after: {record["target_state"]["wanted_after"]}', f'uncertain: {record["constraints"]["model_uncertainty"]}', 'calls:']
    for c in record['execution']['calls']:
        lines.append(f'  - {c["tool"]} ({c["level"]}) args={clip(c["arguments"], 220)} -> {clip(c["result_brief"], 320)}')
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
    return '\n\n'.join(['\n'.join(head)] + [block(mine[rid]) for rid in sorted(mine)]) + '\n'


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
    if not any(True for _ in statements(card)): problems.append('no statements')
    for name in card.get('sections', {}):
        if name not in SECTIONS: problems.append(f'unknown section {name!r}')
    for section, item in statements(card):
        where = f'{section}: {str(item.get("en", ""))[:50]}'
        for lang in ('en', 'zh'):
            text = item.get(lang) or ''
            if not text: problems.append(f'{where}: no {lang} text')
            if COORDINATES.search(text): problems.append(f'{where}: coordinates in the {lang} text')
            if SCORING_WORDS.search(text): problems.append(f'{where}: scoring wording in the {lang} text')
        if ADVICE.search(item.get('en') or ''): problems.append(f'{where}: reads as advice or a claim that it works; say what the records show')
        evidence = item.get('evidence') or []
        if not evidence: problems.append(f'{where}: no evidence')
        for rid in evidence:
            if rid not in records: problems.append(f'{where}: no such record {rid}')
            elif rid not in mine: problems.append(f'{where}: {rid} is not a record of kind {kind}')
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


def index(cards, records):
    lines = ['# /experience index', 'Records from earlier task runs with this robot, by kind of step. Records, not rules.', '']
    for card in cards:
        lines.append(f'- {card["kind"]} ({card.get("title_en", "")}): {card.get("records")} records, {card.get("task_runs")} task runs -> {card["kind"]}.md')
    return '\n'.join(lines) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0]); sub = parser.add_subparsers(dest='command', required=True)
    for name in ('extract', 'check', 'render'):
        c = sub.add_parser(name); c.add_argument('--records', required=True)
        if name != 'check': c.add_argument('--out', required=True)
        if name != 'extract': c.add_argument('--card', nargs='+', required=True)
    args = parser.parse_args(argv); records = load_records(args.records)
    if args.command == 'extract':
        for kind in KINDS:
            write_file(Path(args.out) / f'{kind}.md', extract(records, kind)); mine = of_kind(records, kind)
            print(kind, len(mine), 'records', (Path(args.out) / f'{kind}.md').stat().st_size, 'bytes')
        return 0
    cards = [json.loads(Path(p).read_text()) for p in args.card]; bad = 0
    for path, card in zip(args.card, cards):
        problems = check(card, records); bad += bool(problems)
        print(path, 'OK' if not problems else f'{len(problems)} problems'); [print('  ', p) for p in problems]
    if args.command == 'render' and not bad:
        for card in cards:
            write_file(Path(args.out) / f'{card["kind"]}.md', text_en(card)); write_file(Path(args.out) / f'{card["kind"]}.zh.md', text_zh(card))
        write_file(Path(args.out) / 'index.md', index(cards, records)); print(args.out)
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
