#!/usr/bin/env python3
"""Experience library: what is written down after each batch of task runs, and what a later task run may be given.

Group: record and check. Sits on top of ``experience_extract.py`` (which counts tool results). This file adds the part
that cannot be counted: lessons written in words, at three levels.

  plan    how the task is split, the order, when to look, when to check, when to stop
  skill   how one sub-goal is done
  action  how one tool is used (the counted cards of experience_extract.py are the other half of this level)

After each batch (no simulator, no experiment model):

  1. digest   one file per task run with what the model itself reported and was given back, round by round. Read from
              ``config.json``, ``task-instruction.json`` and ``public/history/round-*.json`` only; host-private files
              are refused by ``experience_extract.public_file``.
  2. (outside this tool) a summariser reads the digests and writes candidate lessons as JSON.
  3. ingest   checks every candidate (evidence exists; no scene coordinates; no scoring wording; source rule), merges it
              into the library, recomputes each lesson's status, writes the batch summary for the user.
  4. export   the folder one task run would receive: counted cards plus the lessons the user approved. Preview only --
              ``--todos-run-memory-hindsight`` is still refused at start.

Status of a lesson:
  candidate  seen in fewer than RECUR task runs
  recurring  seen in RECUR or more (a cross-task lesson also needs two tasks); still not given to any model
  approved   the user read the wording and approved it (``decisions.json``); only now may it reach a model
  verified   a paired comparison (same task, layout, model; library off / on) is recorded for it
  retired    withdrawn (tool changed, contradicted, or the user said so)

Usage:
  experience_library.py digest --root <generic> --library <dir> --batch NAME --runs task/run [task/run ...]
  experience_library.py ingest --root <generic> --library <dir> --batch NAME --candidates file.json [file.json ...]
  experience_library.py decide --library <dir> --id LESSON --status approved|retired|verified --by user --note "..."
  experience_library.py export --library <dir> --dataset <exp dir> --robot b601 --mode sensor_only --task T --layout L --tools a,b --out <dir>
"""
import argparse
import collections
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import experience_extract as X

SCHEMA = 'zoetic.experience.lesson.v1'
RECUR = 3
LESSON_LEVELS = ('plan', 'skill', 'action')
REPORT_FIELDS = ('previous_result', 'observation', 'judgement', 'uncertainty', 'needed_information', 'next_action', 'verification')
# Wording that would tell a model how it is scored. A lesson containing it is not refused (the user decided on 2026-11-13
# that such knowledge may reach a model through long-term memory only) but it is flagged and needs the user's approval.
SCORING_WORDS = re.compile(r'\b(scor\w*|reward\w*|benchmark\w*|evaluat\w*|success (condition|criteri\w+)|graded|grader)\b|评分|得分|成功条件|评测|判定为成功', re.I)
# Scene coordinates in free text (v0.4.32, after the v0.4.31 review found "table z approximately 0.7655 m" passing):
#   a bracketed or parenthesised group of two or more numbers, scientific notation included: [0.1, 2e-1], (320, 240)
#   three or more decimals in a row without brackets: 0.12, -0.23, 0.84
#   an axis (x y z u v, or x/y, xyz, uv) followed by a value, with or without connecting words and a unit:
#     z=0.78, z approximately 0.7655 m, y near -0.188 m, u 320, x/y of about 0.1 / 0.2, z 约 0.77 米
# Robot readings such as finger opening, joint names or control-step counts have no axis letter and do not match.
_NUM = r'[-+−]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?'
_DEC = r'[-+−]?\d*\.\d+(?:[eE][-+]?\d+)?'
_UNIT = r'(?:\s*(?:mm|cm|m|px|pixels?|met(?:er|re)s?)\b|\s*(?:毫米|厘米|米|像素))?'
_AXIS = r'(?<![A-Za-z0-9_.\-])(?:xyz|xy|uv|[xyzuv])(?:\s*[,/]\s*[xyzuv])*(?:[-\s]*(?:coordinates?|axis|values?|positions?))?(?![A-Za-z0-9_])'
_CONNECT = r'(?:[=≈≃~:]|\b(?:is|was|of|at|near|around|about|approx(?:imately|\.)?|roughly|close\s+to|between|from)\b|约|大约|为|是|在)'
COORDINATE_PATTERNS = (
    rf'[\[(]\s*{_NUM}\s*(?:,\s*{_NUM}\s*)+[\])]{_UNIT}',
    rf'(?<![A-Za-z0-9_.]){_DEC}(?:\s*,\s*{_DEC}){{2,}}{_UNIT}',
    rf'{_AXIS}(?:\s*{_CONNECT}\s*|\s+){{1,4}}{_NUM}{_UNIT}(?:\s*(?:and|to|–|/)\s*{_NUM}{_UNIT})*',
)
COORDINATES = re.compile('|'.join(f'(?:{p})' for p in COORDINATE_PATTERNS), re.I)
# Text that may still hold a position after COORDINATES was removed: an axis letter or a position word close to a number in
# the same clause. Not removed (it also matches relative statements such as "position 30 mm above"); a record holding it
# is marked needs_review instead of being called clean. Relative distances in these runs are mostly written in mm.
_HINT_AXIS_OR_WORD = re.compile(rf'(?:(?<![A-Za-z0-9_.\-])[xyzuv](?![A-Za-z0-9_])|coordinat\w*|position\w*|locat(?:ed|ion)\w*|world|frame|pixel\w*|centroid|cent(?:er|re)\w*|坐标|位置|像素)'
                                rf'[^\d\n.;,，；。]{{0,20}}?{_NUM}', re.I)
# v0.4.35 (Codex review 2026-11-16 R03). "Table height estimated near 0.75–0.76 m" stayed in a record marked scrubbed: the
# old rule wanted the number within 12 characters of "height" and a plain "<decimal> m", so a range, a longer connective,
# cm / mm / 米 and whole numbers all passed. A length is now a number or a range of numbers with a length unit; it is a
# hint when it follows a word for a place or a size of the scene within 40 characters, when it is a destination in metres
# ("to 0.84 m", "at approximately 1.03 m"), when it is followed by "high" / "tall" or a place relative to the robot, or
# when it is a metre value written to the millimetre. A hint is NOT removed: the record is marked needs_review.
# What the robot reads about itself is not a scene coordinate (finger opening, joint value, position error, how far an arm
# moved): a length is left alone when one of those words stands right before it. Until v0.4.34 "finger_sum 0.034 m" and
# "finger opening 0.004 m" were themselves marked for review by the millimetre rule.
_LEN_NUM = r'(?:\d+(?:\.\d+)?|\.\d+)'
_LEN_UNIT = r'(?:(?:mm|cm|m|met(?:er|re)s?)\b|毫米|厘米|米)'
_METRE = r'(?:(?:m|met(?:er|re)s?)\b|米)'
_TO = r'(?:–|—|-|~|〜|\bto\b|\band\b|至|到)'
_LENGTH = rf'(?P<n>{_LEN_NUM})(?:\s*{_TO}\s*{_LEN_NUM})?\s*{_LEN_UNIT}'
_PLACE = (r'(?:\b(?:table\w*|desk\w*|counter\w*|support\w*|surface|platform|shelf|floor|rim|slot|top|height|elevation|level|high)\b'
          r'|桌面|台面|桌子|高度|高)')
_OWN_WORDS = (r'finger\w*|gripper\w*|jaw\w*|opening|joint\w*|error|toleranc\w*|residual|remaining|within|offset|clearance|short of|'
              r'手指|夹爪|开度|误差|容差|关节')
_MOVED_WORDS = r'lift\w*|rais\w*|mov\w*|retreat\w*|travel\w*|shift\w*|advanc\w*|back\w*|descend\w*|lower\w*|\bby|抬高|抬起|移动|后退|前进|下降'
ROBOT_OWN = re.compile(_OWN_WORDS, re.I)                         # before a destination: only the robot's own readings excuse it
ROBOT_OWN_OR_MOVED = re.compile(_OWN_WORDS + '|' + _MOVED_WORDS, re.I)
# v0.4.43 (Codex review 2026-11-17, R03 again). The excuse of v0.4.35 looked for one of those words anywhere in the 28
# characters before the number, so "Gripper open; table height 0.765 m", "Lift complete; table height 0.765 m" and
# "Error cleared. Table at 0.765 m" were called clean: the word stood in another clause, or the number described the
# table and not the gripper. The word must now describe this number: it stands in the same clause (nothing after the
# last ; . , ! ? or line break before the number counts), and between the last such word and the number there are only
# filler words ("the", "of", "at", "about", "height" ...). Any other word in between - a thing of the scene, another
# number, a unit - leaves the length marked for review. Known limit: "gripper at 0.84 m" still passes as the robot's own.
_CLAUSE_END = re.compile(r'[;；。!?！？\n]|[.,](?=\s)|，')
_FILLER = re.compile(r'\b(?:a|an|the|of|is|was|are|were|be|at|to|about|approx|approximately|roughly|around|near|nearly|only|just|up|down|now|still|'
                     r'total|sum|value|reading|reads?|measured|estimated?|height|distance|width|gap|amount|another|further|more|achieved|remained|span|it|them|least|most)\b'
                     r'|大约|约|为|是|了|[\s:=≈≃~()\[\]"\'_.,-]+', re.I)


def excused(words, text, at):
    """True when one of the robot's own words describes the number that starts at text[at]."""
    window = text[max(0, at - 28):at]; cut = None
    for cut in _CLAUSE_END.finditer(window): pass
    if cut is not None: window = window[cut.end():]
    last = None
    for last in words.finditer(window): pass
    return last is not None and not _FILLER.sub('', window[last.end():]).strip()


HINT_RULES = (
    # (name, pattern, words that excuse the number when they describe it: see excused())
    ('axis letter or position word, then a number', _HINT_AXIS_OR_WORD, None),
    ('place or size word, then a length', re.compile(rf'{_PLACE}[^\d\n;；。]{{0,40}}?{_LENGTH}', re.I), ROBOT_OWN_OR_MOVED),
    # 'to' right after a number is the middle of a range ("moved 0.58 to 0.67 m"), not a destination
    ('destination in metres', re.compile(rf'(?:(?<![\d.])(?<![\d.]\s)\b(?:to|at)\b|(?<![\d.])(?<![\d.]\s)(?:到|至)|在)[^\d\n.;,，；。]{{0,24}}?(?P<n>{_LEN_NUM})(?:\s*{_TO}\s*{_LEN_NUM})?\s*{_METRE}', re.I), ROBOT_OWN),
    ('length, then high / tall / a place relative to the robot',
     re.compile(rf'{_LENGTH}\s*(?:\b(?:high|tall)\b|高|(?:above|over)\s+the\s+(?:floor|ground|base)|(?:in\s+front\s+of|behind|from|to\s+the\s+(?:left|right)\s+of)\s+(?:the\s+)?(?:robot|base|arm)\b)', re.I), None),
    ('metre value to the millimetre', re.compile(rf'(?<![A-Za-z0-9_.])[-+−]?(?P<n>\d+\.\d{{3,}})\s*m\b', re.I), ROBOT_OWN_OR_MOVED),
)


class _Hints:
    """Text that may still hold a position after COORDINATES was removed. Used like a compiled pattern (finditer, search).

    Not removed (a hint also matches relative statements such as "position 30 mm above"); a record holding one is marked
    needs_review instead of being called clean."""

    def finditer(self, text):
        hits = {}
        for _, pattern, excuse in HINT_RULES:
            for match in pattern.finditer(text):
                if excuse is not None:
                    if excused(excuse, text, match.start('n')): continue
                hits.setdefault(match.start(), match)
        return iter(hits[k] for k in sorted(hits))

    def search(self, text): return next(self.finditer(text), None)


COORDINATE_HINT = _Hints()


# --- 1. digest ---------------------------------------------------------------------------------------------------------
def short(value, limit=260):
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, separators=(',', ':'))
    text = re.sub(r'\s+', ' ', text)
    return text if len(text) <= limit else text[:limit] + f' …(+{len(text) - limit} chars)'


def result_line(name, result):
    """What the model was told about one call, in one line: outcome, code and the few fields a reader needs."""
    outcome, code, facts = X.classify(name, result); keep = {}
    if isinstance(result, dict):
        for key in ('reached', 'remaining_m', 'error_xyz_m', 'accept_error_m', 'grip_state', 'finger_sum_m', 'gripper_opened', 'retreated',
                    'stop_reason', 'termination', 'tool_calls_made', 'reason', 'error', 'status', 'object_width_estimate'):
            if result.get(key) is not None: keep[key] = result[key]
        if name == 'run_program' and result.get('calls'):
            keep['calls'] = [' '.join(str(v) for v in (c.get('tool'), c.get('execution_status') or c.get('grip_state') or ('reached' if c.get('reached') else None), c.get('failure_code')) if v)
                             for c in result['calls'] if isinstance(c, dict)]
    return f'{outcome}' + (f' [{code}]' if code else '') + (' ' + short(keep, 420) if keep else '')


def digest(info, run_dir):
    """Markdown record of one task run as the model lived it. Coordinates stay in (the summariser needs them to follow
    what happened); they are removed again when a lesson is checked."""
    task_file = Path(run_dir) / 'task-instruction.json'
    instruction = (X.load(X.public_file(task_file), {}) or {}).get('instruction', 'not recorded')
    lines = [f'# {info["ref"]}', '',
             f'- task: {info["task"]}, layout {info["layout_id"]}; robot {info["robot"]}; model {info["model"]}; harness {info["harness_release"]}',
             f'- information mode: {info["information_mode"]}; our added prompt text: {"off (clean)" if info.get("clean_prompts") else "on"}; '
             f'single-run memory: {"on" if info["memory"]["single_run_memory_hindsight"] else "off"}; rounds recorded: {info["rounds"]}',
             f'- instruction given to the model: {instruction}',
             '- this record holds only what the model reported and what was returned to it; it says nothing about the offline score', '']
    for path in info['_rounds']:
        record = X.load(path, {}) or {}; report = record.get('report') or {}
        lines.append(f'## round {record.get("round")}')
        for field in REPORT_FIELDS:
            if report.get(field): lines.append(f'- {field}: {short(report[field], 700)}')
        for index, entry in enumerate(record.get('tool_results') or []):
            if not isinstance(entry, dict) or not entry.get('name'): continue
            arguments = dict(entry.get('arguments') or {}) if isinstance(entry.get('arguments'), dict) else {}
            lines.append(f'- call {index} {entry["name"]} {short(arguments, 520)} -> {result_line(entry["name"], entry.get("result"))}')
        lines.append('')
    return '\n'.join(lines)


def write_digests(root, library, batch, refs):
    folder = Path(library) / 'batches' / batch / 'digests'; listed = []
    for ref in refs:
        run_dir = Path(root) / ref; info = X.run_info(run_dir)
        if info is None: raise SystemExit(f'no public history: {ref}')
        text = digest(info, run_dir); name = ref.replace('/', '--') + '.md'
        X.write(folder / name, text)
        listed.append({k: v for k, v in info.items() if not k.startswith('_')} | {'digest': name, 'digest_chars': len(text)})
    X.write(Path(library) / 'batches' / batch / 'runs.json', json.dumps(listed, indent=1, ensure_ascii=False))
    return listed


# --- 3. check, merge, status ----------------------------------------------------------------------------------------------
def texts_of(lesson):
    return [str(lesson.get(key) or '') for key in ('title_en', 'title_zh', 'when_en', 'when_zh', 'do_en', 'do_zh', 'seen_en', 'seen_zh')]


def check_lesson(lesson, sources, root=None):
    """(errors, flags). Errors keep a lesson out of the library; flags are shown to the user."""
    errors, flags = [], []
    for key in ('id', 'level', 'category', 'title_en', 'title_zh', 'when_en', 'when_zh', 'do_en', 'do_zh', 'seen_en', 'seen_zh', 'scope', 'evidence'):
        if not lesson.get(key): errors.append(f'missing {key}')
    if errors: return errors, flags
    category = X.CATEGORIES.get(lesson['category'])
    if lesson['level'] not in LESSON_LEVELS: errors.append(f'level {lesson["level"]} is not one of {LESSON_LEVELS}')
    if category is None: errors.append(f'unknown category {lesson["category"]}')
    elif category['level'] != lesson['level']: errors.append(f'category {lesson["category"]} belongs to level {category["level"]}, not {lesson["level"]}')
    if not re.fullmatch(r'[a-z_]+/[a-z0-9_]+/[a-z0-9-]+', str(lesson['id'])): errors.append('id must be category/robot/slug')
    scope = lesson['scope'] if isinstance(lesson['scope'], dict) else {}
    if scope.get('information_mode') not in X.MODE_GROUPS: errors.append('scope.information_mode must be sensor_only or direct_read')
    if not scope.get('robot'): errors.append('scope.robot missing')
    seen_runs = []
    for item in lesson['evidence'] if isinstance(lesson['evidence'], list) else []:
        ref = item.get('run') if isinstance(item, dict) else None; source = sources.get(ref)
        if source is None: errors.append(f'evidence run not in this library: {ref}'); continue
        if any(part.startswith('private') for part in Path(str(ref)).parts): errors.append(f'evidence from a host-private path: {ref}'); continue
        if not isinstance(item.get('round'), int) or not 0 <= item['round'] < source['rounds']: errors.append(f'evidence round does not exist: {ref} round {item.get("round")}'); continue
        if root is not None and not (Path(root) / ref / 'public' / 'history' / f'round-{item["round"]:04d}.json').is_file():
            errors.append(f'evidence round file missing: {ref} round {item["round"]}'); continue
        if source['robot'] != scope.get('robot'): errors.append(f'evidence from another robot: {ref}')
        if X.mode_group(source['information_mode']) != scope.get('information_mode'): errors.append(f'evidence from another information mode: {ref}')
        if source.get('driver') != 'model': errors.append(f'evidence from a run without isolation and audit: {ref}')
        seen_runs.append(source)
    if not seen_runs and not errors: errors.append('no usable evidence')
    tasks = {s['task'] for s in seen_runs}
    if category and category['sources'] == 'same_task_other_layout':
        if not scope.get('task'): errors.append('a task-procedure lesson needs scope.task')
        elif tasks - {scope['task']}: errors.append(f'task-procedure lesson for {scope["task"]} cites other tasks: {sorted(tasks - {scope["task"]})}')
    elif scope.get('task'): errors.append(f'category {lesson["category"]} is cross-task; scope.task must be empty')
    joined = '\n'.join(texts_of(lesson))
    if scope.get('information_mode') == 'sensor_only' and COORDINATES.search(joined):
        errors.append('scene coordinates in the text of a sensor-only lesson: ' + COORDINATES.search(joined).group(0)[:40])
    if SCORING_WORDS.search(joined): flags.append('scoring wording: ' + SCORING_WORDS.search(joined).group(0))
    if category and category.get('proposed'): flags.append(f'category {lesson["category"]} is proposed, not confirmed by the user')
    return errors, flags


def status_of(lesson, sources, decision=None):
    if decision and decision.get('status') in ('approved', 'verified', 'retired'): return decision['status']
    runs = {e['run'] for e in lesson['evidence']}; tasks = {sources[r]['task'] for r in runs if r in sources}
    cross_task = X.CATEGORIES[lesson['category']]['sources'] == 'all_runs' and lesson['level'] != 'action'
    return 'recurring' if len(runs) >= RECUR and (len(tasks) >= 2 or not cross_task) else 'candidate'


def read_library(library):
    library = Path(library)
    # A missing file is a new library; a file that exists but does not parse stops here (X.UnreadableFile) before anything is written.
    lessons = {item['id']: item for item in X.load(library / 'lessons.json', [], list)}
    return lessons, X.load(library / 'decisions.json', {}, dict), {s['ref']: s for s in X.load(library / 'sources.json', [], list)}


def ingest(root, library, batch, candidate_files):
    """Check the candidates of one batch and merge them. A candidate with the id of an existing lesson adds its
    evidence to that lesson (the wording of the existing lesson is kept; the new wording is listed in the summary)."""
    library = Path(library); lessons, decisions, sources = read_library(library)
    for row in X.load(library / 'batches' / batch / 'runs.json', [], list): sources[row['ref']] = row
    # every candidate file is read before anything is written: a missing or unreadable one stops the ingest
    candidates = []
    for file in candidate_files:
        if not Path(file).is_file(): raise X.UnreadableFile(f'candidate file not found: {file}')
        candidates.append((file, X.load(file, None, list)))
    before = {key: status_of(item, sources, decisions.get(key)) for key, item in lessons.items()}
    added, grown, refused, flagged = [], [], [], {}
    for file, items in candidates:
        for item in items:
            if not isinstance(item, dict): refused.append({'id': None, 'file': Path(file).name, 'errors': [f'not a JSON object: {type(item).__name__}']}); continue
            errors, flags = check_lesson(item, sources, root)
            if errors: refused.append({'id': item.get('id'), 'file': Path(file).name, 'errors': errors}); continue
            if flags: flagged[item['id']] = flags
            item = {k: item[k] for k in ('id', 'level', 'category', 'title_en', 'title_zh', 'when_en', 'when_zh', 'do_en', 'do_zh', 'seen_en', 'seen_zh', 'scope', 'evidence')}
            item['evidence'] = [{'run': e['run'], 'round': e['round'], 'supports': e.get('supports', True), 'note': str(e.get('note') or '')[:200]} for e in item['evidence']]
            old = lessons.get(item['id'])
            if old is None:
                lessons[item['id']] = dict(item, schema=SCHEMA, origin='lesson', first_batch=batch, batches=[batch], flags=flags); added.append(item['id'])
            else:
                known = {(e['run'], e['round']) for e in old['evidence']}
                old['evidence'] += [e for e in item['evidence'] if (e['run'], e['round']) not in known]
                if batch not in old['batches']: old['batches'].append(batch)
                old['flags'] = sorted(set(old.get('flags') or []) | set(flags)); grown.append(item['id'])
    for key, item in lessons.items(): item['status'] = status_of(item, sources, decisions.get(key))
    moved = [{'id': key, 'from': before[key], 'to': item['status']} for key, item in lessons.items() if key in before and before[key] != item['status']]
    X.write(library / 'sources.json', json.dumps(sorted(sources.values(), key=lambda s: s['ref']), indent=1, ensure_ascii=False))
    X.write(library / 'lessons.json', json.dumps(sorted(lessons.values(), key=lambda l: (LESSON_LEVELS.index(l['level']), l['id'])), indent=1, ensure_ascii=False))
    report = {'batch': batch, 'generated_unix_s': time.time(), 'task_runs': len(X.load(library / 'batches' / batch / 'runs.json', [], list)),
              'added': added, 'evidence_added_to': sorted(set(grown)), 'refused': refused, 'flagged': flagged, 'status_changes': moved,
              'library': dict(collections.Counter(f'{l["level"]}:{l["status"]}' for l in lessons.values()))}
    X.write(library / 'batches' / batch / 'ingest.json', json.dumps(report, indent=1, ensure_ascii=False))
    X.write(library / 'batches' / batch / 'summary.zh.md', summary(report, lessons, sources))
    return report


STATUS_ZH = {'candidate': '候选', 'recurring': '多次出现', 'approved': '你已批准', 'verified': '成对比较过', 'retired': '已撤下', 'counted': '统计'}


def lesson_zh(item, sources):
    runs = sorted({e['run'] for e in item['evidence']}); against = [e for e in item['evidence'] if not e.get('supports', True)]
    scope = item['scope']; where = scope.get('task') or '所有任务'
    lines = [f'### {item["title_zh"]}', '',
             f'- 层级：{X.LEVELS[item["level"]]}；类别：{X.CATEGORIES[item["category"]]["zh"]}；适用：{where}，{"仅传感器模式" if scope["information_mode"] == "sensor_only" else "仿真直读模式"}；状态：{STATUS_ZH[item["status"]]}',
             f'- 什么情况：{item["when_zh"]}', f'- 怎么做：{item["do_zh"]}', f'- 模型当时看到的结果：{item["seen_zh"]}',
             f'- 证据：{len(runs)} 次任务运行（{len({sources[r]["task"] for r in runs if r in sources})} 个任务），{len(item["evidence"])} 处' +
             (f'；其中 {len(against)} 处是反例' if against else '') + '：' + '、'.join(f'{e["run"]} 第 {e["round"]} 轮' for e in item['evidence'][:6]) + ('…' if len(item['evidence']) > 6 else '')]
    if item.get('flags'): lines.append('- 需要你留意：' + '；'.join(item['flags']))
    return lines + [f'- 编号：`{item["id"]}`', '']


def summary(report, lessons, sources):
    lines = [f'# 本批经验小结：{report["batch"]}', '',
             f'- 本批 {report["task_runs"]} 次任务运行；新写入 {len(report["added"])} 条，给已有条目补证据 {len(report["evidence_added_to"])} 条，检查没通过 {len(report["refused"])} 条',
             '- 条目只依据模型当时自己的报告和它拿到的工具结果，没有读离线评分',
             '- 状态是"候选"或"多次出现"的条目不会交给任何模型；要你批准原文之后才可以', '']
    for level in LESSON_LEVELS:
        mine = [lessons[key] for key in report['added'] + report['evidence_added_to'] if lessons[key]['level'] == level]
        if not mine: continue
        lines += [f'## {X.LEVELS[level]}层（{len(mine)} 条）', '']
        for item in mine: lines += lesson_zh(item, sources)
    if report['status_changes']:
        lines += ['## 状态变化', ''] + [f'- `{m["id"]}`：{STATUS_ZH[m["from"]]} → {STATUS_ZH[m["to"]]}' for m in report['status_changes']] + ['']
    if report['refused']:
        lines += ['## 检查没通过（没有写入）', ''] + [f'- `{r["id"]}`：' + '；'.join(r['errors']) for r in report['refused']] + ['']
    return '\n'.join(lines) + '\n'


# --- 4. what one task run would receive -----------------------------------------------------------------------------------
def lesson_card(item):
    """A lesson in the shape ``experience_extract.select`` works on."""
    scope = item['scope']
    return dict(item, kind='method', contains_scene_coordinates=False,
                applies_to={'robot': scope['robot'], 'tools': scope.get('tools') or [], 'information_modes': list(X.MODE_GROUPS[scope['information_mode']])},
                evidence={'source_runs': sorted({e['run'] for e in item['evidence']})}, lesson_evidence=item['evidence'])


def lesson_en(item):
    runs = {e['run'] for e in item['lesson_evidence']}
    return '\n'.join([f'# {item["title_en"]}', '', f'When: {item["when_en"]}', '', f'What was done: {item["do_en"]}', '',
                      f'What the model saw afterwards: {item["seen_en"]}', '',
                      f'Seen in {len(runs)} earlier task runs. This is a record of what happened, not a rule and not proof about the current scene. Id: {item["id"]}', ''])


def export(library, dataset, robot, mode, task, layout, tools, out, include_unapproved=False):
    lessons, _, sources = read_library(library)
    counted = X.load(Path(dataset) / 'cards.json', [], list); counted_sources = {s['ref']: s for s in X.load(Path(dataset) / 'sources.json', [], list)}
    written = [lesson_card(dict(item, status='approved') if include_unapproved and item['status'] in ('candidate', 'recurring') else item) for item in lessons.values()]
    kept, held = X.select(counted + written, robot, mode, task, layout, tools, {**counted_sources, **sources})
    manifest = X.load(Path(dataset) / 'manifest.json', {}, dict)
    index = ['# Experience from earlier task runs', '',
             'Records from earlier task runs of this harness: counts of tool results, and notes on what was done and what was seen afterwards.',
             'They are not rules and not proof about the current scene. Read a file when its title matches what you are about to do.', '']
    for level, heading in (('plan', 'Planning the task'), ('skill', 'Doing one sub-goal'), ('action', 'Using one tool'), ('fact', 'Readings of the robot itself')):
        mine = [c for c in kept if c.get('level') == level]
        if not mine: continue
        index += [f'## {heading}', '']
        for item in mine:
            file = level + '/' + item['id'].replace('/', '--') + '.md'
            X.write(Path(out) / file, lesson_en(item) if item.get('origin') == 'lesson' else X.markdown([item], manifest, 'en'))
            index.append(f'- {file}: {item["title_en"]}')
        index.append('')
    X.write(Path(out) / 'INDEX.md', '\n'.join(index) + '\n')
    record = {'for': {'robot': robot, 'mode': mode, 'task': task, 'layout_id': layout, 'tools': tools}, 'dataset': manifest.get('name'),
              'given': [c['id'] for c in kept], 'held_back': held, 'preview_with_unapproved_lessons': include_unapproved,
              'source_task_runs': sorted({ref for c in kept for ref in c['evidence']['source_runs']})}
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0]); sub = parser.add_subparsers(dest='command', required=True)
    for name in ('digest', 'ingest', 'decide', 'export'):
        cmd = sub.add_parser(name); cmd.add_argument('--library', required=True)
        cmd.add_argument('--outside-container', action='store_true', help='tests only')
        if name in ('digest', 'ingest'): cmd.add_argument('--root', required=True); cmd.add_argument('--batch', required=True)
        if name == 'digest': cmd.add_argument('--runs', nargs='+', required=True)
        if name == 'ingest': cmd.add_argument('--candidates', nargs='+', required=True)
        if name == 'decide':
            cmd.add_argument('--id', required=True); cmd.add_argument('--status', required=True, choices=('approved', 'verified', 'retired'))
            cmd.add_argument('--by', required=True); cmd.add_argument('--note', default='')
        if name == 'export':
            cmd.add_argument('--dataset', required=True); cmd.add_argument('--robot', required=True); cmd.add_argument('--mode', required=True)
            cmd.add_argument('--task'); cmd.add_argument('--layout', type=int); cmd.add_argument('--tools'); cmd.add_argument('--out', required=True)
            cmd.add_argument('--include-unapproved', action='store_true', help='preview for the user only: also write lessons that are not approved')
    args = parser.parse_args(argv)
    try: return run_command(args)
    except X.UnreadableFile as error: raise SystemExit(f'stopped, nothing written: {error}')


def run_command(args):
    library = Path(args.library) if args.outside_container else X.container_path(args.library)
    if args.command == 'digest':
        print(json.dumps([{'ref': r['ref'], 'digest_chars': r['digest_chars']} for r in write_digests(args.root, library, args.batch, args.runs)], indent=1))
    elif args.command == 'ingest':
        report = ingest(args.root, library, args.batch, args.candidates)
        print(json.dumps({k: report[k] for k in ('batch', 'added', 'evidence_added_to', 'refused', 'flagged', 'status_changes', 'library')}, indent=1, ensure_ascii=False))
    elif args.command == 'decide':
        lessons, decisions, sources = read_library(library)
        if args.id not in lessons: raise SystemExit(f'no such lesson: {args.id}')
        decisions[args.id] = {'status': args.status, 'by': args.by, 'note': args.note, 'unix_s': time.time()}
        X.write(library / 'decisions.json', json.dumps(decisions, indent=1, ensure_ascii=False))
        for key, item in lessons.items(): item['status'] = status_of(item, sources, decisions.get(key))
        X.write(library / 'lessons.json', json.dumps(list(lessons.values()), indent=1, ensure_ascii=False))
        print(json.dumps({args.id: lessons[args.id]['status']}))
    else:
        out = Path(args.out) if args.outside_container else X.container_path(args.out)
        print(json.dumps(export(library, args.dataset, args.robot, args.mode, args.task, args.layout, args.tools.split(',') if args.tools else None, out, args.include_unapproved), indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
