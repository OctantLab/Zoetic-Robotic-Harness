#!/usr/bin/env python3
"""Hand-written advice register (experience library, class "hand-written"; user decision 2026-11-14).

Group: record and check. The advice sentences the harness authors wrote for the model (``[[guide]]`` marks in the manual
files, ``guide(...)`` calls in Python; see ``robodojo_generic/prompt_mode.py``) belong to the experience library as a
class of their own: written by people, not derived from task-run records, and treated as *unverified* until a paired
comparison says otherwise. This tool keeps the register (``handwritten_advice.json``) in step with the code.

It does not change what any model is given: the text stays where it is, ``--clean`` still switches all of it off, and
nothing here is read by the launcher. Changing or removing a passage is a change to model-facing text and needs the
user to see the wording first.

Register:
  spans     every marked passage, as it is in the code (file, text, plain replacement, where it reaches the model,
            under which switch, first commit that has it) and the item(s) it belongs to
  items     the distinct pieces of advice (one card each): Chinese one-liner, level, category, status, flags
  upstream  advice phrases that come from ORA's tool definitions (``formal_tools.CLEAN_PHRASES``); not ours
  not_advice  marked text that is not advice (a heading fragment)

Status of an item: unverified -> followed (records show the model did what it says) -> compared (paired runs) ->
approved | retired. Only the user moves an item to approved or retired.

Usage:
  handwritten_advice.py check [--source DIR] [--register FILE]     exit 1 when code and register differ
  handwritten_advice.py cards --out FILE.md                        Chinese cards with the original wording
"""
import argparse
import ast
import collections
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'robodojo_generic'
REGISTER = HERE / 'handwritten_advice.json'
SCHEMA = 'zoetic.experience.handwritten.v1'
SPAN = re.compile(r'\[\[guide(?:\|(.*?))?\]\](.*?)\[\[/guide\]\]', re.S)
LEVELS = ('plan', 'skill', 'action', 'fact')
STATUSES = ('unverified', 'followed', 'compared', 'approved', 'retired')
DELIVERY = ('system', 'tool_definition', 'tool_result')
LEVEL_ZH = {'plan': '规划', 'skill': '做法', 'action': '动作细节', 'fact': '机器人事实'}
STATUS_ZH = {'unverified': '没验证过', 'followed': '记录里看得到模型照做过', 'compared': '成对比较过', 'approved': '你已批准', 'retired': '已撤下'}
DELIVERY_ZH = {'system': '系统说明', 'tool_definition': '工具说明', 'tool_result': '工具结果'}


def norm(text):
    """Line wraps and indentation of the source are not part of the wording."""
    return ' '.join((text or '').split())


def literal(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str): return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add): return literal(node.left) + literal(node.right)
    if isinstance(node, ast.JoinedStr):     # an f-string: the fixed words as written, each inserted value as {its expression}
        return ''.join(part.value if isinstance(part, ast.Constant) else '{' + ast.unparse(part.value) + '}' for part in node.values)
    raise ValueError('guide() argument is not a plain string: ' + ast.unparse(node))


def code_spans(source=SOURCE):
    """Every marked passage in the manuals and the Python files, in file order."""
    source = Path(source); found = []
    for path in sorted(source.glob('*.txt')):
        text = path.read_text()
        for match in SPAN.finditer(text):
            found.append({'file': path.name, 'line': text.count('\n', 0, match.start()) + 1, 'kind': 'manual', 'where': '',
                          'text': norm(match.group(2)), 'clean': norm(match.group(1))})
    for path in sorted(source.glob('*.py')):
        if path.name.startswith('test_') or path.name == 'prompt_mode.py': continue
        tree = ast.parse(path.read_text()); owner = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                for inner in ast.walk(node): owner[id(inner)] = node.name      # innermost function wins (walk is outer first)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call): continue
            name = node.func.id if isinstance(node.func, ast.Name) else node.func.attr if isinstance(node.func, ast.Attribute) else None
            if name != 'guide' or not node.args: continue
            found.append({'file': path.name, 'line': node.lineno, 'kind': 'python', 'where': owner.get(id(node), ''),
                          'text': norm(literal(node.args[0])), 'clean': norm(literal(node.args[1])) if len(node.args) > 1 else ''})
    return sorted(found, key=lambda s: (s['file'], s['line']))


def upstream_phrases(source=SOURCE):
    """The (advice, plain replacement) pairs removed from ORA's tool definitions in clean mode."""
    tree = ast.parse((Path(source) / 'formal_tools.py').read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'CLEAN_PHRASES' for t in node.targets):
            return [[norm(old), norm(new)] for old, new in ast.literal_eval(node.value)]
    return []


def load(register=REGISTER):
    return json.loads(Path(register).read_text())


def key(span):
    return (span['file'], norm(span['text']), norm(span.get('clean', '')))


def check(source=SOURCE, register=REGISTER):
    """Problems as text lines; empty when the register and the code say the same."""
    data = load(register); problems = []
    if data.get('schema') != SCHEMA: problems.append(f'schema is {data.get("schema")!r}, expected {SCHEMA!r}')
    items = {item['id']: item for item in data['items']}
    if len(items) != len(data['items']): problems.append('item ids are not unique')
    for item in data['items']:
        if item.get('level') not in LEVELS: problems.append(f'{item["id"]}: level {item.get("level")!r}')
        if item.get('status') not in STATUSES: problems.append(f'{item["id"]}: status {item.get("status")!r}')
        if item.get('status') in ('approved', 'retired') and not (item.get('decision') or {}).get('by') == 'user':
            problems.append(f'{item["id"]}: status {item["status"]} needs a decision recorded as made by the user')
        if not item.get('zh'): problems.append(f'{item["id"]}: no Chinese one-liner')
    used = collections.Counter()
    for span in data['spans']:
        if span.get('delivery') not in DELIVERY: problems.append(f'{span["file"]}: delivery {span.get("delivery")!r}')
        for ref in span.get('items', []):
            used[ref] += 1
            if ref not in items: problems.append(f'{span["file"]}: unknown item {ref}')
        if not span.get('items'): problems.append(f'{span["file"]}: span without an item: {span["text"][:60]}')
    for ref in items:
        if not used[ref]: problems.append(f'{ref}: no span in the code carries this item')
    in_code = collections.Counter(key(s) for s in code_spans(source))
    in_register = collections.Counter(key(s) for s in data['spans'] + data.get('not_advice', []))
    for k in sorted((in_code - in_register).elements()):
        problems.append(f'in the code but not registered: {k[0]}: {k[1][:90]}')
    for k in sorted((in_register - in_code).elements()):
        problems.append(f'registered but not in the code (changed or removed): {k[0]}: {k[1][:90]}')
    if sorted(map(tuple, upstream_phrases(source))) != sorted(tuple(p['pair']) for p in data.get('upstream', [])):
        problems.append('formal_tools.CLEAN_PHRASES differs from the registered upstream phrases')
    return problems


def cards(register=REGISTER):
    """Chinese cards, one per item, with the original wording of every place it appears."""
    data = load(register); by_item = collections.defaultdict(list)
    for span in data['spans']:
        for ref in span['items']: by_item[ref].append(span)
    lines = ['# 人工撰写的建议（经验库单列的一类）', '',
             f'登记版本 harness-v{data["harness_version"]}。来源是手册和工具里我们自己写的文字，不是从任务运行记录里归纳的；'
             '状态从“没验证过”起。原文留在原处，本表只是登记。', '']
    for item in data['items']:
        lines += [f'## {item["id"]}　{item["zh"]}', '',
                  f'- 层级：{LEVEL_ZH[item["level"]]}；类别：{item["category_zh"]}；状态：{STATUS_ZH[item["status"]]}']
        if item.get('flags_zh'): lines.append('- 标注：' + '；'.join(item['flags_zh']))
        for span in by_item[item['id']]:
            lines.append(f'- 原文（{DELIVERY_ZH[span["delivery"]]}，{span["when_zh"]}；`{span["file"]}`，首次出现 {span["first_seen"]}）：')
            lines.append(f'  > {span["text"]}')
            if span.get('clean'): lines.append(f'  > 开无具体任务提示模式时换成：{span["clean"]}')
        lines.append('')
    if data.get('upstream'):
        lines += ['## ORA 原版工具定义里的建议（不是我们写的）', '']
        lines += [f'- `{p["pair"][0]}`' + (f' → `{p["pair"][1]}`' if p['pair'][1] else '') for p in data['upstream']]
    return '\n'.join(lines) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    c = sub.add_parser('check'); c.add_argument('--source', default=SOURCE); c.add_argument('--register', default=REGISTER)
    k = sub.add_parser('cards'); k.add_argument('--register', default=REGISTER); k.add_argument('--out', required=True)
    args = parser.parse_args(argv)
    if args.command == 'check':
        problems = check(args.source, args.register)
        for line in problems: print(line)
        data = load(args.register)
        print(f'{len(data["spans"])} spans, {len(data["items"])} items, {len(data.get("upstream", []))} upstream phrases: '
              + ('differences found' if problems else 'register matches the code'))
        return 1 if problems else 0
    Path(args.out).write_text(cards(args.register)); print(args.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
