"""Preflight of a local policy server before a formal run (the local-model counterpart of the CLI qualification).

  python lp_preflight.py models/qwen-27b.json <output-dir>

Checks, each against the real server: loopback endpoint; the served model is listed; a schema-constrained
step reply parses and validates; the model reads a test image; which image-coordinate convention its
answers follow. Writes <output-dir>/local-policy-preflight.json. A check that was not run is not a pass.
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def test_image(path):
    from PIL import Image, ImageDraw
    image = Image.new('RGB', (640, 480), (200, 200, 200)); draw = ImageDraw.Draw(image)
    draw.rectangle([100, 180, 220, 300], fill=(210, 30, 30)); draw.rectangle([420, 180, 540, 300], fill=(30, 60, 210))
    image.save(path, quality=75)
    return {'red_centre_px': [160, 240], 'red_centre_norm1000': [250, 501]}


def main(model_file, out):
    from lp_client import LocalChat
    from lp_policy import step_schema, parse
    from lp_skills import SKILLS, validate
    settings = json.loads(Path(model_file).read_text()); out = Path(out); public = out/'public'; public.mkdir(parents=True, exist_ok=True)
    truth = test_image(public/'test.jpg'); checks = {}
    client = LocalChat(settings, out, public); checks['loopback_endpoint'] = {'passed': True, 'endpoint': settings['endpoint']}
    listed = [m.get('id') for m in json.loads(client.opener.open(settings['endpoint'].rstrip('/') + '/models').read()).get('data', [])]
    checks['model_listed'] = {'passed': settings['served_model'] in listed, 'listed': listed}
    names = list(SKILLS)
    reply = client.chat('Reply with one JSON step. Skills: ' + ', '.join(names), 'Choose the skill look with views ["head"].', [],
                        step_schema(names, settings.get('schema', 'strict') == 'strict'))
    step, error = parse(reply['text'])
    if not error:
        s = SKILLS.get(step['action']['skill'])
        error = 'unknown skill' if s is None else validate({'type': 'object', 'properties': s['args'], 'required': s['required']}, step['action']['args'])
    checks['constrained_step'] = {'passed': error is None, 'error': error, 'latency_s': reply['latency_s'],
                                  'tokens_reported': reply['input_tokens'] is not None}
    seen = client.chat('Answer with one word.', 'What colour is the square on the left side of the image?', [('test', '/test.jpg')])
    checks['reads_image'] = {'passed': 'red' in seen['text'].lower(), 'answer': seen['text'][:80]}
    where = client.chat('Reply with JSON only.', 'Give the centre of the red square as {"u": number, "v": number} in the image coordinates you normally use.',
                        [('test', '/test.jpg')])
    try:
        text = where['text']; point = json.loads(text[text.find('{'):text.rfind('}') + 1]); u, v = float(point['u']), float(point['v'])
        fit = {name: round(((u - c[0])**2 + (v - c[1])**2)**.5, 1) for name, c in (('pixels', truth['red_centre_px']), ('norm1000', truth['red_centre_norm1000']))}
        best = min(fit, key=fit.get)
        checks['pixel_convention'] = {'passed': best == settings.get('pixels', 'norm1000') and fit[best] <= 60, 'answer': [u, v], 'distance': fit, 'configured': settings.get('pixels', 'norm1000')}
    except Exception as exc:
        checks['pixel_convention'] = {'passed': False, 'error': type(exc).__name__, 'answer': where['text'][:120]}
    proof = {'model_file': str(model_file), 'settings': settings, 'checks': checks, 'passed': all(c['passed'] for c in checks.values()), 'finished': time.time()}
    (out/'local-policy-preflight.json').write_text(json.dumps(proof, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: v['passed'] for k, v in checks.items()}), 'PASSED' if proof['passed'] else 'FAILED')
    return 0 if proof['passed'] else 2


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1], sys.argv[2]))
