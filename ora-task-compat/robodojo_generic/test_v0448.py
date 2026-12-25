"""v0.4.48 offline tests: policy model gpt-6.2-astra (user 2026-11-17); a native-tool proof admits runs of its own model only."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNTIME = HERE.parents[1] / 'ora-codex-cli/runtime'
NEW = 'gpt-6.2-astra'


def test_every_allow_list_names_the_model():
    assert "'gpt-6.1-sol','%s','deepseek-flash'" % NEW in (HERE / 'launch_formal.py').read_text()
    assert "'gpt-6.1-sol','%s','deepseek-flash'" % NEW in (HERE / 'formal_cli.py').read_text()
    assert "'%s'" % NEW in (RUNTIME / 'native_codex.py').read_text().split('DEEPSEEK_MODELS')[0]
    assert '"%s"' % NEW in (RUNTIME / 'providers.py').read_text()


def test_the_default_model_is_the_new_one_from_v0450():
    assert "'deepseek-v4-pro'),default='gpt-6.2-astra'" in (HERE / 'launch_formal.py').read_text()   # v0.4.48 kept gpt-6-astra; user 2026-11-17


def test_the_catalog_holds_one_entry_for_it_with_the_effort_the_harness_uses():
    models = json.loads((RUNTIME / 'model_catalog.json').read_text())['models']
    assert [m['slug'] for m in models].count(NEW) == 1
    entry = [m for m in models if m['slug'] == NEW][0]
    assert 'high' in [level['effort'] for level in entry['supported_reasoning_levels']]
    assert 'image' in entry['input_modalities']
    # the three models of before are still there, unchanged in order
    assert [m['slug'] for m in models][:3] == ['gpt-6-astra', 'gpt-6.1-terra', 'gpt-6.1-sol']


def test_the_proof_records_the_model_it_was_made_with_and_the_launcher_compares_it():
    qualify = (HERE / 'qualify_formal.py').read_text()
    assert "'model':json.loads((run/'request.json').read_text()).get('model','gpt-6-astra')" in qualify
    assert "'model':'gpt-6-astra','effort'" not in qualify
    launch = (HERE / 'launch_formal.py').read_text()
    assert "if proof.get('model')!=args.model:raise ValueError('qualification was made with model %s; this run uses %s'%(proof.get('model'),args.model))" in launch
    assert "--admission-mode',choices=('open','boundary','strict'),default='open'" in launch
    assert "--collection-batch',default=None" in launch
