"""v0.4.50 offline tests: robot scope of the proofs (Codex review of v0.4.49, item 01), archive lookup, default model."""
import json
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(WORK))


# ---- item 01 ---------------------------------------------------------------------------------------------------------------
def test_the_native_proof_reads_the_design_of_the_robot_it_was_asked_for_and_says_so():
    text = (HERE / 'qualify_formal.py').read_text()
    assert "robot_design=json.loads((run/'request.json').read_text()).get('robot') or 'b601';formal_io.ROBOT=robot_design" in text
    assert text.index('formal_io.ROBOT=robot_design') < text.index('public=initialize_public(run)')      # set before the design is published
    assert "'robot_design':robot_design" in text


def test_the_launcher_refuses_a_proof_that_covered_another_robot():
    launch = (HERE / 'launch_formal.py').read_text()
    assert "if not proof.get('robot_design') or proof.get('robot_design')!=args.robot:raise ValueError('qualification missing robot_design or read the public design of robot %s; this run uses %s" in launch
    assert "if models.get('grasp_candidates_compiled_for','b601')!=args.robot:raise ValueError('the SAM3 and Contact-GraspNet proof compiled grasp candidates for robot %s only" in launch
    assert "'grasp_candidates_compiled_for':'b601'" in (HERE / 'qualify_models.py').read_text()


def test_both_robots_publish_a_design_under_the_same_path():
    import formal_io
    text = (HERE / 'formal_io.py').read_text()
    assert "if robot_profile.load(ROBOT)['public_design']['kind'] == 'x5_assets':" in text and "tree.write(dest/'robot.urdf'" in text
    import robot_profile
    assert robot_profile.load('arx_x5')['public_design']['kind'] == 'x5_assets' and robot_profile.load('b601')['public_design']['kind'] != 'x5_assets'


# ---- archive lookup -----------------------------------------------------------------------------------------------------------
def packed(tmp_path, member_in_zip=True, zip_there=True):
    root = tmp_path / 'run'; (root / 'deep/er').mkdir(parents=True)
    (root / '_packed-smallfiles.index.json').write_text(json.dumps({'members': [{'path': 'deep/er/a.json'}]}))
    if zip_there:
        with zipfile.ZipFile(root / '_packed-smallfiles.zip', 'w') as z: z.writestr('deep/er/a.json' if member_in_zip else 'deep/er/other.json', '{}')
    return root / 'deep/er/a.json'


def lookup(path):
    done = subprocess.run([sys.executable, str(WORK / 'storage_maintenance.py'), 'resolve', str(path), '--tag', 'no-such-batch'], capture_output=True, text=True)
    return done.returncode, json.loads(done.stdout)


def test_a_packed_member_that_is_in_the_archive_is_found(tmp_path):
    code, found = lookup(packed(tmp_path))
    assert code == 0 and found['readable'] is True and found['steps'][-1]['member_in_archive'] is True


def test_an_index_entry_without_the_archive_is_not_a_find(tmp_path):
    code, found = lookup(packed(tmp_path, zip_there=False))
    assert code == 1 and found['readable'] is False and found['steps'][-1] == {**found['steps'][-1], 'archive_exists': False, 'member_in_archive': False}


def test_an_index_entry_whose_member_is_not_in_the_archive_is_not_a_find(tmp_path):
    code, found = lookup(packed(tmp_path, member_in_zip=False))
    assert code == 1 and found['readable'] is False and found['steps'][-1]['archive_exists'] is True and found['steps'][-1]['member_in_archive'] is False


# ---- default model ------------------------------------------------------------------------------------------------------------
def test_the_default_policy_model_is_gpt_6_2_astra_and_the_old_one_can_still_be_named():
    launch = (HERE / 'launch_formal.py').read_text()
    assert "'deepseek-v4-pro'),default='gpt-6.2-astra'" in launch and "choices=('gpt-6-astra'," in launch


def test_fingerprint_generalizes_to_arbitrary_robot_profiles(tmp_path, monkeypatch):
    import formal_cli
    import robot_profile

    mesh = tmp_path / 'custom.stl'
    mesh.write_bytes(b'custom-stl')
    urdf = tmp_path / 'custom.urdf'
    urdf.write_text(f'<robot name="c"><link name="base"><collision><geometry><mesh filename="{mesh}"/></geometry></collision></link></robot>')
    desc = tmp_path / 'desc.json'
    desc.write_text('{}')

    monkeypatch.setattr(robot_profile, 'available', lambda: ['b601', 'arx_x5', 'custom_bot'])
    monkeypatch.setattr(robot_profile, 'load', lambda rid: {
        'id': rid,
        'ora_descriptor': str(desc),
        'public_design': {'kind': 'custom', 'urdf': str(urdf)},
    })
    fp = formal_cli.fingerprint('custom_bot')
    assert str(urdf) in fp and str(mesh.resolve()) in fp and str(desc) in fp
    assert 'working_tree_sha256' in fp and 'boundary_fingerprint_sha256' in fp
