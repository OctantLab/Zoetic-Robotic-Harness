"""Independent review counterexamples for the release acceptance gates."""
import io
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from zoetic.__main__ import main
from zoetic.protocol import PairwiseLockViolation, RunConfig, verify_pairwise_suite
from zoetic.sim_robodojo import VideoPipeManager
from zoetic.benchmark import verify_recorded_suite, layout_digest


def test_comparison_rejects_singletons_duplicates_and_guidance_confound(tmp_path):
    c = RunConfig("deposit_coin", layout_id=33, info_mode="spatial_open")
    for rows in ([c], [c,c], [c,replace(c,layout_id=34)], [c,replace(c,clean_mode=False,spatial_guidance="pointer")]):
        with pytest.raises(PairwiseLockViolation):
            verify_pairwise_suite(rows, vary_axis="clean_mode")
    other = replace(c, clean_mode=False)
    with pytest.raises(PairwiseLockViolation):
        verify_pairwise_suite([c,other], vary_axis="clean_mode", layout_hashes={("deposit_coin",0,33):"bad"})
    assert verify_pairwise_suite([c,other], vary_axis="clean_mode")["verified"]
    config = tmp_path / "config.json"
    config.write_text(json.dumps(c.as_dict()))
    assert main(["run", "--config-json", str(config), "--no-depth", "--dry-run"]) == 2


@pytest.mark.parametrize("deltas, expected", [([0.,0.,0.],0), ([0.,.4],10), ([0.,.04]*10,10)])
def test_video_time_ignores_command_boundaries(deltas, expected):
    video = object.__new__(VideoPipeManager)
    video._motion_sim_s = 0.
    video._frame_counts = {"head": 0}
    video._last_rgb = {}
    video.fps = 25
    video._closed = False
    video._procs = {"head": SimpleNamespace(stdin=io.BytesIO())}
    for dt in deltas:
        video.push_frames({"head":np.zeros((2,2,3),dtype=np.uint8)},dt_motion_s=dt)
    assert video._frame_counts["head"] == expected


def test_recorded_three_way_suite_reads_actual_settings(tmp_path):
    import sqlite3
    cell = {"task":"deposit_coin", "eval_seed":0, "layout_id":33, "replicate":1}
    digest = layout_digest("deposit_coin",0,33)
    runs = []
    for group in ("a_atomic","a_legacy_composite","b_atomic"):
        path = tmp_path / f"formal-{group}"
        path.mkdir()
        runs.append({"arm":group, "replicate":1, "run_dir":str(path)})
        if group == "b_atomic":
            db = sqlite3.connect(path/"run.db")
            db.execute("create table metadata(key text, value_json text)")
            values = dict(config=RunConfig("deposit_coin",layout_id=33).as_dict(),git_commit="b"*40,
                          layout_sha256=digest,run_id=path.name,source_clean=True)
            db.executemany("insert into metadata values(?,?)",[(k,json.dumps(v)) for k,v in values.items()])
            db.commit()
            db.close()
        else:
            cfg = dict(task="deposit_coin",eval_seed=0,layout_id=33,skill_mode=group[2:],
                       harness_commit={"dirty":False,"commit":"a"*40}, model_backends="disabled",
                       todos_run_memory_hindsight=False, privileged_scene_info=False, scene_truth_todos=False,
                       policy_model="gpt-6.2-astra",robot="b601",physics_device="cpu",clean_prompts=True,
                       depth_camera=True, single_run_memory_hindsight=True, table_plane_source="declared",
                       policy_time_limit_s=3600,layout_sha256=digest)
            request = dict(mode="formal",effort="high",speed="standard",max_model_calls=40,task_time_limit={"rule":"none"})
            (path/"config.json").write_text(json.dumps(cfg))
            (path/"request.json").write_text(json.dumps(request))
    suite = {"cells":[cell],"runs":runs}
    assert verify_recorded_suite(suite)["verified"]
    for broken in (runs[:2],runs+[runs[1]]):
        with pytest.raises(PairwiseLockViolation):
            verify_recorded_suite({"cells":[cell],"runs":broken})
    p = Path(runs[0]["run_dir"])/"config.json"
    cfg = json.loads(p.read_text())
    p.write_text(json.dumps({**cfg,"depth_camera":False}))
    with pytest.raises(PairwiseLockViolation, match="depth"):
        verify_recorded_suite(suite)
