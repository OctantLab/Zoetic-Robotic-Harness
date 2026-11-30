import gzip
import json
import math
import pytest

from egg_audit import EGGS, REST_STEPS, calibrated_threshold, contacts, contact_report, egg_stability, rows

L, R = "robot0/gripper_left", "robot0/gripper_right"
actors = {k:"/World/"+k for k in (*EGGS,L,R,"tray","basket","lid")}


def header(s, v, reversed=False):
    a,b = (L, EGGS[0]) if reversed else (EGGS[0], L)
    return {"kind":"contact","actor0":actors[a],"actor1":actors[b],"action_id":"segment-8",
            "contact_event_physics_step":s,"callback_delivery_physics_clock":202,
            "contacts":[{"impulse":v,"separation_m":-.004}]}


def test_join_no_callback_retiming(tmp_path, monkeypatch):
    monkeypatch.setattr("egg_pose_audit.visible_result", lambda *a: {"gap_mm":1.8})
    markers = [{"kind":"source_sample","physics_step":s,"previous_step":s-1,"available":True} for s in [7,8,9]]
    events,cov,_ = contacts([header(8,[.001,0,0]),header(8,[-.002,0,0],True),*markers],actors)
    poses = {s:{"step":s,"action_id":"open.1"} for s in (7,8,9)}
    findings = {}
    report = contact_report(tmp_path,poses,actors,events,cov,{L:.0025,R:.0025},True,findings)
    pair=next(r for r in report if r["egg"]=="target0" and r["finger"]==L)
    assert pair["first"]["source_step"] == 8
    assert pair["first"]["impulse_Ns"] == pytest.approx(.003)
    assert list(findings.values())[0]["distance_m"] == pytest.approx(.0018)
    assert all(r["verdict"]=="覆盖完整、未检测到传力" for r in report if r["egg"]=="target1")
    del cov[9]
    assert not any(r["verdict"]=="覆盖完整、未检测到传力" for r in contact_report(tmp_path,poses,actors,events,cov,{L:.01,R:.01},True,{}))
    _,_,callbacks=contacts([header(None,[.9,0,0])],actors,source=False)
    assert callbacks[0]["source_step"] is None and callbacks[0]["delivery_step"]==202
    assert calibrated_threshold(tmp_path,{})[0] is None


def test_placement_requires_carry_open_retreat_support_and_slot():
    poses,events,coverage={},{},{}
    egg = EGGS[0]
    for s in range(350):
        x=min(.0008*s, .032)
        z=.06
        widen=.004 if s>=45 else 0
        retreat=.025 if s>=55 else 0
        poses[s]={"positions":{egg:[x,0,z], L:[x,-.015-widen,z+retreat],R:[x,.015+widen,z+retreat]},
                  "basket_clearance_m":{egg:.01}, "seating":{egg:{"socket_id":0,"inside":s>=45}}}
        coverage[s]=True
        if s<45:
            for f in (L,R):events[s,egg,f]={"v":[.005,0,0]}
        else:
            events[s,egg,"tray"]={"v":[0,0,.001]}
    assert egg_stability(egg,poses,actors,events,coverage,{L:.00001,R:.00001})["stable"] is True
    assert egg_stability(EGGS[1],poses,actors,events,coverage,{L:.00001,R:.00001})["stable"] is None
    assert egg_stability(egg,poses,actors,events,coverage,None)["stable"] is None
    poses[349]["positions"][egg][0]+=.005
    assert egg_stability(egg,poses,actors,events,coverage,{L:.00001,R:.00001})["stable"] is False
    del coverage[330]
    assert egg_stability(egg,poses,actors,events,coverage,{L:.00001,R:.00001})["stable"] is None


def test_snapshot_reads_only_committed_bytes(tmp_path):
    path=tmp_path/"s.gz"
    blob=gzip.compress((json.dumps({"step":2})+"\n").encode())
    path.write_bytes(blob+gzip.compress(b'{"step":3}\n')[:9])
    assert list(rows(path,len(blob)))==[{"step":2}]
    with pytest.raises(EOFError):
        list(rows(path))


def test_calibration_checks_load_noise_scope_and_both_evidence_hashes(tmp_path, monkeypatch):
    from pathlib import Path
    import hashlib
    import egg_audit
    monkeypatch.setattr(egg_audit, "require_data_path", Path)
    scope = {"robot":"b601", "physics_device":"cpu", "finger_profile_applied":True}
    receipt = {"scope":scope}
    for phase, samples in (("unloaded",[0., .0001]), ("loaded",[.03,.04])):
        data = {"run_id":phase+"-fixture", "phase":phase, "scope":scope, "finger":L, "net_impulse_Ns":samples, "fixture_verified":True}
        src = tmp_path / (phase+".json")
        src.write_text(json.dumps(data))
        receipt[phase] = {"path":str(src),"sha256":hashlib.sha256(src.read_bytes()).hexdigest()}
    (tmp_path/"noise-calibration.json").write_text(json.dumps(receipt))
    assert calibrated_threshold(tmp_path, {"calibration_scope":scope}) == ({L:.0001}, None)
    assert calibrated_threshold(tmp_path, {"calibration_scope":dict(scope, physics_device="cuda:0")})[0] is None
    (tmp_path/"loaded.json").write_text("{}")
    assert calibrated_threshold(tmp_path, {"calibration_scope":scope})[0] is None


def test_egg_to_egg_load_is_preserved_on_both_bodies():
    row = header(2,[0,0,.005])
    row["actor1"] = actors["target1"]
    events,_,_ = contacts([row],actors)
    assert events[2,"target0","target1"]["v"] == [0,0,.005]
    assert events[2,"target1","target0"]["v"] == [0,0,-.005]


def test_incremental_members_keep_absolute_line_numbers(tmp_path):
    source = tmp_path/"contacts.gz"
    fragments = [gzip.compress((json.dumps(header(i,[0,0,.007]))+"\n").encode()) for i in (8,9)]
    source.write_bytes(b"".join(fragments))
    state = {}
    contacts(rows(source,len(fragments[0])),actors,state=state)
    events,_,_ = contacts(rows(source,source.stat().st_size,len(fragments[0])),actors,state=state)
    reference,_,_ = contacts(rows(source),actors)
    assert events == reference and events[9,"target0",L]["lines"] == [2]


def test_final_egg_publication_restarts_exited_reviewer_and_drains(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import egg_audit
    import private_marker

    audit = object.__new__(egg_audit.LiveEggAudit)
    audit.root = tmp_path / 'private-egg-audit'
    audit.root.mkdir()
    audit.run = tmp_path
    audit.pose = SimpleNamespace(close=lambda: None)
    exits = []
    audit.worker = SimpleNamespace(poll=lambda: None, wait=lambda **kwargs: exits.append('detector') or 0)
    audit.reviewer = SimpleNamespace(poll=lambda: 2)
    audit.review = True
    audit.start_process = lambda *args: SimpleNamespace(wait=lambda **kwargs: exits.append('reviewer') or 0)
    monkeypatch.setattr(egg_audit, 'snapshot', lambda *args: {'final': True})
    monkeypatch.setattr(private_marker, 'STATE', dict(marker=None, tagged={}, boundary_checked=0, boundary_hits=[]))
    private_marker.enable(tmp_path)
    audit.publish(final=True)
    assert exits == ['detector', 'reviewer'] and audit.shutdown['reviewer_exit_code'] == 0
    checkpoint = json.loads((audit.root / 'checkpoint.json').read_text())
    private_marker.check_result('read', {'result': 'ok'})
    assert not private_marker.scan(tmp_path)['passed']
    egg_audit.dump(audit.root / 'audit.json', {'private_marker': checkpoint['private_marker']})
    assert private_marker.scan(tmp_path)['passed']


def test_inactive_host_detector_exits_with_record(tmp_path):
    import subprocess
    from egg_audit import drain_child
    with subprocess.Popen(["sleep", "60"]) as child:
        code, reason = drain_child(child, "detector", tmp_path / "status.json",
                                   idle_limit_s=.03, interval_s=.02)
    assert code < 0 and "host_process_failed" in (tmp_path / "status.json").read_text()
    assert "CPU progress" in reason


def test_live_native_model_wait_can_exceed_host_idle_limit(tmp_path):
    import subprocess
    import sys
    import time
    from egg_audit import drain_child
    child_script = "import ctypes,time; ctypes.CDLL(None).prctl(15,b'codex',0,0,0); time.sleep(.4)"
    wrapper = "import subprocess,sys; subprocess.run([sys.executable,'-c',sys.argv[1]],check=True)"
    with subprocess.Popen([sys.executable, "-c", wrapper, child_script]) as child:
        time.sleep(.1)
        code, reason = drain_child(child, "reviewer", tmp_path / "status.json",
                                   idle_limit_s=.05, interval_s=.02)
    assert (code, reason) == (0, None)
