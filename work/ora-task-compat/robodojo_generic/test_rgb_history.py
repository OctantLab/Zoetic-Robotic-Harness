from types import SimpleNamespace
import json
import pytest
from rgb_history import capture, RESET


class Settings:
    def __init__(self):
        self.flag = False
        self.writes = []
    def get(self, key):
        assert key == RESET
        return self.flag
    def set_bool(self, key, flag):
        assert key == RESET
        self.writes.append(flag)
        self.flag = flag


def test_pulse_covers_three_products_without_advancing_clock(tmp_path):
    settings = Settings()
    clock = SimpleNamespace(get_data=lambda: dict(referenceTimeNumerator=2, referenceTimeDenominator=3))
    views = [SimpleNamespace(_harness_reference_time=clock, _render_product_path=str(i)) for i in range(3)]
    session = SimpleNamespace(_clock=lambda: 40, environment=SimpleNamespace(
        capture_manager=SimpleNamespace(tiled_cameras=views)), output_root=tmp_path)
    with capture(session, 'motion_rgb', session._clock, settings):
        assert settings.flag
    row = json.loads((tmp_path/'rgb-history-refresh.jsonl').read_text())
    assert settings.writes == [True, False] and row['passed'] and len(row['render_products']) == 3
    with pytest.raises(ValueError):
        with capture(session, 'policy_observation', session._clock, settings):
            raise ValueError('injected camera failure')
    assert settings.flag is False
    assert not json.loads((tmp_path/'rgb-history-refresh.jsonl').read_text().splitlines()[-1])['passed']


def test_motion_triplet_uses_native_frame_synchronization(monkeypatch):
    import numpy as np
    from backend_isaac import IsaacHostPrivate
    from contextlib import contextmanager

    calls = []
    evidence = {}
    frames = []
    names = ('cam_head', 'cam_left_wrist', 'cam_right_wrist')
    def render():
        frames.append(len(frames)+1)
    class View:
        def get_data(self, name, out=None):
            assert name == 'rgb'
            return np.full((1, 2, 3, 4), frames[-1], dtype=np.uint8), {}
    @contextmanager
    def pulse(channel):
        calls.append(channel)
        yield evidence
    env = SimpleNamespace(render=render, capture_manager=SimpleNamespace(tiled_cameras=[View() for _ in names]),
                          camera_manager=SimpleNamespace(camera_names=[names]))
    session = SimpleNamespace(environment=env,_clock=lambda: 90,rgb_capture=pulse)
    def synchronize(session):
        for _ in range(3):
            session.environment.render()
        return {'render_calls': 3, 'matched': True}
    monkeypatch.setattr('backend_isaac.synchronize_motion', synchronize)
    vision = IsaacHostPrivate(session).camera_frames()['vision']
    assert calls == ['motion_rgb'] and evidence['render_calls'] == 3 and evidence['matched']
    assert all(np.all(vision[cam]['color'] == 3) for cam in names)
