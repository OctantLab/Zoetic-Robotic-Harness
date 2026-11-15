"""v0.4.26: with the depth option off, the host-side sensor read does not inspect or store depth."""
import sys, types, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'ora-b601-pickup'))
import numpy as np


class _Env:
    def __init__(self): self.calls = 0
    def get_obs(self):
        self.calls += 1
        # all-zero depth would fail the normal validation three times and raise
        return {'vision': {n: {'color': np.zeros((2, 2, 3), np.uint8), 'depth': np.zeros((2, 2), np.float32)} for n in ('a', 'b', 'c')}}
    def render(self): pass


class DepthOff(unittest.TestCase):
    def _session(self, root, depth_camera):
        s = types.SimpleNamespace(config={'depth_camera': depth_camera}, environment=_Env(), output_root=root, observation_sequence=0)
        s._clock = lambda: 0
        s._proprioception = lambda: {}
        return s

    def test_off_reads_once_and_writes_nothing(self):
        import sensor_diagnostics as D
        with tempfile.TemporaryDirectory() as t:
            s = self._session(t, False)
            raw = D.validate_depth_streams(s)
            self.assertEqual(s.environment.calls, 1)
            self.assertIn('vision', raw)
            self.assertEqual(list(Path(t).iterdir()), [])


if __name__ == '__main__': unittest.main()
