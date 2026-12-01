import unittest

if __package__:
    from .egg_events_only import add_pair, evaluate
else:
    from egg_events_only import add_pair, evaluate


class EggEvents(unittest.TestCase):
    def fixture(self):
        frames = []
        native = {}
        for s, (height, tcp, opening) in enumerate(((.1,.1,.3),(.1,.1,.3),(.14,.14,.3),(.14,.17,.9),
                                                   (.14,.14,.3),(.16,.16,.3),(.16,.2,.9))):
            frames.append((s, {"target0": [0,0,height]}, {"left": [0,0,tcp,opening]}))
            native[s] = {("target0","basket"): .2} if s == 0 else {}
            if s in (1,2,4,5):
                for side in ("left","right"):
                    native[s]["target0","left/gripper_"+side] = .01
        return frames, native, {"rim_m": .11, "radius_m": {"target0": .02}}

    def test_repeated(self):
        events = evaluate(*self.fixture())
        self.assertEqual(events["target0"]["grasp"]["source_steps"], [2,5])
        self.assertEqual(events["target0"]["release"]["source_steps"], [3,6])
        self.assertIsNone(events["target2"]["grasp"]["verified"])

    def test_missing_and_one_sided(self):
        frames, native, meta = self.fixture()
        del native[2]
        self.assertIsNone(evaluate(frames, native, meta)["target0"]["release"]["verified"])
        for row in native.values():
            row.pop(("target0","left/gripper_left"), None)
        self.assertIsNone(evaluate(frames, native, meta)["target0"]["grasp"]["verified"])

    def test_zero_load_touch_is_not_separation(self):
        frames, native, meta = self.fixture()
        add_pair(native[3], {"target0":"/egg"}, "/egg", "/env/robot0/Geometry/gripper_left",
                 [{"impulse":[0,0,0],"separation":-.0001}])
        self.assertIsNone(evaluate(frames[:4], native, meta)["target0"]["release"]["verified"])

    def test_missing_rim_or_no_follow(self):
        frames, native, meta = self.fixture()
        self.assertIsNone(evaluate(frames, native, {})["target0"]["grasp"]["verified"])
        for _, _, hand in frames:
            hand["left"][2] = .1
        self.assertIsNone(evaluate(frames, native, meta)["target0"]["grasp"]["verified"])

if __name__ == "__main__":
    unittest.main()
