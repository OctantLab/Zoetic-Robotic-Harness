import os, json, subprocess, tempfile, unittest
from pathlib import Path
import numpy as np
from run_access import initialize, mount_args
from executor import SandboxExecutor
from native_codex import sandbox_command
ROOT=Path(__file__).resolve().parents[1]
class RunAccessTests(unittest.TestCase):
    def test_unique_clean_runs_and_robot_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            a=initialize(Path(tmp)/'a',ROOT/'task.json',ROOT/'robot.json')
            b=initialize(Path(tmp)/'b',ROOT/'task.json',ROOT/'robot.json')
            self.assertNotEqual(json.loads((a/'task/manifest.json').read_text())['run_id'],json.loads((b/'task/manifest.json').read_text())['run_id'])
            self.assertFalse(list((b/'memory').iterdir()))
            self.assertTrue((a/'robot/design/robot.urdf').is_file())
            self.assertFalse(list(a.rglob('*.usd*')))
            self.assertIn('--ro-bind',mount_args(a))
            (a/'memory').rmdir();(a/'memory').symlink_to(b/'memory')
            with self.assertRaises(ValueError):mount_args(a)
    @unittest.skipUnless(os.environ.get('B601_TEST_SANDBOX')=='1','host namespace test')
    def test_actual_executor_and_native_mounts(self):
        with tempfile.TemporaryDirectory() as tmp:
            roots=[initialize(Path(tmp)/x,ROOT/'task.json',ROOT/'robot.json') for x in ('a','b')]
            for root in roots:np.save(root/'observations/depth.npy',np.ones((960,1280),dtype=np.float32)*.42)
            code="""
from pathlib import Path
import socket,numpy as np
assert np.load('/observations/depth.npy').shape==(960,1280)
assert not Path('/home').exists()
assert not Path('/run/media').exists()
assert all(n=='lo' for _,n in socket.if_nameindex())
try: Path('/observations/forged.json').write_text('bad')
except OSError: pass
else: raise AssertionError('readonly evidence writable')
assert not Path('/memory/marker').exists()
Path('/memory/marker').write_text('own memory')
"""
            for root in roots:
                result=SandboxExecutor(run_root=root).run(code,lambda *a:{})
                self.assertTrue(result.ok,result)
                result=SandboxExecutor(run_root=root).run("assert open('/memory/marker').read()=='own memory'",lambda *a:{})
                self.assertTrue(result.ok,result)
            # Use exact native-CLI namespace builder, replacing only executable
            # for a no-credential, no-network preflight.
            workspace=Path(tmp)/'workspace';workspace.mkdir()
            gateway=Path(tmp)/'dummy';gateway.write_text('not a credential')
            command=sandbox_command(workspace,gateway,'dummy',binary=Path('/usr/bin/true'),run_root=roots[0])
            command=command[:command.index('--')+1]+['/opt/python/bin/python3.11','-c',"import numpy as np; from pathlib import Path; assert np.load('/observations/depth.npy')[0,0] > .4; assert Path('/memory/marker').read_text()=='own memory'; assert not Path('/home').exists(); print('native namespace passed')"]
            result=subprocess.run(command,capture_output=True,text=True,timeout=20)
            self.assertEqual(result.returncode,0,result.stderr)
if __name__=='__main__':unittest.main()
