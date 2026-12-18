"""Fail-closed storage checks; no simulator or model calls."""
import unittest
import subprocess
import tempfile
from unittest.mock import patch
from pathlib import Path
import isaac_storage as s

class StorageTests(unittest.TestCase):
    def test_detached_service_and_underlying_permissions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entry = root/'data'
            entry.mkdir()
            def launch(cmd, **kwargs):
                self.assertEqual(cmd[:2], ['systemd-run', '--user'])
                self.assertIn('--unit=' + s.MOUNT_UNIT, cmd)
                self.assertIn('-f', cmd)
                self.assertNotIn('--scope', cmd)
                self.assertTrue(kwargs['check'])
                self.assertEqual(entry.stat().st_mode & 0o777, 0o700)
                # Simulate the mount covering the original inode.
                entry.rename(root/'under')
                entry.mkdir(mode=0o700)
            with patch.object(s,'ROOT',root), patch.object(s,'MOUNT',entry), \
                    patch.object(Path,'is_mount',side_effect=[False, False, True]), \
                    patch.object(s.subprocess,'run') as run:
                run.side_effect = lambda cmd, **kwargs: (launch(cmd, **kwargs) if cmd[0]=='systemd-run'
                                                        else subprocess.CompletedProcess(cmd,0))
                s._start_mount()
            self.assertEqual((root/'under').stat().st_mode & 0o777, 0o500)
            self.assertEqual(entry.stat().st_mode & 0o777, 0o700)

    def test_failed_service_cannot_fall_back_or_hide_existing_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            entry = Path(tmp)/'data'
            entry.mkdir()
            with patch.object(s,'ROOT',Path(tmp)), patch.object(s,'MOUNT',entry), \
                    patch.object(s.subprocess,'run',side_effect=FileNotFoundError) as launch:
                (entry/'receipt').touch()
                with self.assertRaisesRegex(RuntimeError,'not empty'):
                    s._start_mount()
                launch.assert_not_called()
                (entry/'receipt').unlink()
                with self.assertRaises(FileNotFoundError):
                    s._start_mount()
                self.assertEqual(entry.stat().st_mode & 0o777, 0o500)
                launch.assert_called_once()

    def test_wrong_or_readonly_disk_never_falls_back(self):
        for mount in [{'uuid':'OTHER','options':'rw'}, {'uuid':'TEST-DISK','options':'ro'}]:
            with patch.object(s,'STORAGE_UUID','TEST-DISK'), patch.object(s,'mount_info',return_value=mount), self.assertRaises(RuntimeError):
                s.ensure_storage()

    def test_persistent_path_outside_data_mount_rejected(self):
        with patch.object(s,'ensure_storage',return_value=s.MOUNT):
            with self.assertRaises(RuntimeError):s.require_data_path(s.ROOT/'work/future-run')
            self.assertEqual(s.require_data_path(s.MOUNT/'work/new-run'),s.MOUNT/'work/new-run')

    def test_new_entrypoint_checks_storage_before_mkdir(self):
        with patch.object(s,'ensure_storage',side_effect=RuntimeError('unmounted')):
            with self.assertRaisesRegex(RuntimeError,'unmounted'):s.new_run('example','test')

if __name__=='__main__':unittest.main()
