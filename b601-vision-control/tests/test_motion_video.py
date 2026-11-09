import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from PIL import Image
from finalize_motion_videos import motion_rows,finalize
from media import find_ffmpeg


class MotionVideoTests(unittest.TestCase):
    def records(self,folder):
        result=[]
        for i,(seconds,sid) in enumerate([(1,None),(10,1),(11,1),(200,None),(210,2),(212,2),(300,None)]):
            p=folder/f'{i}.jpg';Image.new('RGB',(1280,960),(i*30,20,30)).save(p)
            result.append(dict(timestamp_ns=seconds*10**9,simulation_seconds=i*.1,
                motion_segment_id=sid,motion_segment_terminal=i in (2,5),
                cameras={'fixed':str(p),'wrist':str(p)}))
        return result

    def test_waits_removed_and_source_time_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            records=self.records(Path(tmp));rows,end,segments=motion_rows(records,'fixed')
            self.assertEqual(len(rows),4);self.assertEqual(end,200_000_000)
            self.assertEqual(segments[1]['source_start_ns'],210*10**9)
            self.assertEqual(rows[2]['timestamp_ns'],100_000_000)
            self.assertEqual(rows[1]['timestamp_ns'],99_000_000)

    def test_duplicate_simulation_time_coalesced_and_backwards_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            records=self.records(Path(tmp))[1:3]
            records.insert(1,dict(records[0],timestamp_ns=10_500_000_000))
            self.assertEqual(len(motion_rows(records,'fixed')[0]),2)
            records[-1]['simulation_seconds']=0
            with self.assertRaisesRegex(ValueError,'simulation clock'):motion_rows(records,'fixed')

    def test_no_motion_does_not_fabricate_video(self):
        self.assertEqual(motion_rows([{'motion_segment_id':None}],'fixed'),([],0,[]))
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);v=d/'simulator/videos';v.mkdir(parents=True)
            (d/'project_timeline.json').write_text(json.dumps({'start_ns':0,'end_ns':310*10**9}))
            record=self.records(v)[0]
            (v/'sparse-captures.jsonl').write_text(json.dumps(record)+'\n')
            out=d/'separate-output'
            reports=finalize(d,out)
            self.assertTrue(all(r['status']=='no_motion' for r in reports))
            self.assertTrue((out/'motion-video-report.json').exists())
            self.assertEqual(list(out.rglob('*.mp4')),[])

    def test_real_hevc_decode_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);v=d/'simulator/videos';v.mkdir(parents=True)
            (d/'project_timeline.json').write_text(json.dumps({'start_ns':0,'end_ns':310*10**9}))
            records=self.records(v)
            (v/'sparse-captures.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
            reports=finalize(d)
            self.assertEqual(finalize(d),reports)
            for r in reports:
                self.assertAlmostEqual(r['duration_seconds'],.2)
                self.assertEqual(r['time_basis'],'simulation_seconds')
                self.assertIsNone(r['project_start_ns'])
                proc=subprocess.run([find_ffmpeg(),'-v','info','-xerror','-i',r['path'],'-f','null','-'],capture_output=True,text=True)
                self.assertEqual(proc.returncode,0,proc.stderr)
                self.assertIn('Video: hevc',proc.stderr);self.assertIn('1280x960',proc.stderr)
                self.assertIn('Duration: 00:00:00.20',proc.stderr)
