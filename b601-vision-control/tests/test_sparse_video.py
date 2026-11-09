import unittest,tempfile,sys,subprocess,re,json
from pathlib import Path
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from sparse_video import schedule,encode
from media import find_ffmpeg

class SparseVideoTests(unittest.TestCase):
 def test_clock_and_tail(self):
  rows=[{'path':'a.jpg','timestamp_ns':2_000_000_000},{'path':'b.jpg','timestamp_ns':62_000_000_000}]
  points,end=schedule(rows,0,120_000_000_000)
  self.assertEqual(end,120000)
  self.assertEqual([p['pts_ms'] for p in points],[0,2000,62000,119999])
  self.assertIsNone(points[0]['path'])
 def test_reject_bad_clock(self):
  with self.assertRaises(ValueError):schedule([{'path':'a','timestamp_ns':5},{'path':'b','timestamp_ns':4}],0,10)
 def test_real_video_wait_and_duration(self):
  with tempfile.TemporaryDirectory() as temp:
   d=Path(temp);rows=[]
   for i,t in enumerate([1,2,62,63]):
    p=d/f'{i}.jpg';Image.new('RGB',(128,96),(i*60,20,30)).save(p,quality=75)
    rows.append({'path':str(p),'timestamp_ns':t*1_000_000_000})
   result=encode(rows,0,90_000_000_000,d/'test.mp4')
   self.assertEqual(result['sample_count'],4)
   self.assertEqual(len(list(d.glob('*.jpg'))),4)
   self.assertLess((d/'test.mp4').stat().st_size,100000)
   proc=subprocess.run([find_ffmpeg(),'-i',str(d/'test.mp4'),'-fps_mode','passthrough','-f','null','-'],capture_output=True,text=True)
   self.assertEqual(proc.returncode,0,proc.stderr)
   self.assertIn('Video: hevc',proc.stderr)
   self.assertIn('Duration: 00:01:30.00',proc.stderr)
   self.assertRegex(proc.stderr,r'frame=\s*6\b')

if __name__=='__main__':unittest.main()
