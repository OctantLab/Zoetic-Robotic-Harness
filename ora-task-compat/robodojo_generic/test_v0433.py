"""v0.4.33 offline test: review videos are H.264 by default; REVIEW_VIDEO_CODEC=hevc restores the earlier encoder."""
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1]/'tools'
sys.path.insert(0, str(TOOLS))


def test_codec_switch(monkeypatch):
    import render_review_video as V
    monkeypatch.delenv('REVIEW_VIDEO_CODEC', raising=False); assert V.codec() == 'h264'
    assert V.CODECS['h264'][0][:2] == ['-c:v', 'libx264'] and 'hvc1' not in V.CODECS['h264'][0]
    monkeypatch.setenv('REVIEW_VIDEO_CODEC', 'hevc'); assert V.codec() == 'hevc'
    assert V.CODECS['hevc'][0] == ['-c:v', 'libx265', '-preset', 'fast', '-tag:v', 'hvc1'] and V.CODECS['hevc'][1] == ['-x265-params', 'log-level=error']
    monkeypatch.setenv('REVIEW_VIDEO_CODEC', 'vp9')
    with pytest.raises(ValueError): V.codec()
    source = (TOOLS/'render_review_video.py').read_text()
    assert "'-crf','18',*extra" in source and "'-vf','fps=25','-fps_mode','cfr',*encoder" in source
    assert "vids[0].get('codec')" in (TOOLS/'delete_motion_frames.py').read_text()
