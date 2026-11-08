import json
from pathlib import Path
from unittest.mock import patch
import pytest
from upscaler.core.probe import probe_video
from upscaler.core.pipeline import VideoPipeline

@patch("upscaler.core.probe.subprocess.run")
def test_probe_video_reads_stream_metadata(mock_run,tmp_path):
    p=tmp_path/"sample.mp4"; p.touch()
    mock_run.return_value.returncode=0
    mock_run.return_value.stdout=json.dumps({"streams":[{"codec_type":"video","width":1280,"height":720,"avg_frame_rate":"30000/1001","duration":"4.0"},{"codec_type":"audio"}],"format":{"duration":"4"}})
    info=probe_video(p)
    assert (info.width,info.height)==(1280,720)
    assert info.fps==pytest.approx(29.97, abs=1e-3) and info.has_audio

@patch("upscaler.core.probe.subprocess.run")
def test_probe_video_survives_unknown_frame_rate(mock_run,tmp_path):
    p=tmp_path/"sample.mp4"; p.touch()
    mock_run.return_value.returncode=0
    mock_run.return_value.stdout=json.dumps({"streams":[{"codec_type":"video","width":1920,"height":1080,"avg_frame_rate":"0/0"}],"format":{}})
    info=probe_video(p)
    assert info.fps==0.0

def test_pipeline_rejects_unsupported_scale(tmp_path):
    class Backend: pass
    with pytest.raises(ValueError,match="Scale"):
        VideoPipeline(Backend()).process(tmp_path/"x.mp4",tmp_path/"out.mp4",3,lambda *_:None)
