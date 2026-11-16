"""v0.4.34: the CLI's file-size limit follows single-run memory (a kept conversation file outgrew 16 MiB at round 37)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'ora-codex-cli'/'runtime'))
import native_codex as nc


def test_file_size_limit_follows_memory():
    assert nc.file_size_limit({}) == nc.MAX_OUTPUT == 16*1024*1024
    assert nc.file_size_limit({'conversation': None}) == nc.MAX_OUTPUT
    assert nc.file_size_limit({'conversation': {'thread_id': None}}) == nc.MAX_CONVERSATION_FILE == 512*1024*1024


def test_inner_run_uses_it_and_names_a_signal():
    source = Path(nc.__file__).read_text()
    assert 'limit = file_size_limit(job); resource.setrlimit(resource.RLIMIT_FSIZE, (limit, limit))' in source
    assert "native_cli_killed_by_signal" in source and '(MAX_OUTPUT, MAX_OUTPUT)' not in source
