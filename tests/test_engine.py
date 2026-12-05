"""Tests for the zonos3_batch wrapper against a stand-in for the binary (no GPU needed)."""
import json
import signal
import sys
import textwrap
import time
from pathlib import Path

import pytest

from zonos3_batch import Engine

FAKE = textwrap.dedent('''
    import json, os, signal, sys, time
    args = sys.argv[1:]
    out_dir = args[args.index('--out-dir') + 1]
    requests = [json.loads(l) for l in open(args[-1], encoding='utf-8') if l.strip()]
    json.dump(args, open(os.environ['FAKE_ARGS'], 'w'))
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    n = 0
    for req in requests:
        if stop:
            break
        path = os.path.join(out_dir, req['id'] + '.wav')
        open(path, 'wb').write(b'RIFF')
        print(json.dumps({'id': req['id'], 'path': path, 'audio_s': 1.0, 'samples': 44100, 'sha256': 'x'}), flush=True)
        n += 1
        time.sleep(float(os.environ.get('FAKE_DELAY', '0')))
    if os.environ.get('FAKE_FAIL'):
        sys.exit(1)
    print(json.dumps({'done': True, 'stopped': bool(stop), 'passages': n}), flush=True)
''')


@pytest.fixture
def fake_bin(tmp_path, monkeypatch):
    script = tmp_path / 'fake_zonos3_batch.py'
    script.write_text(FAKE)
    launcher = tmp_path / 'zonos3-batch'
    launcher.write_text(f'#!/bin/sh\nexec {sys.executable} {script} "$@"\n')
    launcher.chmod(0o755)
    monkeypatch.setenv('FAKE_ARGS', str(tmp_path / 'args.json'))
    return launcher


def test_run_passes_flags_streams_results_and_returns_stats(tmp_path, fake_bin):
    engine = Engine('rupert', binary=str(fake_bin), temperature=0.7, batch=64, gain_db=8.0)
    results = []
    stats = engine.run(
        [{'id': 'a', 'input': 'One.'}, {'id': 'b', 'input': 'Two.', 'seed': 7}],
        tmp_path / 'out',
        on_result=results.append,
    )
    assert [r['id'] for r in results] == ['a', 'b']
    assert (tmp_path / 'out' / 'b.wav').exists()
    assert stats == {'done': True, 'stopped': False, 'passages': 2}
    args = json.loads((tmp_path / 'args.json').read_text())
    assert args[:8] == ['--voice', 'rupert', '--temperature', '0.7', '--gain-db', '8.0', '--batch', '64']
    assert args[8:10] == ['--out-dir', str(tmp_path / 'out')]


def test_should_stop_sends_sigterm_and_reports_stopped(tmp_path, fake_bin, monkeypatch):
    monkeypatch.setenv('FAKE_DELAY', '0.2')
    t0 = time.monotonic()
    stats = Engine('rupert', binary=str(fake_bin)).run(
        [{'id': f'{i:04d}', 'input': 'x'} for i in range(100)],
        tmp_path / 'out',
        should_stop=lambda: time.monotonic() - t0 > 0.3,
        poll_s=0.1,
    )
    assert stats['stopped'] is True
    assert stats['passages'] < 100


def test_failure_raises(tmp_path, fake_bin, monkeypatch):
    monkeypatch.setenv('FAKE_FAIL', '1')
    with pytest.raises(RuntimeError, match='exited with code 1'):
        Engine('rupert', binary=str(fake_bin)).run([{'id': 'a', 'input': 'x'}], tmp_path / 'out')
