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
    if 'FAKE_REQS' in os.environ:
        json.dump(requests, open(os.environ['FAKE_REQS'], 'w'))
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
    monkeypatch.setenv('FAKE_REQS', str(tmp_path / 'reqs.json'))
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


def test_steering_and_condition_flags_and_per_passage_controls(tmp_path, fake_bin):
    engine = Engine(
        'cillian',
        binary=str(fake_bin),
        steer='/models/gguf/steer.gguf',
        controls={'expressive.expressive': 3.0, 'delivery.conversational': 2.0},
        steer_hold=0.35,
        steer_onset_seconds=4.0,
        steer_ramp_seconds=1.0,
        speaking_rate=16.5,
        condition_buckets={'loudness': 6},
    )
    reqs = [
        {'id': 'neutral', 'input': 'Plain line.', 'controls': {'expressive.expressive': 0.0}},
        {
            'id': 'steered',
            'input': 'Expressive line!',
            'controls': {'delivery.whisper': 1.5},
            'steer_hold': 0.5,
            'steer_onset_seconds': 3.0,
            'steer_ramp_seconds': 1.5,
        },
    ]
    stats = engine.run(reqs, tmp_path / 'out')
    assert stats['passages'] == 2
    args = json.loads((tmp_path / 'args.json').read_text())
    assert '--steer' in args and args[args.index('--steer') + 1] == '/models/gguf/steer.gguf'
    assert json.loads(args[args.index('--controls') + 1]) == {
        'expressive.expressive': 3.0,
        'delivery.conversational': 2.0,
    }
    assert args[args.index('--steer-hold') + 1] == '0.35'
    assert args[args.index('--steer-onset-seconds') + 1] == '4.0'
    assert args[args.index('--steer-ramp-seconds') + 1] == '1.0'
    assert args[args.index('--speaking-rate') + 1] == '16.5'
    assert json.loads(args[args.index('--condition-buckets') + 1]) == {'loudness': 6}
    assert json.loads((tmp_path / 'reqs.json').read_text()) == reqs


def test_condition_buckets_sequence_formats_csv(tmp_path, fake_bin):
    engine = Engine('rupert', binary=str(fake_bin), condition_buckets=[10, 10, 18])
    cmd = engine.command('requests.jsonl', tmp_path / 'out')
    assert cmd[cmd.index('--condition-buckets') + 1] == '10,10,18'


def test_voices_registry_contains_all_27_official_voices():
    voices_path = Path(__file__).resolve().parents[1] / 'voices.json'
    voices = json.loads(voices_path.read_text(encoding='utf-8'))
    assert len(voices) == 27
    assert voices['rupert']['gain_db'] == {'zac-keep2': 8.0, 'zac-full': 8.6}
    assert voices['savannah']['gain_db'] == 12.8
    for name, entry in voices.items():
        assert entry['codes'].endswith('.codes.npy'), name
        assert entry['language'], name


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
