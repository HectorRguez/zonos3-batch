"""Python wrapper for the `zonos3-batch` binary: offline ZONOS3-Mini text-to-speech with one narrator voice.

    from zonos3_batch import Engine

    engine = Engine(voice='rupert')
    stats = engine.run(
        [{'id': '0001', 'input': 'It was a dark and stormy night.'}],
        'out/',
        on_result=print,  # {'id', 'path', 'audio_s', 'samples', 'sha256'} as each passage is written
    )

Requests are admitted in the order given. `stats` is the binary's final {"done": true, ...} line;
`stats['stopped']` is true when `should_stop` ended the run early.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path

__all__ = ['Engine']


class Engine:
    """One narrator voice and its settings; each `run` starts the binary on a list of requests.

    `voice` is a name from `<voices_dir>/voices.json` or a `.codes.npy` file (then `language` is required).
    `model`, `zac`, `steer` and `voices_dir` default to the binary's $ZONOS3_MODEL, $ZONOS3_ZAC,
    $ZONOS3_STEER and $ZONOS3_VOICES. `controls` sets default hidden-space steering directions for every
    passage (e.g. `{'expressive.expressive': 3.0, 'delivery.conversational': 2.0}`); individual requests
    in `run(...)` may also pass `'controls'`, `'control_spans'`, `'steer_hold'`, `'steer_onset_seconds'`
    and `'steer_ramp_seconds'`. `gain_db` masters every passage (default: the voice's calibrated gain, if
    it has one); the sampling settings default to the model's.
    """

    def __init__(
        self,
        voice: str,
        *,
        language: str | None = None,
        binary: str | None = None,
        model: str | None = None,
        zac: str | None = None,
        steer: str | None = None,
        voices_dir: str | None = None,
        controls: Mapping[str, float] | str | None = None,
        steer_hold: float | None = None,
        steer_onset_seconds: float | None = None,
        steer_ramp_seconds: float | None = None,
        speaking_rate: float | None = None,
        condition_buckets: Mapping[str, int] | Sequence[int] | str | None = None,
        temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        repetition_penalty: float | None = None,
        max_new_tokens: int | None = None,
        gain_db: float | None = None,
        ceiling_dbtp: float | None = None,
        batch: int | None = None,
        vocoder_streams: int | None = None,
    ):
        self.binary = binary or os.environ.get('ZONOS3_BATCH_BIN') or 'zonos3-batch'
        controls_arg: str | None
        if controls is None or isinstance(controls, str):
            controls_arg = controls
        else:
            controls_arg = json.dumps(dict(controls), separators=(',', ':'))

        buckets_arg: str | None
        if condition_buckets is None or isinstance(condition_buckets, str):
            buckets_arg = condition_buckets
        elif isinstance(condition_buckets, Mapping):
            buckets_arg = json.dumps(dict(condition_buckets), separators=(',', ':'))
        else:
            buckets_arg = ','.join(str(b) for b in condition_buckets)

        options = {
            '--voice': voice,
            '--language': language,
            '--model': model,
            '--zac': zac,
            '--steer': steer,
            '--voices-dir': voices_dir,
            '--controls': controls_arg,
            '--steer-hold': steer_hold,
            '--steer-onset-seconds': steer_onset_seconds,
            '--steer-ramp-seconds': steer_ramp_seconds,
            '--speaking-rate': speaking_rate,
            '--condition-buckets': buckets_arg,
            '--temperature': temperature,
            '--top-k': top_k,
            '--top-p': top_p,
            '--repetition-penalty': repetition_penalty,
            '--max-new-tokens': max_new_tokens,
            '--gain-db': gain_db,
            '--ceiling-dbtp': ceiling_dbtp,
            '--batch': batch,
            '--vocoder-streams': vocoder_streams,
        }
        self.args = [str(part) for flag, value in options.items() if value is not None for part in (flag, value)]

    def command(self, requests_path: str | Path, out_dir: str | Path) -> list[str]:
        return [self.binary, *self.args, '--out-dir', str(out_dir), str(requests_path)]

    def run(
        self,
        requests: Iterable[dict],
        out_dir: str | Path,
        *,
        on_result: Callable[[dict], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
        poll_s: float = 3.0,
    ) -> dict:
        """Synthesize `requests` ({'id', 'input', 'seed'?, 'controls'?, 'steer_hold'?, ...} dicts) into `<out_dir>/<id>.wav`.

        `on_result` gets each result line as its WAV is written. `should_stop` is polled every `poll_s`;
        once it returns true the binary finishes the passages in flight and the run returns with
        `stats['stopped']` set. Raises RuntimeError if the binary fails.
        """
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='zonos3-batch-') as tmp:
            requests_path = Path(tmp) / 'requests.jsonl'
            with requests_path.open('w', encoding='utf-8') as f:
                for req in requests:
                    f.write(json.dumps(req, ensure_ascii=False) + '\n')
            proc = subprocess.Popen(
                self.command(requests_path, out_dir),
                stdout=subprocess.PIPE, stderr=sys.stderr, text=True, encoding='utf-8', bufsize=1,
            )
            finished = threading.Event()
            watcher = None
            if should_stop is not None:
                def _watch():
                    while not finished.wait(poll_s):
                        try:
                            if should_stop():
                                proc.send_signal(signal.SIGTERM)
                                return
                        except Exception as exc:  # a failing check must not kill the run
                            print(f'zonos3_batch: should_stop failed: {exc!r}', file=sys.stderr, flush=True)
                watcher = threading.Thread(target=_watch, daemon=True)
                watcher.start()

            stats: dict = {}
            try:
                assert proc.stdout is not None
                for line in proc.stdout:
                    if not line.startswith('{'):
                        continue
                    msg = json.loads(line)
                    if msg.get('done'):
                        stats = msg
                    elif on_result is not None:
                        on_result(msg)
                rc = proc.wait()
            finally:
                finished.set()
                if watcher is not None:
                    watcher.join(timeout=1.0)
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
        if rc != 0 or not stats:
            raise RuntimeError(f'zonos3-batch exited with code {rc}.')
        return stats
