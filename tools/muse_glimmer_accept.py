"""Host-side Muse Glimmer validation. Without --run this only checks the saved CPU fixtures."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess as sp
import sys
import tempfile
import time
import uuid

import numpy as np

ROOT = Path('/tmp/basalt-maca-muse')
BASE = ROOT / 'p22'
BUILD = 'basalt-maca-phase2:/workspace/basalt-muse/'
GPU = 'basalt_maca_gpu_49169'
MODEL = '/workspace/basalt/models/Muse-Glimmer-1.5-30B-INT4-Q4_K.basalt'
VOCAB = 202048
JADE = [38291, 2002, 25, 32552, 30]
BOUNDARY = (2047, 2048, 2049)


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def processes(text):
    require('End of Log' in text and 'Process Name' in text and
            re.search(r'Attached GPUs\s*:\s*16\b', text), 'invalid process listing')
    rows = {}
    parsed = False
    table = text.split('Process Name', 1)[1].split('End of Log', 1)[0]
    require('\n' in table, 'missing process table')
    for line in table.splitlines()[1:]:
        line = line.strip()
        if not line or re.fullmatch(r'\+-+\+', line):
            continue
        require(line.startswith('|') and line.endswith('|'), line)
        fields = line.strip('| ').split()
        if not fields or fields[0] in ('Process:', 'GPU', 'Usage(MiB)') or set(fields[0]) == {'='}:
            continue
        if fields == ['no', 'process', 'found']:
            continue
        require(len(fields) >= 4 and fields[0].isdigit() and fields[1].isdigit() and fields[-1].isdigit(), line)
        require(0 <= int(fields[0]) < 16, line)
        parsed = True
        if int(fields[0]) == 15:
            rows[int(fields[1])] = int(fields[-1])
    require(parsed or 'no process found' in text, 'empty process table')
    return rows


def guard(owner=None):
    listing = sp.check_output(['mx-smi', '--show-process'], timeout=4, text=True)
    rows = processes(listing)
    require(not set(rows).difference({owner}), f'GPU 15 occupied: {rows}')
    return rows.get(owner, 0)


# The child cannot exec the GPU program until the host has pinned its PID and rechecked the card.
GATE = '''import os,sys,select
print(os.getpid(),flush=True)
if not select.select([sys.stdin],[],[],20)[0] or sys.stdin.readline() != "go\\n": sys.exit(1)
os.execv(sys.argv[2],sys.argv[2:])'''


def launch(command, log):
    guard()
    tag = uuid.uuid4().hex
    args = ['docker', 'exec', '-i', '-e', 'CUDA_VISIBLE_DEVICES=15', '-e', 'HIP_VISIBLE_DEVICES=15',
            GPU, 'python3', '-c', GATE, tag, *command]
    with log.open('xb') as output:
        proc = sp.Popen(args, stdin=sp.PIPE, stdout=output, stderr=sp.STDOUT)
        handle = None
        peak = 0
        start = time.monotonic()
        try:
            while b'\n' not in log.read_bytes():
                require(proc.poll() is None and time.monotonic() - start < 15, f'gate failed: {log}')
                time.sleep(.05)
            child = int(log.read_text().splitlines()[0])
            expected = [s.encode() for s in args[args.index(GPU) + 1:]] + [b'']
            for path in Path('/proc').glob('[0-9]*/cmdline'):
                try:
                    if path.read_bytes().split(b'\0') != expected:
                        continue
                    pid = int(path.parent.name)
                    fd = os.pidfd_open(pid)
                    try:
                        status = (path.parent / 'status').read_text()
                        ns = next(line for line in status.splitlines() if line.startswith('NSpid:'))
                        require(int(ns.split()[-1]) == child and path.read_bytes().split(b'\0') == expected, 'PID changed')
                        handle = fd
                    finally:
                        if handle is None:
                            os.close(fd)
                    break
                except (FileNotFoundError, PermissionError, ProcessLookupError):
                    if handle is not None:
                        raise
            require(handle is not None, 'cannot establish process ownership')
            guard()
            proc.stdin.write(b'go\n')
            proc.stdin.close()
            while proc.poll() is None:
                peak = max(peak, guard(pid))
                require(time.monotonic() - start < 1200, 'timeout')
                time.sleep(.15)
            require(proc.returncode == 0 and peak, f'run failed or no GPU 15 sample: {log}')
            guard()
        finally:
            if handle is not None:
                try:
                    signal.pidfd_send_signal(handle, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                os.close(handle)
            if not proc.stdin.closed:
                proc.stdin.close()
            proc.wait(timeout=25)
    print(log.stem, 'peak MiB', peak, flush=True)
    return log.read_text()


def compare(name, ref, got):
    require(ref.shape == got.shape, f'{name} shape {ref.shape} != {got.shape}')
    for i in range(0, len(ref), 16):
        a, b = ref[i:i+16], got[i:i+16]
        require(np.isfinite(a).all() and np.isfinite(b).all(), f'{name}: nonfinite near row {i}')
        mismatch = a.view(np.uint32) != b.view(np.uint32)
        if mismatch.any():
            row, col = np.argwhere(mismatch)[0]
            raise RuntimeError(f'{name} first mismatch row={i+row} token={col} {a[row,col]} vs {b[row,col]}')
    print(name, len(ref), 'rows BITWISE_PASS', flush=True)


def suite(folder, prompts):
    remote = '/tmp/' + folder.name
    stage = folder / 'bin'
    stage.mkdir()
    sp.run(['docker', 'cp', BUILD + 'bin/basalt', stage / 'basalt'], check=True)
    sp.run(['docker', 'cp', BUILD + 'build/muse_glimmer_q4_parity', stage / 'basalt-q4'], check=True)
    (stage / 'basalt-ref').write_bytes((BASE / 'basalt').read_bytes())
    (stage / 'basalt-ref').chmod(0o755)
    for path in stage.iterdir():
        print(path.name, hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)
    sp.run(['docker', 'cp', stage, GPU + ':' + remote], check=True)

    def generate(label, ids, ref=False, serial=False, dump=True, limit=192):
        cmd = [remote + ('/basalt-ref' if ref else '/basalt'), '--model', MODEL, '--max-context', '4096',
               '--greedy', '--tokens', ','.join(map(str, ids)), '--max-new', str(limit), '--eos-ids', '200008,200001']
        binary = remote + '/' + label + '.bin'
        if dump:
            cmd += ['--diag-logits', binary]
        if serial:
            cmd += ['--diag-serial-prompt']
        text = launch(cmd, folder / (label + '.log'))
        tokens = list(map(int, re.findall(r'^T (\d+)$', text, re.M)))
        require(tokens and 'sampling greedy' in text, label)
        if not dump:
            n, ms = map(int, re.search(r'batched prefill (\d+) tokens in (\d+) ms', text).groups())
            elapsed = int(re.search(r'prompt \d+ ms, \d+ tokens in (\d+) ms', text)[1])
            rate = (len(tokens) - 1) * 1000 / elapsed
            print(label, f'prefill {n*1000/ms:.2f} tok/s ({ms/1000:.3f}s), decode {rate:.2f} tok/s', flush=True)
            if label == 'en-speed':
                print(f'decode vs 9.99: {rate/9.99:.3f}x')
            if label == 'long-speed':
                print(f'prefill vs 219s: {219000/ms:.3f}x, decode vs 8.29: {rate/8.29:.3f}x')
            return tokens, None
        local = folder / (label + '.bin')
        sp.run(['docker', 'cp', GPU + ':' + binary, local], check=True)
        rows = np.memmap(local, mode='r', dtype='<f4').reshape(-1, VOCAB)
        picks = list(map(int, re.findall(r'^R \d+ (\d+)$', text, re.M))) + tokens
        require(len(rows) == len(picks) == len(tokens) + (len(ids)-1 if serial else 0), label + ' rows')
        require(np.array_equal(rows.argmax(axis=1), picks), label + ' argmax')
        return tokens, rows

    try:
        micro = launch([remote + '/basalt-q4'], folder / 'q4.log')
        print(micro, flush=True)
        require('Q4_K BITWISE_PASS' in micro, 'microtest failed')
        for key in ('math', 'code', 'zh', 'en', 'long'):
            ids = prompts[key]
            ref, old = generate(key + '-ref', ids, ref=True, serial=True)
            single, new = generate(key + '-serial', ids, serial=True)
            compare(key + ' serial', old, new)
            if key == 'long':
                require(ref[:5] == JADE, 'P2.2 failed JADE-4172 recall')
                for pos in BOUNDARY:
                    _, got = generate(f'prefix-{pos}', ids[:pos+1], limit=1)
                    compare(f'position {pos}', old[pos:pos+1], got)
            batch, got = generate(key + '-batch', ids)
            compare(key + ' batch', old[len(ids)-1:], got)
            require(ref == single == batch, key + ' greedy mismatch')
            if key in ('en', 'long'):
                speed, _ = generate(key + '-speed', ids, dump=False)
                require(speed == ref, key + ' benchmark output mismatch')
            if key == 'long':
                # The CLI reserves the last token for decode. Fill 34 complete prefill batches,
                # including a full batch beyond the first physical wrap at position 2111.
                extended = ids + ids[-75:]
                _, oracle = generate('wrap-ref', extended, ref=True, serial=True, limit=1)
                for pos in (2111, 2112, 2176):
                    _, got = generate(f'wrap-{pos}', extended[:pos+1], limit=1)
                    compare(f'wrap position {pos}', oracle[pos:pos+1], got)
    finally:
        sp.run(['docker', 'exec', GPU, 'rm', '-rf', '--', remote], check=True)
    guard()
    print('ALL PASS; GPU 15 idle')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true', help='run on GPU 15 after checking ownership')
    args = parser.parse_args()
    for name, sha in [('basalt', 'e7a3fb9d4664277da31c46ed8df30f2ab73ac5cfb44c22b1da5067ede674aaad'),
                      ('ids.json', 'c1355794fa72674c18f6d1155825c1f3b44b517264e998a243bcb5d7d7ebedd6')]:
        require(hashlib.sha256((BASE / name).read_bytes()).hexdigest() == sha, name + ' changed')
    prompts = json.loads((BASE / 'ids.json').read_text())
    require(len(prompts['long']) == 2102, 'unexpected long prompt')
    if not args.run:
        print('P2.2 fixture hashes OK; no GPU work')
        return
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    signal.signal(signal.SIGHUP, lambda *_: sys.exit(1))
    guard()
    folder = Path(tempfile.mkdtemp(prefix='muse-p3-', dir=ROOT / 'p3'))
    print('logs and logits:', folder, flush=True)
    suite(folder, prompts)


if __name__ == '__main__':
    main()
