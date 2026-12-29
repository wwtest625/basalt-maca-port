"""CPU tests only. Exercise the admission gate with a local sleeping process, never Docker."""
import os
from pathlib import Path
import signal
import subprocess
import sys

import numpy as np
import pytest

from tools import muse_glimmer_accept as suite


def listing(body):
    return f'Attached GPUs : 16\n| Process: |\n| GPU PID Process Name GPU Memory |\n| Usage(MiB) |\n|====|\n{body}\nEnd of Log'


def test_process_table(monkeypatch):
    assert suite.processes(listing('| no process found |')) == {}
    assert suite.processes(listing('| 0 123 VLLM::Worker 25000 |')) == {}
    for raw in ('', listing(''), listing('| 15 ??? |'), listing('| 15 1 x 2 |')[:-5]):
        with pytest.raises(RuntimeError):
            suite.processes(raw)
    for broken in ('15 456 busy 999 |', '| 15 456 busy 999', '15 456 busy 999'):
        with pytest.raises(RuntimeError):
            suite.processes(listing('| 0 123 busy 999 |\n' + broken))
    raw = listing('| 15 123 basalt 15114 |\n| 15 124 basalt 100 |')
    monkeypatch.setattr(suite.sp, 'check_output', lambda *a, **kw: raw)
    for owner in (None, 123, 124):
        with pytest.raises(RuntimeError, match='occupied'):
            suite.guard(owner)


@pytest.mark.skipif(not hasattr(os, 'pidfd_open') or not hasattr(signal, 'pidfd_send_signal') or
                    not Path('/proc/self/status').exists(), reason='Linux pidfd test')
@pytest.mark.parametrize('conflict', [False, True])
def test_gate(tmp_path, monkeypatch, conflict):
    popen = subprocess.Popen
    children = []

    def local(args, **kwargs):
        assert 'CUDA_VISIBLE_DEVICES=15' in args and 'HIP_VISIBLE_DEVICES=15' in args
        child = popen(args[args.index(suite.GPU) + 1:], **kwargs)
        children.append(child)
        return child

    def monitor(owner=None):
        if owner is None:
            return 0
        assert owner == children[0].pid
        if conflict:
            raise RuntimeError('occupied')
        return 50

    monkeypatch.setattr(suite.sp, 'Popen', local)
    monkeypatch.setattr(suite, 'guard', monitor)
    cmd = [sys.executable, '-c', 'import time;time.sleep(.3);print("done")']
    if conflict:
        with pytest.raises(RuntimeError, match='occupied'):
            suite.launch(cmd, tmp_path / 'run.log')
        assert children[0].returncode == -signal.SIGKILL
    else:
        assert suite.launch(cmd, tmp_path / 'run.log').endswith('done\n')
        assert children[0].returncode == 0


def test_logit_compare():
    x = np.ones((17, 4), dtype='f4')
    y = x.copy()
    suite.compare('test', x, y)
    y[-1, -1] = np.nextafter(np.float32(1), np.float32(2))
    with pytest.raises(RuntimeError, match='row=16 token=3'):
        suite.compare('test', x, y)
    y[-1, -1] = np.nan
    with pytest.raises(RuntimeError, match='nonfinite'):
        suite.compare('test', y, y)


def test_ring_and_strip_boundaries():
    # Check the slot lifetime invariant for every possible batch tail around both logical and physical wraps.
    for pos in (0, 1985, 2047, 2048, 2049, 2110, 2111, 4095, 4222):
        for n in range(1, 65):
            slots = {t % 2111: t for t in range(max(0, pos-2047), pos+n)}
            for row in range(pos, pos+n):
                first = max(0, row-2047)
                assert slots[first % 2111] == first and slots[row % 2111] == row
                assert row-first < 2048


def test_ordered_dot_pipeline():
    for count in range(1, 129):
        accum = [[] for _ in range(64)]
        result = {}
        for tick in range((count + 7) // 8 + 7):
            before = accum.copy()
            for lane in range(64):
                stage, group = lane % 8, lane // 8
                key = (tick-stage) * 8 + group
                if 0 <= key < count:
                    accum[lane] = (before[lane-1] if stage else []) + [(key, stage)]
                    if stage == 7:
                        result[key] = accum[lane]
        assert result == {k: [(k, s) for s in range(8)] for k in range(count)}


def test_mma_tile_coverage():
    # Each MMA lane receives four outputs, one for each row of its quarter.
    for n in range(1, 65):
        start = 0
        writes = []
        for width in (16, 4, 2, 1):
            while start + width <= n:
                for quarter in range(4):
                    for c in range(min(4, width)):
                        index = 4 * quarter + c
                        row = start + index % width
                        if width == 16 or quarter == 0:
                            writes.append(row)
                        # For short tiles the four K fragments must address the same token.
                        if width < 16:
                            assert row == start + c
                start += width
        assert writes == list(range(n))


@pytest.mark.parametrize('blocks', [16, 26, 78])
def test_mma_reference_order(blocks):
    # Symbolically compare each leaf and every grouping, not just the final set of dots.
    def tree(values):
        while len(values) > 1:
            half = len(values) // 2
            values = list(zip(values[:half], values[half:]))
        return values[0]

    reference = tree([tuple(tuple(range(32 * warp + lane, blocks * 16, 128))
                            for warp in range(4)) for lane in range(32)])
    waves = []
    for j in range(4):
        waves.append(tree([tuple(tuple(b * 16 + wave * 4 + j for b in range(2 * warp, blocks, 8))
                                 for warp in range(4)) for wave in range(8)]))
    assert tree(waves) == reference

    stride = blocks * 16
    codes = [None] * (32 * stride)
    meta = [None] * (32 * stride // 4)
    for i in range(len(codes)):
        row, k = divmod(i, stride)
        base = row // 16 * stride
        codes[(base + k) * 16 + row % 16] = i
        if k % 4 == 0:
            meta[(base + k) * 4 + row % 16] = i // 4
    for first in (0, 16):
        for lane in range(64):
            quarter, index = divmod(lane, 16)
            for k in range(0, stride, 4):
                src = (first + index) * stride + k + quarter
                assert codes[first * stride + (k + quarter) * 16 + index] == src
                assert meta[first * (stride // 4) + k * 4 + index] == src // 4
