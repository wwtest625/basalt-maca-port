import json
from pathlib import Path
import sys

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import muse_glimmer as muse
from gguf_writer import GGUFWriter
from model_file import ModelFile


@pytest.fixture
def source(tmp_path, monkeypatch):
    w = GGUFWriter()
    w.add('general.architecture', 'muse-glimmer')
    w.add('general.name', 'fixture')
    w.add('tokenizer.ggml.pre', 'inkling2')
    w.add('tokenizer.ggml.tokens', ['x'] * 202048)
    w.add('tokenizer.chat_template', '{{ bos_token }}')
    for k, v in {'block_count': 52, 'embedding_length': 6656, 'feed_forward_length': 19968,
                 'attention.head_count': 32, 'attention.head_count_kv': 2, 'attention.key_length': 128,
                 'attention.value_length': 128, 'attention.sliding_window': 2048, 'context_length': 1048576,
                 'attention.sliding_window_pattern': [True, True, True, False] * 13,
                 'rope.dimension_count': 128, 'rope.freq_base_swa': 500000, 'vocab_size': 202048,
                 'attention.layer_norm_rms_epsilon': 1e-5, 'logit_scale': 0.1961161345243454,
                 'final_logit_softcapping': 20}.items():
        w.add('muse-glimmer.' + k, v)
    w.add_raw('output.weight', [256, 1], 'Q4_K', bytes(range(144)))
    w.add_raw('output_norm.weight', [8], 'F32', bytes(range(32)))
    monkeypatch.setattr(muse, 'shapes', lambda: [('output.weight', [256, 1]), ('output_norm.weight', [8])])
    return w.write(tmp_path / 'small.gguf')


def test_pack(source):
    dest = source.with_suffix('.basalt')
    args = (source, dest, None, False, False, lambda *_: [], lambda _: 'fixture')
    muse.build(*args)
    pack = ModelFile(str(dest))
    meta = json.loads(pack.read('meta'))
    assert meta['arch'] == meta['gguf_kv']['general.architecture'] == 'muse_glimmer'
    assert meta['gguf_kv']['muse_glimmer.block_count'] == 52
    assert pack.verify('gguf')
    for name, size in [('output.weight', 144), ('output_norm.weight', 32)]:
        off = meta['tensors'][name]['offset']
        assert pack.read('gguf')[off:off + size] == bytes(range(size))
    with pytest.raises(ValueError, match='overwrite'):
        muse.build(*args)


def test_ranges(source):
    g = muse.GGUFFile(source)
    size = source.stat().st_size
    with pytest.raises(ValueError, match='invalid range'):
        muse.validate(g, size - 1)
    g.tensors[1].offset = 0
    with pytest.raises(ValueError, match='invalid range'):
        muse.validate(g, size)
    g.tensors[0].type_id = 13
    with pytest.raises(ValueError, match='unexpected tensor'):
        muse.validate(g, size)
    g.metadata['muse-glimmer.attention.sliding_window_pattern'][0] = False
    with pytest.raises(ValueError, match='SWA'):
        muse.validate(g, size)


def test_release_layout():
    tensors = dict(muse.shapes())
    assert len(tensors) == 731
    assert sum(len(s) == 2 for s in tensors.values()) == 418
    assert sum(s[0] * s[1] // 256 * 144 if len(s) == 2 else s[0] * 4 for s in tensors.values()) == 15673149440
