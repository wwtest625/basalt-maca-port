"""Pack Meta's text-only INT4 QAD release. Q4_K blocks and folded norms are already final."""
import json
import math
import os
from pathlib import Path
import tempfile

from gguf_reader import GGUFFile
from model_file import ModelWriter


def shapes():
    d, f, v = 6656, 19968, 202048
    yield 'token_embd.weight', [d, v]
    yield 'output.weight', [d, v]
    yield 'output_norm.weight', [d]
    for i in range(52):
        for key, dims in {
            'attn_q': [d, 4096], 'attn_k': [d, 256], 'attn_v': [d, 256], 'attn_gate': [d, 4096],
            'attn_output': [4096, d], 'ffn_gate': [d, f], 'ffn_up': [d, f], 'ffn_down': [f, d],
            'attn_norm': [d], 'ffn_norm': [d], 'post_attention_norm': [d], 'post_ffw_norm': [d],
            'attn_q_norm': [128], 'attn_k_norm': [128],
        }.items():
            yield f'blk.{i}.{key}.weight', dims


def validate(g, size):
    kv = g.metadata
    expected = {'block_count': 52, 'embedding_length': 6656, 'feed_forward_length': 19968,
                'attention.head_count': 32, 'attention.head_count_kv': 2, 'attention.key_length': 128,
                'attention.value_length': 128, 'attention.sliding_window': 2048, 'context_length': 1048576,
                'rope.dimension_count': 128, 'rope.freq_base_swa': 500000, 'vocab_size': 202048,
                'attention.layer_norm_rms_epsilon': 1e-5, 'logit_scale': 1 / math.sqrt(26),
                'final_logit_softcapping': 20}
    for key, value in expected.items():
        if not math.isclose(kv.get('muse-glimmer.' + key, 0), value, rel_tol=1e-6):
            raise ValueError(f'unexpected Muse Glimmer {key}')
    if (kv.get('general.architecture') != 'muse-glimmer' or kv.get('tokenizer.ggml.pre') != 'inkling2'
            or len(kv.get('tokenizer.ggml.tokens', [])) != 202048 or not kv.get('tokenizer.chat_template')
            or kv.get('muse-glimmer.attention.sliding_window_pattern') != [True, True, True, False] * 13):
        raise ValueError('unexpected architecture, tokenizer or SWA pattern')
    want = dict(shapes())
    index = {}
    end = 0
    for t in sorted(g.tensors, key=lambda x: x.offset):
        if want.pop(t.name, None) != t.shape or t.type_id != (12 if len(t.shape) == 2 else 0):
            raise ValueError(f'unexpected tensor {t.name}: {t.type_name} {t.shape}')
        n = t.expected_bytes()
        if not n or t.offset < end or t.offset % 32 or g.data_start + t.offset + n > size:
            raise ValueError(f'invalid range for {t.name}')
        index[t.name] = dict(type=t.type_name, type_id=t.type_id, shape=t.shape, offset=t.offset, bytes=n)
        end = t.offset + n
    if want:
        raise ValueError(f'missing tensor {next(iter(want))}')
    return index, end


def build(path, out, name, dry_run, force, export_tokenizer, fingerprint):
    g = GGUFFile(path)
    size = path.stat().st_size
    tensors, length = validate(g, size)
    print(f'Muse Glimmer: {len(tensors)} tensors, {length} bytes, no requantization')
    if dry_run:
        return
    dest = Path(out)
    if dest.resolve() == path.resolve() or (dest.exists() and not force):
        raise ValueError(f'refusing to overwrite {dest}')
    kv = {k.replace('muse-glimmer.', 'muse_glimmer.', 1): v for k, v in g.metadata.items()}
    kv['general.architecture'] = 'muse_glimmer'
    meta = dict(format='basalt', version=2, arch='muse_glimmer', name=name or g.metadata['general.name'],
                sources=[dict(path=path.name, size=size, fingerprint_sha256_first_last_64mib_and_size=fingerprint(path))],
                gguf_kv=kv, tensors=tensors, converter={'tool': 'tools/convert/convert.py'})
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as folder:
        files = export_tokenizer(path, Path(folder))
        tmp = Path(folder) / 'model.basalt'
        w = ModelWriter(str(tmp))
        try:
            for p in files:
                w.add_file('tokenizer/' + p.name, str(p))
            w.add_file('gguf', str(path), g.data_start, length)
            w.add_bytes('meta', json.dumps(meta, ensure_ascii=False, separators=(',', ':')).encode())
            w.close()
        finally:
            w.f.close()
        if force:
            os.replace(tmp, dest)
        else:
            os.link(tmp, dest)
