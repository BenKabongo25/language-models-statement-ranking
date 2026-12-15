"""Atomic, fingerprinted token caches (``<output.root>/<Dataset>/token_cache/``).

* query contexts: compact int32 store; one file holds ``views`` training views (random history orders re-drawn per
  view) and view 0 for validation / test; training epoch e uses view (e - 1) % views;
* candidate statements: token ids of the document-tower inputs (``model.document_prefix`` + statement).

The fingerprints only contain settings that differ from their historical defaults, so caches built by earlier
versions (LMStarDual v1.4 onwards) are found and reused.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from ..utils import atomic_torch_save, digest
from .prompts import DEFAULT_TEMPLATE, ContextBuilder, history_settings

LOG = logging.getLogger('lmstar')
FORMAT = 'temporal_compact_v6'
# settings removed after v1.4 keep their v1.4 "disabled" value in the fingerprint
LEGACY_PRIOR = {'enabled': False, 'top_k': 10, 'min_count': 1, 'train_scope': 'leave_one_out',
                'heading': 'Target Item Frequent Statements:'}


def tokenizer_key(tok):
    eos = getattr(tok, 'appended_eos_id', None)
    return {'appended_eos': int(eos)} if eos is not None else {}


# ------------------------------------------------------------------------------------------------- contexts
class ContextStore:
    """Read-only view of the cached query contexts: ``store[iid]``, ``store.get(iid, view)``."""

    def __init__(self, flat, keys, starts, lengths, n_history, views):
        self.flat, self.views = flat, int(views)
        self._pos = {k: j for j, k in enumerate(keys)}
        self.starts, self.lengths, self._n_history = starts.tolist(), lengths.tolist(), n_history.tolist()

    def _index(self, iid, view):
        j = self._pos.get(f'{view}|{iid}')
        if j is None and view:
            j = self._pos.get(f'0|{iid}')            # evaluation interactions only exist in view 0
        if j is None:
            raise KeyError(iid)
        return j

    def get(self, iid, view=0):
        j = self._index(iid, view)
        return self.flat[self.starts[j]:self.starts[j] + self.lengths[j]]

    def length(self, iid, view=0):
        return self.lengths[self._index(iid, view)]

    def n_history(self, iid, view=0):
        return self._n_history[self._index(iid, view)]

    def view(self, v):
        return _View(self, v)

    def __contains__(self, iid):
        return f'0|{iid}' in self._pos

    def __getitem__(self, iid):
        return self.get(iid, 0)

    def __len__(self):
        return sum(1 for k in self._pos if k.startswith('0|'))


class _View:
    def __init__(self, store, v):
        self.store, self.v = store, int(v) % store.views

    def __getitem__(self, iid):
        return self.store.get(iid, self.v)

    def __contains__(self, iid):
        return iid in self.store


def _metadata(data, cfg, splits, tok=None):
    inputs = []
    for name in ('interactions.csv', 'items.csv', 'id2statement_match.json'):
        stat = (data.root / name).stat()
        inputs.append((name, stat.st_size, stat.st_mtime_ns))
    mc = cfg['model']
    meta = {'inputs': inputs, 'data': str(data.root.resolve()), 'model': mc['name'],
            'max_length': int(mc['query_max_length']), 'instruction': mc.get('instruction'),
            'history': dict(history_settings(cfg), item_prior=LEGACY_PRIOR), 'test_context': data.test_context,
            'splits': sorted(splits), 'rating': {'enabled': False}, 'format': FORMAT,
            'validation': 'last_train_per_test_user'}
    if mc.get('query_template', DEFAULT_TEMPLATE) != DEFAULT_TEMPLATE:
        meta['query_template'] = mc['query_template']
    if tok is not None and tokenizer_key(tok):
        meta['tokenizer'] = tokenizer_key(tok)
    return meta


def cache_path(data, cfg, splits=('train', 'val', 'test'), tok=None):
    """(path, metadata) of the context cache of ``splits``."""
    meta = _metadata(data, cfg, splits, tok)
    root = Path(cfg['output']['root']) / data.name / 'token_cache'
    return root / f'history_{cfg["model"]["query_max_length"]}_{digest(meta)}.pt', meta


def _load(path, meta):
    if not path.exists():
        return None
    obj = torch.load(path, map_location='cpu', weights_only=True)
    if obj.get('metadata') != meta:
        return None
    return ContextStore(obj['flat'], obj['keys'], obj['starts'], obj['lengths'], obj['n_history'], obj['views'])


def _percentiles(values):
    v = sorted(values)
    if not v:
        return 'n/a'
    return f'p50={v[len(v) // 2]} p90={v[int(.9 * (len(v) - 1))]} p99={v[int(.99 * (len(v) - 1))]} max={v[-1]}'


def prepare_contexts(data, tok, cfg, splits=('train', 'val', 'test')):
    """Build (or load) the query contexts of ``splits``. Validation / test interactions are never dropped."""
    splits = tuple(s for s in ('train', 'val', 'test') if s in splits)
    path, meta = cache_path(data, cfg, splits, tok)
    path.parent.mkdir(parents=True, exist_ok=True)
    store = _load(path, meta)
    if store is not None:
        LOG.info('Token cache HIT %s | usable=%d | views=%d', path, len(store), store.views)
        _audit(data, store, splits)
        return store
    views = meta['history']['views'] if 'train' in splits else 1
    builder = ContextBuilder(data, tok, cfg)
    required = set().union(*(data.ids_by_split[s] for s in splits if s != 'train'))
    builder.prime([data.records[i] for i in sorted(data.ids_by_split['train'] | data.val_ids)])
    keys, chunks, starts, lengths, n_history = [], [], [], [], []
    offset, no_history, dropped, fallback = 0, 0, 0, 0

    def add(key, ids, n):
        nonlocal offset
        arr = np.asarray(ids, dtype=np.int32)
        chunks.append(arr)
        keys.append(key)
        starts.append(offset)
        lengths.append(len(arr))
        n_history.append(n)
        offset += len(arr)

    train_ok = []
    for split in splits:
        for iid in tqdm(sorted(data.ids_by_split[split]), desc=f'Contexts {split} (view 0)'):
            if split == 'train' and not data.history_for(iid):
                no_history += 1
                continue
            ids, n = builder.build(iid, 0)
            if split == 'train' and n == 0:
                dropped += 1                         # training needs >= 1 complete past interaction
                continue
            add(f'0|{iid}', ids, n)
            if split == 'train':
                train_ok.append(iid)
    for v in range(1, views):
        for iid in tqdm(train_ok, desc=f'Contexts train (view {v})'):
            ids, n = builder.build(iid, v)
            if n == 0:                               # an entry fits alone (view 0), so 'skip' always finds one
                ids, n = builder.build(iid, v, packing='skip')
                fallback += 1
            add(f'{v}|{iid}', ids, n)
    if not required <= {k.split('|', 1)[1] for k in keys if k.startswith('0|')}:
        raise RuntimeError('Evaluation coverage invariant violated')
    if not keys:
        raise RuntimeError('No contexts built')
    flat = torch.from_numpy(np.concatenate(chunks))
    obj = {'metadata': meta, 'flat': flat, 'keys': keys, 'starts': torch.tensor(starts, dtype=torch.long),
           'lengths': torch.tensor(lengths, dtype=torch.long), 'n_history': torch.tensor(n_history, dtype=torch.long),
           'n_prior': torch.zeros(len(keys), dtype=torch.long),            # v1.4 layout
           'views': views}
    atomic_torch_save(obj, path)
    store = ContextStore(flat, keys, obj['starts'], obj['lengths'], obj['n_history'], views)
    LOG.info('Token cache CREATED %s | contexts=%d | views=%d | train_no_history=%d | train_dropped_no_fit=%d | '
             'view_fallback_to_skip=%d | history=%s', path, len(keys), views, no_history, dropped, fallback,
             json.dumps(history_settings(cfg)))
    _audit(data, store, splits)
    return store


def _audit(data, store, splits):
    for split in splits:
        ids = [i for i in sorted(data.ids_by_split[split]) if i in store]
        if not ids:
            continue
        lengths = [store.length(i) for i in ids]
        kept = [store.n_history(i) for i in ids]
        available = [len(data.history_for(i)) for i in ids]
        no_fit = sum(1 for i in ids if not data.history_for(i))
        LOG.info('%s contexts=%d/%d | empty=[] %d (no authorized history=%d) | history entries mean=%.2f '
                 '(available mean=%.2f, fully kept=%.1f%%) | tokens %s', split, len(ids), len(data.ids_by_split[split]),
                 sum(1 for x in kept if x == 0), no_fit, sum(kept) / len(kept), sum(available) / len(available),
                 100 * sum(a == b for a, b in zip(kept, available)) / len(kept), _percentiles(lengths))


# ----------------------------------------------------------------------------------------------- statements
def statement_tokens(data, tok, cfg, root):
    """(sorted statement ids, token ids of ``document_prefix + statement``), cached in ``root``."""
    ids = sorted(data.statements)
    prefix = cfg['model'].get('document_prefix') or ''
    texts = [prefix + data.statement_text(s) for s in ids]
    meta = {'model': cfg['model']['name'], 'max_length': cfg['model']['document_max_length'],
            'ids_and_text_hash': digest(list(zip(ids, texts))), 'format': 'direct_match_v1', **tokenizer_key(tok)}
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / f'statement_tokens_{digest(meta)}.pt'
    if path.exists():
        obj = torch.load(path, map_location='cpu', weights_only=True)
        if obj['meta'] == meta and obj['ids'] == ids:
            LOG.info('Statement token cache HIT %s | count=%d', path, len(ids))
            return ids, obj['tokens']
    LOG.info('Statement token cache MISS | tokenizing %d statements', len(ids))
    rows = []
    for j in tqdm(range(0, len(texts), 1024), desc='Tokenize statements'):
        rows.extend(tok(texts[j:j + 1024], add_special_tokens=True, truncation=True,
                        max_length=int(cfg['model']['document_max_length']))['input_ids'])
    atomic_torch_save({'meta': meta, 'ids': ids, 'tokens': rows}, path)
    LOG.info('Statement token cache CREATED %s', path)
    return ids, rows
