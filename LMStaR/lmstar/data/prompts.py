"""Query prompt of LMStaR and its token-exact packing under ``model.query_max_length``::

    <query_template(instruction)>User History:        e.g. "Instruct: <instruction>\\nQuery: User History:"
    [item ; statement ; statement]                    newest first (default), complete entries only
    ...
    Target Item:
    [item]<eos>

The target item is always kept; history entries are added newest first until the budget is exhausted
(``packing: stop``, default) or skipping the entries that do not fit (``skip``). ``history.target_position: first``
writes the target item before the history. Orders other than ``recency`` are ablations: ``chronological`` (same
entries, oldest first), ``random`` (random subset and order), ``random_selected`` (recency entries, random order).
"""
from __future__ import annotations

import random

from ..config import INSTRUCTION
from .dataset import DETERMINISTIC_ORDERS, ORDERS, PACKINGS

TARGET_POSITIONS = ('last', 'first')
DEFAULT_TEMPLATE = 'Instruct: {instruction}\nQuery: '
EMPTY = '[]'


def history_settings(cfg):
    """Resolved and validated history settings (part of the context-cache key)."""
    hc = cfg.get('history') or {}
    out = {'max_statements_per_interaction': hc.get('max_statements_per_interaction'),
           'order': hc.get('order', 'recency'), 'packing': hc.get('packing', 'stop'),
           'views': int(hc.get('views', 1) or 1)}
    target = hc.get('target_position', 'last')
    if target not in TARGET_POSITIONS:
        raise ValueError(f'history.target_position must be one of {TARGET_POSITIONS}')
    if target != 'last':
        out['target_position'] = target      # absent by default: the cache keys of earlier versions are unchanged
    if out['order'] not in ORDERS:
        raise ValueError(f'history.order must be one of {ORDERS}')
    if out['packing'] not in PACKINGS:
        raise ValueError(f'history.packing must be one of {PACKINGS}')
    if out['views'] < 1:
        raise ValueError('history.views must be >= 1')
    deterministic = out['order'] in DETERMINISTIC_ORDERS
    # random orders are seeded; deterministic orders do not depend on the seed (one cache for every seed)
    if deterministic:
        out['seed'] = None
        out['views'] = 1
    else:
        out['seed'] = int(hc['seed']) if hc.get('seed') is not None else int(cfg.get('seed', 40))
    return out


def query_prefix(cfg):
    mc = cfg['model']
    template = mc.get('query_template', DEFAULT_TEMPLATE)
    return template.format(instruction=mc.get('instruction', INSTRUCTION)) if '{instruction}' in template else template


class ContextBuilder:
    """Token ids of LMStaR query prompts (history lines are tokenised once and cached)."""

    def __init__(self, data, tok, cfg):
        self.data, self.tok, self.cfg = data, tok, cfg
        self.L = int(cfg['model']['query_max_length'])
        self.h = history_settings(cfg)
        self.first = self.h.get('target_position', 'last') == 'first'
        self.header = query_prefix(cfg) + ('Target Item:\n' if self.first else 'User History:\n')
        self._lines = {}

    def encode(self, text):
        return self.tok(text, add_special_tokens=True, truncation=False)['input_ids']

    def prime(self, records, batch_size=2048):
        """Tokenise history lines in batches; the cost of a line = its tokens + the newline."""
        todo = [h for h in records if h['iid'] not in self._lines]
        for j in range(0, len(todo), batch_size):
            chunk = todo[j:j + batch_size]
            texts = [self.data.history_line(h) for h in chunk]
            encoded = self.tok([t + '\n' for t in texts], add_special_tokens=False)['input_ids']
            for h, text, ids in zip(chunk, texts, encoded):
                self._lines[h['iid']] = (text, len(ids))

    def line(self, record):
        """(text, token cost) of a history entry."""
        if record['iid'] not in self._lines:
            self.prime([record])
        return self._lines[record['iid']]

    def frame(self, item_text):
        """Prompt text before and after the history lines."""
        if self.first:
            return self.header + item_text + '\nUser History:\n', ''
        return self.header, '\nTarget Item:\n' + item_text

    def rng(self, iid, view):
        return random.Random(f"{self.h['seed']}|{view}|{iid}")

    def pack(self, history, item_text):
        """Keep the longest prefix of ``history`` (prompt order) that fits the budget: (token ids, n kept).
        Line costs give an estimate; the final length is verified exactly (tokenisation is not additive at line
        boundaries, and the prompt length is monotone in the number of entries)."""
        prefix, suffix = self.frame(item_text)
        total = len(self.encode(prefix + EMPTY + suffix))
        if total > self.L:
            raise ValueError('Target item + instruction exceed model.query_max_length')
        self.prime(history)
        lines = [self.line(h) for h in history]
        n = 0
        for _, cost in lines:
            if total + cost > self.L:
                break
            total += cost
            n += 1
        cache = {}

        def ids_of(m):
            if m not in cache:
                cache[m] = self.encode(prefix + '\n'.join([lines[k][0] for k in range(m)] or [EMPTY]) + suffix)
            return cache[m]

        while n < len(lines) and len(ids_of(n + 1)) <= self.L:
            n += 1
        while n > 0 and len(ids_of(n)) > self.L:
            n -= 1
        return ids_of(n), n

    def build(self, iid, view=0, packing=None):
        """(token ids, number of history entries) of the LMStaR prompt of interaction ``iid``."""
        packing = packing or self.h['packing']
        order = self.h['order']
        item = self.data.item_text(self.data.records[iid]['item'])
        history = list(self.data.history_for(iid))
        if order == 'random':
            self.rng(iid, view).shuffle(history)
        if packing == 'stop' and order == 'recency':
            return self.pack(history, item)
        prefix, suffix = self.frame(item)
        base = len(self.encode(prefix + EMPTY + suffix))
        if base > self.L:
            raise ValueError(f'Target item + instruction exceed model.query_max_length for {iid}')
        self.prime(history)
        lines = [self.line(h) for h in history]

        def assemble(selected):
            return prefix + '\n'.join([lines[k][0] for k in selected] or [EMPTY]) + suffix

        if packing == 'stop':
            selected = list(range(self.pack(history, item)[1]))
        else:                                               # skip: every entry that still fits, in order
            selected, total = [], base
            for k, (_, cost) in enumerate(lines):
                if total + cost <= self.L:
                    selected.append(k)
                    total += cost
            while selected and len(self.encode(assemble(selected))) > self.L:
                selected.pop()
        if order == 'chronological':
            selected.reverse()
        if order == 'random_selected' and len(selected) > 1:
            self.rng(iid, view).shuffle(selected)
        ids = self.encode(assemble(selected))
        if len(ids) > self.L:
            raise RuntimeError(f'Packing invariant violated for {iid}')
        return ids, len(selected)
