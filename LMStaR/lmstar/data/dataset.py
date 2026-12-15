"""Interactions, splits and leakage-safe histories.

Files (``<dataset.root>/<name>/<dataset.final_subdir>/``): ``interactions.csv``, ``items.csv``,
``id2statement_match.json``, ``item_candidates_match.csv``.

* validation = the last train interaction (timestamp, sequence index, id) of every test user; FIT = train - validation;
* training history = FIT interactions strictly before the target; validation history = all FIT interactions;
  test history = FIT + validation (``evaluation.test_context: fit_plus_val``, default) or FIT (``fit_only``);
* negatives = FIT statements of the target item minus the FIT positives of the (user, item) pair and the target's.
"""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

TEST_CONTEXTS = ('fit_plus_val', 'fit_only')
ORDERS = ('recency', 'chronological', 'random', 'random_selected')
DETERMINISTIC_ORDERS = ('recency', 'chronological')
PACKINGS = ('stop', 'skip')


def read_rows(path):
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def split_ids(value):
    """``'12:34'`` -> ``('12', '34')``."""
    return tuple(x for x in (value or '').split(':') if x)


def order_key(record):
    return record['ts'], record['seq'], record['iid']


@dataclass(frozen=True)
class Example:
    interaction_id: str
    user_id: str
    item_id: str
    positives: tuple[str, ...]


class HistoryDataset:
    def __init__(self, cfg):
        self.cfg = cfg
        dc = cfg['dataset']
        self.name = dc['name']
        self.root = Path(dc['root']) / self.name / dc.get('final_subdir', 'statement_ranking/final')
        self.test_context = (cfg.get('evaluation') or {}).get('test_context', 'fit_plus_val')
        if self.test_context not in TEST_CONTEXTS:
            raise ValueError(f'evaluation.test_context must be one of {TEST_CONTEXTS}')
        statements = json.loads((self.root / 'id2statement_match.json').read_text(encoding='utf-8'))
        self.statements = {str(k): v for k, v in statements.items()}
        self.items = {r['item_id']: json.loads(r['metadata_json']) for r in read_rows(self.root / 'items.csv')}
        self.item_candidates = {r['item_id']: split_ids(r['statement_ids'])
                                for r in read_rows(self.root / 'item_candidates_match.csv')}
        self.records = {}
        for r in read_rows(self.root / 'interactions.csv'):
            self.records[r['interaction_id']] = {
                'iid': r['interaction_id'], 'user': r['user_id'], 'item': r['item_id'],
                'ts': int(float(r['timestamp'])), 'seq': int(r.get('user_sequence_index') or 0),
                'split': r['split'].lower(), 'positives': split_ids(r.get('match_statement_ids'))}
        self._build_splits()

    def _build_splits(self):
        test = [x for x in self.records.values() if x['split'] == 'test']
        test_users = {x['user'] for x in test}
        train_of_test_users = defaultdict(list)
        for x in self.records.values():
            if x['split'] == 'train' and x['user'] in test_users:
                train_of_test_users[x['user']].append(x)
        self.val_ids = {max(v, key=order_key)['iid'] for v in train_of_test_users.values() if v}
        train = {x['iid'] for x in self.records.values() if x['split'] == 'train'}
        self.ids_by_split = {'train': train - self.val_ids, 'val': self.val_ids, 'test': {x['iid'] for x in test}}
        self.split_of = {iid: split for split, ids in self.ids_by_split.items() for iid in ids}
        self.history = defaultdict(list)                  # FIT interactions per user, chronological
        self.train_item_candidates = defaultdict(set)     # FIT statements per item
        self.train_pair_positives = defaultdict(set)      # FIT positives per (user, item)
        for iid in self.ids_by_split['train']:
            x = self.records[iid]
            self.history[x['user']].append(x)
            self.train_item_candidates[x['item']].update(x['positives'])
            self.train_pair_positives[x['user'], x['item']].update(x['positives'])
        for interactions in self.history.values():
            interactions.sort(key=order_key)
        self.val_by_user = {self.records[iid]['user']: self.records[iid] for iid in self.val_ids}

    # ------------------------------------------------------------------------------------------------- texts
    def item_text(self, item_id):
        """Amazon: ``[name | brand | cat > ... | $price]``; Yelp: ``[name | cat , ... | city, state]``."""
        meta = self.items.get(item_id, {})

        def clean(value):
            return ' '.join(str(value).split()).replace('|', '/').replace(';', ',')

        yelp = self.name == 'Yelp'
        fields = []
        if meta.get('name'):
            fields.append(clean(meta['name']))
        if meta.get('brand') and not yelp:
            fields.append(clean(meta['brand']))
        cats = meta.get('categories') or []
        if isinstance(cats, str):
            cats = [cats]
        if cats:
            fields.append((' , ' if yelp else ' > ').join(clean(v) for v in cats if v))
        if yelp:
            location = ', '.join(clean(meta[k]) for k in ('city', 'state') if meta.get(k))
            if location:
                fields.append(location)
        elif meta.get('price') is not None:
            try:
                price = float(meta['price'])
                if math.isfinite(price):
                    fields.append(f'${price:.2f}')
            except (ValueError, TypeError):
                pass
        return '[' + ' | '.join(fields or ['Unknown item']) + ']'

    def item_category(self, item_id):
        """Category list of an item (metadata ``categories``)."""
        cats = self.items.get(item_id, {}).get('categories') or []
        if isinstance(cats, str):
            cats = [c.strip() for c in cats.split(',')]
        return [str(c).strip() for c in cats if str(c).strip()]

    def statement_text(self, sid):
        return self.statements[str(sid)]

    def history_line(self, record):
        """``[item ; statement ; statement]`` (the item alone when it has no statement)."""
        cap = self.cfg['history'].get('max_statements_per_interaction')
        texts = [self.statements[s].strip().replace('\n', ' ') for s in record['positives']
                 if s in self.statements and self.statements[s].strip()]
        if cap is not None:
            texts = texts[:int(cap)]
        item = self.item_text(record['item'])
        return item[:-1] + ' ; ' + ' ; '.join(texts) + ']' if texts else item

    # --------------------------------------------------------------------------------------------- histories
    def history_for(self, iid):
        """Authorised past interactions of an interaction, newest first."""
        x = self.records[iid]
        history = self.history[x['user']]
        split = self.split_of[iid]
        if split == 'train':
            return [h for h in reversed(history) if h['ts'] < x['ts']]          # strict past
        if split == 'test' and self.test_context == 'fit_plus_val' and x['user'] in self.val_by_user:
            return sorted(history + [self.val_by_user[x['user']]], key=order_key, reverse=True)
        return list(reversed(history))                                       # all FIT

    # ---------------------------------------------------------------------------------------------- examples
    def examples(self, split):
        """Validation / test examples are never dropped; training examples need a non-empty past."""
        out = []
        for iid in sorted(self.ids_by_split[split]):
            x = self.records[iid]
            if split != 'train' or self.history_for(iid):
                out.append(Example(iid, x['user'], x['item'], x['positives']))
        return out

    def negatives(self, example):
        return tuple(sorted(self.train_item_candidates[example.item_id]
                            - self.train_pair_positives[example.user_id, example.item_id]
                            - set(example.positives)))

    def candidates(self, item_id):
        return self.item_candidates.get(item_id, ())

    def summary(self):
        return {'dataset': self.name, 'raw': len(self.records),
                'split_counts': {k: len(v) for k, v in self.ids_by_split.items()},
                'temporal_eligible': {k: len(self.examples(k)) for k in self.ids_by_split},
                'test_context': self.test_context}
