# Statement-ranking benchmark

This folder holds the files that `baselines/` and `LMStaR/` read, one archive per dataset. They contain the
interactions, the item metadata used in the prompts and the extracted statements, but no review text. With them you
can skip the statement pipeline entirely and start at step 5 of the [root README](../README.md#reproducing-the-paper).

| dataset | archive | users | items | interactions (train / test) | unique statements | source |
|---|---|---:|---:|---:|---:|---|
| Beauty | `Beauty.tar.gz` (7.5 MB) | 10,819 | 6,289 | 97,484 (86,677 / 10,807) | 59,803 | [Amazon Reviews 2014](https://jmcauley.ucsd.edu/data/amazon/links.html), 5-core *Beauty* |
| Toys | `Toys.tar.gz` (6.1 MB) | 8,556 | 5,662 | 74,775 (66,264 / 8,511) | 63,333 | [Amazon Reviews 2014](https://jmcauley.ucsd.edu/data/amazon/links.html), 5-core *Toys and Games* |
| Yelp | `Yelp.tar.gz` (9.6 MB) | 5,209 | 3,787 | 83,298 (78,089 / 5,209) | 81,516 | [Yelp dataset](https://www.yelp.com/dataset), 2013 files |

**Yelp licence.** `Yelp.tar.gz` is derived from the Yelp Open Dataset and remains subject to the
[Yelp dataset terms](https://www.yelp.com/dataset) (academic, non-commercial use). Read and accept them before using
this archive.

## 1. Install the archives

Every component looks for the benchmark in `data/processed/<Dataset>/statement_ranking/final/`, at the repository
root. Each archive already contains the `<Dataset>/statement_ranking/final/` folders, so it is extracted straight into
`data/processed/`. From the repository root:

```bash
mkdir -p data/processed
for f in benchmark/*.tar.gz; do tar xzf "$f" -C data/processed; done
```

Expected result:

```text
data/processed/
├── Beauty/statement_ranking/final/{interactions.csv, interactions_match.csv, items.csv,
│                                   id2statement_match.json, item_candidates_match.csv}
├── Toys/statement_ranking/final/   (same five files)
└── Yelp/statement_ranking/final/   (same five files)
```

If `data/processed` already points to other storage (`ln -s /path/to/processed data/processed`, see the root
README), extract into that folder instead: the commands do not change. To keep the data elsewhere without a link, set
`dataset.root` in both configurations: `/path/to/processed` in `LMStaR/configs/base.yaml`, and
`/path/to/processed/{dataset}/statement_ranking` in `baselines/configs/base.yaml` (keep `{dataset}` as is).

Quick check:

```bash
for d in Beauty Toys Yelp; do
  f=data/processed/$d/statement_ranking/final/interactions.csv
  [ -f "$f" ] && echo "$d: $(($(wc -l < "$f") - 1)) interactions" || echo "$d: missing"
done
```

## 2. Files

| file | content |
|---|---|
| `interactions.csv` | one row per interaction: `interaction_id, user_id, item_id, rating, timestamp, split` (`train` / `test`), `user_sequence_index` (position in the user's chronological sequence), `match_statement_ids` (positive statements, `:`-separated). Read by LMStaR |
| `interactions_match.csv` | the same interactions, in the layout read by the baselines |
| `items.csv` | `item_id, metadata_json`: name, brand, categories, price (Amazon) or city, state (Yelp), used in the prompts |
| `id2statement_match.json` | statement id -> statement text |
| `item_candidates_match.csv` | `item_id, statement_ids`: the candidate statements ranked for each item (`:`-separated) |

## 3. Rebuild Yelp from the raw data (optional)

`Yelp.tar.gz` is enough to run the models. To rebuild the benchmark from the original reviews instead:

1. Download the [Yelp dataset](https://www.yelp.com/dataset) after accepting its terms.
2. Put the reviews, business and user files in `data/raw/Yelp2013/` under the names listed in
   [`statement_pipeline/configs/datasets.yaml`](../statement_pipeline/configs/datasets.yaml):
   `review_Yelp.json`, `meta_business_Yelp.json`, `meta_user_Yelp.json`.
3. Run the four stages (details in [`statement_pipeline`](../statement_pipeline/README.md); stage 2 needs GPUs and
   vLLM, stage 3 one GPU):

```bash
cd statement_pipeline
python -m process.process_datasets --dataset Yelp
python -m evidence_pipeline.slurm.submit_pipeline --dataset Yelp      # SLURM; wait for the jobs to finish
# publish the composed run: link evidence_pipeline/final as shown in the statement_pipeline README
bash clustering_pipeline/scripts/run_dataset.sh Yelp
bash statement_ranking/scripts/run_dataset.sh Yelp
```

The code reads the 2013 format of the Yelp files: one JSON object per line, review dates as `YYYY-MM-DD`, business
addresses in `full_address`. More recent releases add the time to the review dates, which stage 1 rejects; adapt
`yelp_review` and `yelp_item` in
[`statement_pipeline/process/adapters.py`](../statement_pipeline/process/adapters.py) to use one of them. The
statistics above are those of the 2013 files.

The last stage writes `data/processed/Yelp/statement_ranking/final/`, which contains the five files above plus other
outputs that the models do not read. The baselines then run with `--dataset Yelp` and LMStaR with
`--config configs/datasets/yelp.yaml`.

## 4. Create or update an archive

After rebuilding a dataset with `statement_pipeline/`, package only the benchmark files, from the repository root:

```bash
d=Beauty    # Beauty | Toys | Yelp
f=$d/statement_ranking/final
COPYFILE_DISABLE=1 tar czf benchmark/$d.tar.gz -C data/processed \
    $f/interactions.csv $f/interactions_match.csv $f/items.csv \
    $f/id2statement_match.json $f/item_candidates_match.csv
tar tzf benchmark/$d.tar.gz     # must list exactly these five files
```

- List the five files rather than the whole `final/` folder: the pipeline also writes `original_statements_*.csv`
  there, whose `source_span` column contains excerpts of the reviews.
- `-C data/processed` keeps the paths relative (`Beauty/statement_ranking/final/...`), so the archive extracts into
  `data/processed/` as in section 1.
- `COPYFILE_DISABLE=1` stops macOS from adding `._*` files and extended attributes, which otherwise print
  `Ignoring unknown extended header keyword` warnings when extracting on Linux. On macOS you can also add
  `--no-mac-metadata`.
- Keep each archive under GitHub's 100 MB file limit (the current ones are below 10 MB).
- The provided archives keep only the columns listed in section 2 and the item metadata used in the prompts. A rebuilt
  dataset has extra columns and metadata fields, which the models ignore.
