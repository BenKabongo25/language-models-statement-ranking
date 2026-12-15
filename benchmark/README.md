# Statement-ranking benchmark

Only the files read by `baselines/` and `LMStaR/` (no review text). One archive per dataset, extracted from the repository root:

```bash
mkdir -p data/processed
for f in benchmark/*.tar.gz; do tar xzf "$f" -C data/processed; done
```

Each archive contains `<Dataset>/statement_ranking/final/`:

| file | content |
|---|---|
| `interactions.csv` | user, item, rating, timestamp, split, position in the user sequence, positive statements (LMStaR) |
| `interactions_match.csv` | the same interactions, in the layout read by the baselines |
| `items.csv` | item metadata used in the prompts (name, brand, categories, price / city, state) |
| `id2statement_match.json` | statement id -> text |
| `item_candidates_match.csv` | candidate statements ranked for each item |

Beauty and Toys are derived from [Amazon Reviews 2014](https://jmcauley.ucsd.edu/data/amazon/links.html).
Yelp: see `statement_pipeline/` to build it from the [Yelp dataset](https://www.yelp.com/dataset).
