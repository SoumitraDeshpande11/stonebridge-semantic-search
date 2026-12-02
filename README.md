# Stonebridge Semantic Search

Case Study #85 from the *LLM, RAG & Agentic AI* mini-project list. Search 60 synthetic engineering research records by meaning, apply metadata filters, and inspect measured retrieval quality. Student search shows only the 55 open records.

## Run

On the project Mac, double-click **Start Stonebridge.command**.

From a fresh clone, install uv and ensure `curl` is available. The first run downloads the public embedding model. Search runs locally after setup and needs no API key. [Install uv](https://docs.astral.sh/uv/getting-started/installation/)

```bash
uv run --locked python app.py --open
```

Open [the repository app](http://127.0.0.1:8585/). Choose **Solar irrigation** to see three Mechanical results. Change **Filter timing** to **After ranking** and apply the filters to see one result. Choose **No matching research** to try the similarity cutoff. Use **Evaluation** to view the measured results.

## Reproduce the evaluation

```bash
uv run --locked python evaluate.py
```

Restart the app to refresh its Evaluation page.

- [Search engine](search.py) and [web app](app.py)
- [Sample repository](data/repository.json) and [25 labelled queries](data/queries.json)
- [Report](evaluation/REPORT.md), [metrics](evaluation/metrics.csv), [per-query rankings](evaluation/results_by_query.csv), and [cutoff results](evaluation/threshold.csv)

The app embeds abstracts and queries with MiniLM and ranks them by cosine similarity. The embedding model is distributed under Apache 2.0. [Model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
