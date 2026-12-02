import csv
import json
from pathlib import Path
from statistics import mean

from search import Filters, ROOT, VectorIndex


KS = (3, 5, 10, 20)
METRICS = ("precision", "recall", "reciprocal_rank")


def read_data(filename):
    return json.loads((ROOT / "data" / filename).read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def measure(hits, relevant, k):
    ids = [hit.document.id for hit in hits]
    found = len(relevant.intersection(ids))
    rr = next((1 / rank for rank, doc_id in enumerate(ids, 1) if doc_id in relevant), 0.0)
    return {
        "returned": len(ids),
        "retrieved_ids": " ".join(ids),
        "precision": found / k,
        "recall": found / len(relevant) if relevant else None,
        "reciprocal_rank": rr if relevant else None,
    }


def select_threshold(index):
    cases = read_data("threshold_calibration.json")
    observations = []
    for case in cases:
        score = index.search(case["query"], 1)[0].score
        observations.append({**case, "top_score": score})
    scores = sorted({item["top_score"] for item in observations})
    cutoffs = [-1.0, *(round((a + b) / 2, 4) for a, b in zip(scores, scores[1:])), 1.0]

    def rates(cutoff):
        retained = [
            item["top_score"] >= cutoff for item in observations if item["has_relevant_document"]
        ]
        declined = [
            item["top_score"] < cutoff for item in observations if not item["has_relevant_document"]
        ]
        return (mean(retained) + mean(declined)) / 2, mean(retained), -cutoff

    cutoff = max(cutoffs, key=rates)
    return cutoff, observations, rates(cutoff)[0]


def check_access(index):
    restricted = [doc for doc in index.documents if doc.access == "restricted"]
    assert restricted, "The access check needs at least one restricted item."
    best_matches = 0
    student_checks = 0
    for doc in restricted:
        vector = index.embedder.encode([doc.title])[0]
        control = index.rank(vector, 1, allow_restricted=True)[0].document
        best_matches += control.id == doc.id
        for strategy in ("pre", "post"):
            for k in KS:
                student = index.rank(vector, k, strategy=strategy)
                assert all(hit.document.access == "open" for hit in student)
                assert index.rank(
                    vector, k, Filters(access="restricted"), strategy=strategy
                ) == []
                student_checks += 2
    assert best_matches == len(restricted), "Each probe must rank its restricted item first in the control."
    return {
        "restricted_documents": len(restricted),
        "restricted_top_matches_in_control": best_matches,
        "student_checks": student_checks,
        "restricted_student_results": 0,
    }


def main():
    directory = ROOT / "evaluation"
    directory.mkdir(exist_ok=True)
    index = VectorIndex()
    cases = read_data("queries.json")
    answerable = [case for case in cases if case["relevant_ids"]]
    filtered = [case for case in answerable if case["filters"]]
    assert len(cases) == len({case["id"] for case in cases}) == 25
    assert len(filtered) >= 5
    documents = {doc.id: doc for doc in index.open_documents}
    threshold, calibration, calibration_accuracy = select_threshold(index)

    rows = []
    threshold_rows = []
    comparison = None
    for case in cases:
        vector = index.embedder.encode([case["query"]])[0]
        constraints = Filters(**case["filters"])
        relevant = set(case["relevant_ids"])
        assert all(constraints.matches(documents[doc_id]) for doc_id in relevant)
        for k in KS:
            plain = index.rank(vector, k)
            pre = index.rank(vector, k, constraints)
            post = index.rank(vector, k, constraints, strategy="post")
            rankings = {"unfiltered": plain, "pre": pre, "post": post}
            for strategy, hits in rankings.items():
                rows.append({
                    "id": case["id"], "query": case["query"], "k": k, "strategy": strategy,
                    "filters": json.dumps(case["filters"], sort_keys=True),
                    "relevant_ids": " ".join(case["relevant_ids"]),
                    **measure(hits, relevant, k),
                })
            if comparison is None and case["filters"] and len(post) < len(pre) == k:
                comparison = {
                    "query": case["query"], "k": k, "filters": case["filters"],
                    "unfiltered_ids": [hit.document.id for hit in plain],
                    "pre_ids": [hit.document.id for hit in pre],
                    "post_ids": [hit.document.id for hit in post],
                }
        before = index.rank(vector, 5, constraints)
        after = index.rank(vector, 5, constraints, threshold=threshold)
        threshold_rows.append({
            "id": case["id"], "query": case["query"], "answerable": bool(relevant),
            "top_score": float(before[0].score) if before else None,
            "returned_before": len(before), "returned_after": len(after),
            "relevant_before": sum(hit.document.id in relevant for hit in before),
            "relevant_after": sum(hit.document.id in relevant for hit in after),
        })
    assert comparison is not None, "A query should demonstrate a post-filtering shortfall."

    summary_rows = []
    for scope, subset in [("all_answerable", answerable), ("filter_required", filtered)]:
        ids = {case["id"] for case in subset}
        for k in KS:
            for strategy in ("unfiltered", "pre", "post"):
                matching = [
                    row for row in rows
                    if row["id"] in ids and row["k"] == k and row["strategy"] == strategy
                ]
                summary_rows.append({
                    "scope": scope, "queries": len(matching), "k": k, "strategy": strategy,
                    **{metric: mean(row[metric] for row in matching) for metric in METRICS},
                })

    access = check_access(index)
    negatives = [row for row in threshold_rows if not row["answerable"]]
    positives = [row for row in threshold_rows if row["answerable"]]
    summary = {
        "model": index.embedder.weight_name,
        "corpus_documents": len(index.documents),
        "open_documents": len(index.open_documents),
        "total_queries": len(cases),
        "answerable_queries": len(positives),
        "filter_queries": len(filtered),
        "no_answer_queries": len(negatives),
        "metrics": summary_rows,
        "comparison": comparison,
        "threshold": {
            "cutoff": threshold,
            "calibration_accuracy": calibration_accuracy,
            "calibration": calibration,
            "declined_before": sum(row["returned_before"] == 0 for row in negatives),
            "declined_after": sum(row["returned_after"] == 0 for row in negatives),
            "queries_with_relevant_hit_before": sum(row["relevant_before"] > 0 for row in positives),
            "queries_with_relevant_hit_after": sum(row["relevant_after"] > 0 for row in positives),
            "no_answer_examples": negatives,
        },
        "access": access,
    }
    write_csv(directory / "metrics.csv", summary_rows)
    write_csv(directory / "results_by_query.csv", rows)
    write_csv(directory / "threshold.csv", threshold_rows)
    (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"Evaluated {len(cases)} queries over {len(index.documents)} records.")
    print(f"Post-filtering example: top {comparison['k']} fell to {len(comparison['post_ids'])} result(s).")
    print(f"Score cutoff: {threshold:.4f}. No-match checks passed: {summary['threshold']['declined_after']}/{len(negatives)}.")
    print(f"Access-control checks passed: {access['student_checks']}.")
    print(f"Results saved in {directory}")


if __name__ == "__main__":
    main()
