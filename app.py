import argparse
from dataclasses import asdict
import json
from threading import Timer
import webbrowser

from flask import Flask, jsonify, render_template, request, Response

from search import Filters, ROOT, VectorIndex


DEFAULT_QUERY = "Earlier work on solar pumps for farms"
PORT = 8585
EXAMPLES = (
    ("Solar irrigation", {"q": DEFAULT_QUERY, "department": "Mechanical", "k": 3}),
    ("Rural water filters", {"q": "Low-cost water filtration for villages", "department": "Civil"}),
    ("No matching research", {"q": "How do tide gauges measure sea-level rise in the Arctic?", "threshold": "on"}),
)


def create_app():
    app = Flask(__name__)
    index = VectorIndex()
    summary_path = ROOT / "evaluation/summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else None
    options = {
        field: sorted({getattr(doc, field) for doc in index.open_documents})
        for field in ("department", "doc_type", "supervisor", "year")
    }

    def retrieve(params):
        query = params["q"].strip()
        if not query or len(query) > 400:
            raise ValueError("Enter a query between 1 and 400 characters.")
        try:
            k = int(params["k"])
            year_from = int(params["year_from"]) if params["year_from"] else None
            year_to = int(params["year_to"]) if params["year_to"] else None
        except ValueError as error:
            raise ValueError("Use whole numbers for the years and result limit.") from error
        if not 1 <= k <= 20:
            raise ValueError("Choose a result limit from 1 to 20.")
        if year_from is not None and year_to is not None and year_from > year_to:
            raise ValueError("The start year must be at or before the end year.")
        for field in ("department", "doc_type", "supervisor"):
            if params[field] and params[field] not in options[field]:
                raise ValueError(f"Unknown {field.replace('_', ' ')}.")
        if params["access"] not in {"", "open", "restricted"}:
            raise ValueError("Unknown access filter.")
        if params["threshold"] not in {"", "on"}:
            raise ValueError("The score cutoff must be on or off.")
        if params["threshold"] and summary is None:
            raise ValueError("Run evaluate.py to set a score cutoff.")
        filters = Filters(
            department=params["department"] or None,
            year_from=year_from, year_to=year_to,
            doc_type=params["doc_type"] or None,
            supervisor=params["supervisor"] or None,
            access=params["access"] or None,
        )
        cutoff = summary["threshold"]["cutoff"] if params["threshold"] else None
        return index.search(query, k, filters, strategy=params["strategy"], threshold=cutoff)

    def form_values(default_query=""):
        defaults = dict(
            q=default_query, k="5", department="", year_from="", year_to="",
            doc_type="", supervisor="", access="", strategy="pre", threshold="",
        )
        return {key: request.args.get(key, value) for key, value in defaults.items()}

    @app.get("/")
    def home():
        params = form_values(DEFAULT_QUERY)
        results = []
        error = None
        try:
            results = retrieve(params)
        except ValueError as exc:
            error = str(exc)
        return render_template(
            "index.html", page="search", params=params, options=options, examples=EXAMPLES,
            results=results, error=error, count=len(index.open_documents),
            cutoff=summary["threshold"]["cutoff"] if summary else None,
        ), 400 if error else 200

    @app.get("/evaluation")
    def evaluation():
        return render_template("evaluation.html", page="evaluation", summary=summary)

    @app.get("/api/search")
    def search_api():
        try:
            results = retrieve(form_values())
        except ValueError as error:
            return jsonify(error=str(error)), 400
        return jsonify(count=len(results), results=[
            {**asdict(hit.document), "score": hit.score} for hit in results
        ])

    @app.get("/health")
    def health():
        return Response("stonebridge-semantic-search", mimetype="text/plain")

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Start the Stonebridge research repository")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--open", action="store_true", help="Open the repository in a browser")
    args = parser.parse_args()
    app = create_app()
    if args.open:
        browser = Timer(0.7, webbrowser.open, (f"http://127.0.0.1:{args.port}/",))
        browser.daemon = True
        browser.start()
    app.run(host="127.0.0.1", port=args.port)
