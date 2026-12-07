"""
- Running the pipeline on testing questions

- Usage:
    python batch_eval.py
    python batch_eval.py --questions test_questions.json --k 5 --use-mission-filter
"""


import argparse
import json
import os
import sys

import pandas as pd

import rag_client
import llm_client
import ragas_evaluator


def load_questions(path: str):
    """Load and validate the test set: a list of objects with at least 'question'."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        sys.exit(f"Could not load {path}: {e}")
    if not isinstance(data, list) or not all(isinstance(q, dict) and q.get("question") for q in data):
        sys.exit(f"{path} must be a JSON list of objects, each with a 'question' field")
    return data


def main():
    parser = argparse.ArgumentParser(description="Batch RAGAS evaluation for the NASA RAG chat")
    parser.add_argument("--questions", default="test_questions.json")
    parser.add_argument("--chroma-dir", default="./chroma_db_openai")
    parser.add_argument("--collection-name", default="nasa_space_missions_text")
    parser.add_argument("--k", type=int, default=3, help="Chunks to retrieve per question")
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--use-mission-filter", action="store_true",
                        help="Restrict retrieval to each question's 'mission' field")
    parser.add_argument("--output", default="evaluation_results.csv")
    args = parser.parse_args()

    api_key = os.getenv("OPENAI_API_KEY_VOC")
    if not api_key:
        sys.exit("Set OPENAI_API_KEY_VOC")
    # os.environ["CHROMA_OPENAI_API_KEY"] = api_key  # used by Chroma to embed the questions

    questions = load_questions(args.questions)

    collection, ok, error = rag_client.initialize_rag_system(args.chroma_dir, args.collection_name)
    if not ok:
        sys.exit(f"Could not open the collection: {error}")

    rows = []
    for item in questions:
        q = item["question"]
        print(f"\n[{item.get('id', '?')}] ({item.get('category', '-')}) {q}")

        mission = item.get("mission") if args.use_mission_filter else None
        results = rag_client.retrieve_documents(collection, q, args.k, mission)
        docs = results["documents"][0] if results and results.get("documents") else []
        metas = results["metadatas"][0] if results and results.get("metadatas") else []

        context = rag_client.format_context(docs, metas)
        answer = llm_client.generate_response(api_key, q, context, [], args.model)
        print("Answer:", answer[:200].replace("\n", " "), "...")

        scores = ragas_evaluator.evaluate_response_quality(
            q, answer, docs, reference=item.get("reference"), api_key=api_key)
        print("Scores:", scores)

        rows.append({"id": item.get("id"), "category": item.get("category"),
                     "question": q, "answer": answer, **scores})

    df = pd.DataFrame(rows)
    metric_cols = [c for c in df.columns
                   if c not in ("id", "category", "question", "answer", "error")]

    print("\n" + "=" * 70)
    print("PER-QUESTION RESULTS")
    print("=" * 70)
    print(df[["id", "category"] + metric_cols].round(3).to_string(index=False))

    print("\n" + "=" * 70)
    print("AGGREGATE (mean / min / max per metric)")
    print("=" * 70)
    if metric_cols:
        print(df[metric_cols].agg(["mean", "min", "max"]).round(3).to_string())
    else:
        print("No metric values were produced (see the errors above).")

    df.to_csv(args.output, index=False)
    print(f"\nSaved full results to {args.output}")


if __name__ == "__main__":
    main()
