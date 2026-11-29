from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

EVAL_FILE_PATH = Path(Path(__file__).resolve().parent.parent, 'data/financebench.parquet')
RESULTS_DIR = Path(Path(__file__).resolve().parent, "results")
APP_URL = "http://localhost:8000"
ASK_TIMEOUT_S = 300 
METRIC_COLUMNS = ["doc_hit", "page_hit", "page_fraction", "near_hit"]

class Metrics:

    @staticmethod
    def doc_hit(golden_ans: set[tuple[str, int]], retrieved_ans: list[tuple[str, int]]) -> bool:
        """The right filing is among the retrieved chunks"""
        golden_docs = {doc for doc, _ in golden_ans}
        return any(doc in golden_docs for doc, _ in retrieved_ans)

    @staticmethod
    def page_hit(golden_ans: set[tuple[str, int]], retrieved_ans: list[tuple[str, int]]) -> bool:
        return any(pair in golden_ans for pair in retrieved_ans)

    @staticmethod
    def page_fraction(
        golden_ans: set[tuple[str, int]], retrieved_ans: list[tuple[str, int]]
    ) -> float:
        """recall@k (fraction): share of the gold pages that were retrieved"""
        if not golden_ans:
            return 0.0
        return len(golden_ans & set(retrieved_ans)) / len(golden_ans)

    @staticmethod
    def near_hit(
        golden_ans: set[tuple[str, int]], retrieved_ans: list[tuple[str, int]], window: int = 1
    ) -> bool:
        """A gold page or a neighbour within `window` pages, in the same doc, was retrieved"""
        return any(
            doc == gold_doc and abs(page - gold_page) <= window
            for doc, page in retrieved_ans
            for gold_doc, gold_page in golden_ans
        )

    @staticmethod
    def score(golden_ans: set[tuple[str, int]], retrieved_ans: list[tuple[str, int]]) -> dict:
        """All metrics for one question"""
        return {
            "doc_hit": Metrics.doc_hit(golden_ans, retrieved_ans),
            "page_hit": Metrics.page_hit(golden_ans, retrieved_ans),
            "page_fraction": Metrics.page_fraction(golden_ans, retrieved_ans),
            "near_hit": Metrics.near_hit(golden_ans, retrieved_ans),
        }


def summarize(
    results: pd.DataFrame, total_questions: int, prefix: str = "retrieval"
) -> pd.DataFrame:
    """
    Average every metric overall and per FinanceBench question type, print it,
    and save the per-question rows and the summary as CSVs in eval/results/.
    `results` has one row per question: financebench_id, question_type and METRIC_COLUMNS.
    `prefix` starts the file names, so runs of different modes are easy to tell apart.
    """
    overall = results[METRIC_COLUMNS].mean().to_frame("all").T
    by_type = results.groupby("question_type")[METRIC_COLUMNS].mean()
    summary = pd.concat([overall, by_type])
    # number of questions behind each row, so small groups aren't over-read
    summary.insert(0, "n", [len(results), *results.groupby("question_type").size()])

    failed = int(results["failed"].sum()) if "failed" in results else 0
    print(
        f"\nScored {len(results)} of {total_questions} questions "
        f"({failed} failed, counted as misses)"
    )
    print((summary[METRIC_COLUMNS] * 100).round(1).astype(str).add("%").assign(n=summary["n"]))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results.to_csv(RESULTS_DIR / f"{prefix}_{stamp}_questions.csv", index=False)
    summary.to_csv(RESULTS_DIR / f"{prefix}_{stamp}_summary.csv", index_label="group")
    print(f"Saved to {RESULTS_DIR}/{prefix}_{stamp}_*.csv")
    return summary


def run_eval():
    """
    Run the evaluation
    """
    # post url
    APP_ASK_URL = APP_URL + "/ask"
    eval_df = pd.read_parquet(EVAL_FILE_PATH)
    # check whether server is healthy
    res = requests.get(APP_URL + "/health", timeout=10)
    res.raise_for_status()
    # get the questions with docname and id
    test_res = []
    for i, (_, row) in enumerate(eval_df.iterrows(), start=1):
        # every evidence page of the question, as (doc_name, page_index); both 0-based
        golden_citation = {(e["doc_name"], e["evidence_page_num"]) for e in row["evidence"]}
        # send a request based on the question
        retrieved_pages = []
        try:
            res = requests.post(
                APP_ASK_URL, json={"question": row["question"]}, timeout=ASK_TIMEOUT_S
            )
            res.raise_for_status()
            data = res.json()
            retrieved_pages = [(page["doc_name"], page["page_index"]) for page in data["retrieved"]]
        except requests.RequestException as e:
            # a failed question still counts, as a miss, so recall isn't inflated
            print(f"[{i}/{len(eval_df)}] {row['financebench_id']} failed: {e}")

        test_res.append({
            "financebench_id": row["financebench_id"],
            "question_type": row["question_type"],
            "failed": not retrieved_pages,
            **Metrics.score(golden_ans=golden_citation, retrieved_ans=retrieved_pages),
        })
        if i % 10 == 0:
            print(f"[{i}/{len(eval_df)}] done")

    # summary
    return summarize(pd.DataFrame(test_res), total_questions=len(eval_df))


def run_eval_retrieval(top_k: int = 5):
    """
    Run the evaluation on retrieval only: calls Retrieval().retrieve() directly, with no API
    server and no LLM, so recall@k for all questions takes about a minute and Ollama uses
    no memory. Needs Postgres running. Use run_eval() to evaluate full /ask answers.
    """
    # imported here so the API mode doesn't load PyTorch and the embedding model
    import time

    from rag.retrieve import Retrieval

    eval_df = pd.read_parquet(EVAL_FILE_PATH)
    retrieval = Retrieval()  # loads bge and builds the BM25 index once (~10 s)
    test_res = []
    for i, (_, row) in enumerate(eval_df.iterrows(), start=1):
        # every evidence page of the question, as (doc_name, page_index); both 0-based
        golden_citation = {(e["doc_name"], e["evidence_page_num"]) for e in row["evidence"]}
        retrieved_pages = []
        start = time.perf_counter()
        try:
            chunks = retrieval.retrieve(row["question"], top_k=top_k)
            retrieved_pages = [(c["doc_name"], c["page_index"]) for c in chunks]
        except Exception as e:
            # a failed question still counts, as a miss, so recall isn't inflated
            print(f"[{i}/{len(eval_df)}] {row['financebench_id']} failed: {e}")

        test_res.append({
            "financebench_id": row["financebench_id"],
            "question_type": row["question_type"],
            "failed": not retrieved_pages,
            "latency_s": round(time.perf_counter() - start, 3),
            "retrieved": retrieved_pages,  # kept so misses can be inspected in the CSV
            **Metrics.score(golden_ans=golden_citation, retrieved_ans=retrieved_pages),
        })
        if i % 25 == 0:
            print(f"[{i}/{len(eval_df)}] done")

    retrieval.conn.close()
    return summarize(
        pd.DataFrame(test_res), total_questions=len(eval_df), prefix=f"retrieval_top{top_k}"
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate LedgerLens on FinanceBench")
    parser.add_argument(
        "--mode",
        choices=["retrieval", "api"],
        default="retrieval",
        help="retrieval: recall@k by calling Retrieval directly (fast, no LLM); "
        "api: send every question to the running /ask server (includes the LLM)",
    )
    parser.add_argument("--top-k", type=int, default=5, help="chunks per question (retrieval mode)")
    args = parser.parse_args()

    if args.mode == "retrieval":
        run_eval_retrieval(top_k=args.top_k)
    else:
        run_eval()


