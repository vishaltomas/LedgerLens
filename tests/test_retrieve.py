import bm25s
import pytest
from Stemmer import Stemmer

from rag.retrieve import Retrieval

DB = Retrieval.rank_index["db_cosine"]
BM25 = Retrieval.rank_index["bm25"]


@pytest.fixture
def retrieval():
    # __new__ skips __init__, so no database connection, embedding model or BM25 index
    return Retrieval.__new__(Retrieval)


def ranks(**chunks):
    """ranks(c1=(1, 0), c2=(0, 1)) -> {"c1": [1, 0], ...} as [vector rank, BM25 rank]"""
    rank = Retrieval._new_rank()
    for chunk_id, (vector_rank, bm25_rank) in chunks.items():
        rank[chunk_id][DB] = vector_rank
        rank[chunk_id][BM25] = bm25_rank
    return rank


# ---------- reciprocal_rank_fusion ----------

def test_new_rank_starts_every_chunk_unranked():
    rank = Retrieval._new_rank()
    assert rank["any chunk"] == [0, 0]


def test_chunk_found_by_both_searches_beats_one_ranked_first_by_only_one(retrieval):
    # 3rd in both lists: 2/63 ≈ 0.032, more than 1st in one list only: 1/61 ≈ 0.016
    rank = ranks(both=(3, 3), vector_only=(1, 0), bm25_only=(0, 1))
    fused = retrieval.reciprocal_rank_fusion(rank, top_k=3)
    assert fused[0][0] == "both"
    # vector_only and bm25_only tie, so only their set is checked, not their order
    assert {chunk for chunk, _ in fused[1:]} == {"vector_only", "bm25_only"}


def test_rrf_score_is_sum_of_one_over_k_plus_rank(retrieval):
    fused = dict(retrieval.reciprocal_rank_fusion(ranks(c=(1, 2)), top_k=1))
    assert fused["c"] == pytest.approx(1 / (60 + 1) + 1 / (60 + 2))


def test_unranked_search_adds_nothing(retrieval):
    # rank 0 means "not returned"; counting it as 1/(60+0) would make it beat rank 1
    fused = dict(retrieval.reciprocal_rank_fusion(ranks(only_vector=(1, 0)), top_k=1))
    assert fused["only_vector"] == pytest.approx(1 / 61)


def test_results_are_best_first_and_cut_to_top_k(retrieval):
    rank = ranks(a=(5, 0), b=(1, 1), c=(2, 0), d=(0, 9))
    fused = retrieval.reciprocal_rank_fusion(rank, top_k=2)
    assert [chunk for chunk, _ in fused] == ["b", "c"]
    scores = [score for _, score in fused]
    assert scores == sorted(scores, reverse=True)


def test_no_candidates_gives_no_results(retrieval):
    assert retrieval.reciprocal_rank_fusion(Retrieval._new_rank(), top_k=5) == []


# ---------- fetch_bm25, on a tiny in-memory index ----------

@pytest.fixture
def bm25_retrieval(retrieval):
    corpus = {
        101: "3M 10k 2018 FY2018 capital expenditures purchases of property plant equipment",
        102: "Amcor 10k 2020 FY2020 trade receivables net",
        103: "Adobe 10k 2017 FY2017 total revenue subscription",
    }
    retrieval.stemmer = Stemmer("english")
    retrieval.bm25_ids = list(corpus)
    retrieval.bm25_retiever = bm25s.BM25()
    retrieval.bm25_retiever.index(
        bm25s.tokenize(list(corpus.values()), stopwords="en", stemmer=retrieval.stemmer,
                       show_progress=False),
        show_progress=False,
    )
    retrieval.bm25_top_k = 2
    return retrieval


def test_bm25_records_one_based_ranks_for_matching_chunks(bm25_retrieval):
    rank = Retrieval._new_rank()
    bm25_retrieval.fetch_bm25("What were Amcor's trade receivables?", rank)
    assert rank[102][BM25] == 1        # best match ranked 1, not 0
    assert all(r[DB] == 0 for r in rank.values())  # vector slot untouched


def test_bm25_returns_at_most_top_k_chunks(bm25_retrieval):
    rank = Retrieval._new_rank()
    bm25_retrieval.fetch_bm25("10k revenue receivables capital", rank)
    assert len(rank) == 2
    assert sorted(r[BM25] for r in rank.values()) == [1, 2]
