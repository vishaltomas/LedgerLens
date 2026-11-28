from collections import defaultdict

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
import bm25s
from Stemmer import Stemmer

from config import settings
from ingest.embed import Embed

class Retrieval:
    """
    Making of retrieval methods and queries to vector DB and returning valid
    chunks
    """
    rank_index = {
        "db_cosine": 0,
        "bm25": 1
    }
    rrf_k = 60  # RRF constant: dampens the gap between rank 1 and rank 2
    def __init__(self, dsn: str = settings.database_url, model_name: str = settings.embedding_model_name):
        self.conn = psycopg.connect(dsn, row_factory=dict_row)
        self.model_name = model_name
        self.embedding = Embed(model_name)
        # get configs
        self.bm25_top_k = settings.bm25_top_k
        self.db_cosine_top_k = settings.db_cosine_top_k
        register_vector(self.conn)
        # one stemmer for indexing and queries, so both stem words the same way
        self.stemmer = Stemmer("english")
        # register BM25s index and chunk ids
        self.bm25_ids, self.bm25_retiever = self.__bm25_search()
        # To rank documents: chunk_id -> [rank in each search], 0 = not returned by that search
        self.rank = self._new_rank()

    @staticmethod
    def _new_rank() -> defaultdict:
        return defaultdict(lambda: [0] * len(Retrieval.rank_index))

    def embed_txt(self, text: str):
        """
        Embedding of the text
        """
        return self.embedding.embed_query(text)

    def __bm25_search(self):
        """
        Registering BM25 retriever index
        """

        def metadata_prefix(row: dict) -> str:
            """
            Searchable metadata for a chunk, e.g. "3M 10k 2018 FY2018" or "Amcor 10q 2023 FY2023 Q2".
            Both "2018" and "FY2018" are included because the tokenizer keeps "FY2018" as one word.
            """
            parts = [row["company"], row["doc_type"], str(row["fiscal_year"])]
            parts.append(f"FY{row['fiscal_year']}")
            if row["fiscal_quarter"]:
                parts.append(f"Q{row['fiscal_quarter']}")
            return " ".join(parts)

        rows = self.conn.execute(
            """
            SELECT c.id, d.company, d.doc_type, d.fiscal_year, d.fiscal_quarter, c.content
            FROM chunks c
            JOIN documents d ON d.doc_name = c.doc_name
            ORDER BY c.id
            """
        ).fetchall()
        ids = [r["id"] for r in rows]
        corpus = [f"{metadata_prefix(r)}\n{r['content']}" for r in rows]
        retriever = bm25s.BM25()
        retriever.index(bm25s.tokenize(corpus, stopwords="en", stemmer=self.stemmer))
        return ids, retriever

    # Methods for combining score
    def reciprocal_rank_fusion(self, top_k: int) -> list[tuple[int, float]]:
        """
        Return the top (chunk_id, rrf_score) pairs, best first.
        A search that didn't return a chunk (rank 0) adds nothing to its score.
        """
        scores = {
            chunk: sum(1 / (Retrieval.rrf_k + r) for r in ranks if r > 0)
            for chunk, ranks in self.rank.items()
        }
        rrf = sorted(scores.items(), key=lambda _, v: v, reverse=True)
        return rrf[:top_k]

    def fetch_db_cosine(self, query_vector):
        """
        Fetch the top k chunks from the vector DB based on cosine similarity
        """
        rows = self.conn.execute("""SELECT chunk_id, embedding <=> %(q)s AS distance
                    FROM embeddings
                    WHERE model_name = %(model)s
                    ORDER BY embedding <=> %(q)s
                    LIMIT %(k)s;""", {"q":query_vector, "model": self.model_name, "k": self.db_cosine_top_k})\
                    .fetchall()
        for rank, row in enumerate(rows):
            self.rank[row["chunk_id"]][Retrieval.rank_index["db_cosine"]] = rank + 1

    def fetch_bm25(self, query: str):
        """
        fetch top results from bm25 search and record each chunk's rank
        """
        tokens = bm25s.tokenize(query, stopwords="en", stemmer=self.stemmer, show_progress=False)
        hits, _ = self.bm25_retiever.retrieve(tokens, k=self.bm25_top_k, show_progress=False)
        chunks = [self.bm25_ids[i] for i in hits[0]]
        for rank, id in enumerate(chunks):
            self.rank[id][Retrieval.rank_index["bm25"]] = rank + 1

    def fetch_db_refined_chunks(self, chunk_ids: list[int]):
        rows = self.conn.execute("""
            SELECT c.id, c.doc_name, d.company, d.fiscal_year, c.page_index, c.content
            FROM chunks c   
            JOIN documents d ON d.doc_name = c.doc_name
            WHERE c.id = ANY(%(ids)s);
            """, {"ids": chunk_ids}).fetchall()
        return rows

    def retrieve(self, prompt: str, top_k: int = 5) -> list[dict]:
        """
        Main function call to retrieve the chunks
        Returns the top_k chunks, best first, each with its rrf_score.
        """
        self.rank = self._new_rank()  # fresh ranks for every question
        # Methods to refine the ranks of relevant chunks
        self.fetch_db_cosine(self.embed_txt(prompt))
        self.fetch_bm25(prompt)
        # Fusing all the ranks of chunk using RRF
        fused = self.reciprocal_rank_fusion(top_k)
        rows = {r["id"]: r for r in self.fetch_db_refined_chunks([cid for cid, _ in fused])}
        return [{**rows[cid], "rrf_score": score} for cid, score in fused]

