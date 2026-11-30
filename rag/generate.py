import re
import time

from langchain_core.messages import convert_to_openai_messages
from langchain_core.prompts import ChatPromptTemplate

from config import settings
from rag.llm import LLM
from rag.prompts import PROMPT_ASSISTANT_ROLE, PROMPT_USER_TEMPLATE
from rag.retrieve import Retrieval

# Matches the [n] source markers the model is asked to put in its answer
CITATION_PATTERN = re.compile(r"\[(\d+)\]")


class Generate:
    """
    Retrieve chunks for a question, ask the LLM for a cited answer, and map the
    [n] markers in the answer back to documents and pages.
    """

    def __init__(
        self,
        retrieval: Retrieval | None = None,
        llm: LLM | None = None,
        top_k: int = settings.retrieval_top_k,
    ):
        self.retrieval = retrieval or Retrieval()
        self.llm = llm or LLM()
        self.top_k = top_k
        self.prompt = ChatPromptTemplate.from_messages(
            [("system", PROMPT_ASSISTANT_ROLE), ("user", PROMPT_USER_TEMPLATE)]
        )

    @staticmethod
    def page_label(chunk: dict) -> str:
        """
        1-based pages for people: "page 60", or "pages 59-60" when the chunk crosses a break
        """
        start = chunk["page_index"] + 1
        end = chunk.get("page_end", chunk["page_index"]) + 1
        return f"page {start}" if end == start else f"pages {start}-{end}"

    @staticmethod
    def build_context(chunks: list[dict]) -> str:
        """
        Number the chunks so the model can cite them, e.g.
        """
        blocks = []
        for n, chunk in enumerate(chunks, start=1):
            pages = Generate.page_label(chunk)
            header = f"[{n}] {chunk['company']} | {chunk['doc_name']} | {pages}"
            blocks.append(f"{header}\n{chunk['content'].strip()}")
        return "\n\n".join(blocks)

    def build_prompt(self, query: str, chunks: list[dict]) -> list[dict]:
        """
        Get the system and user messages and build the prompt
        """
        messages = self.prompt.format_messages(context=self.build_context(chunks), question=query)
        return convert_to_openai_messages(messages)

    @staticmethod
    def extract_citations(answer: str, chunks: list[dict]) -> list[dict]:
        """
        Sources the answer actually cites, in first-cited order.
        """
        cited = []
        for n in dict.fromkeys(int(m) for m in CITATION_PATTERN.findall(answer)):
            if 1 <= n <= len(chunks):
                chunk = chunks[n - 1]
                cited.append(
                    {
                        "source": n,
                        "chunk_id": chunk["id"],
                        "doc_name": chunk["doc_name"],
                        "page_index": chunk["page_index"],
                        "page_end": chunk.get("page_end", chunk["page_index"]),
                        "pages": Generate.page_label(chunk),
                    }
                )
        return cited

    def generate(self, query: str) -> dict:
        """
        Answer `query` from the filings: answer text, cited sources, retrieved chunks,
        token usage and latency per step.
        """
        start = time.perf_counter()
        chunks = self.retrieval.retrieve(query, top_k=self.top_k)
        retrieval_s = time.perf_counter() - start

        response = self.llm.chat(self.build_prompt(query, chunks))

        return {
            "answer": response["text"],
            "citations": self.extract_citations(response["text"], chunks),
            "retrieved": [
                {
                    "chunk_id": c["id"],
                    "doc_name": c["doc_name"],
                    "page_index": c["page_index"],
                    "page_end": c.get("page_end", c["page_index"]),
                }
                for c in chunks
            ],
            "usage": response["usage"],
            "latency_s": {
                "retrieval": round(retrieval_s, 3),
                "generation": response["latency_s"],
                "total": round(time.perf_counter() - start, 3),
            },
        }
