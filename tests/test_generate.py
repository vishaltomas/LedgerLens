import pytest

from rag.generate import Generate

# Chunks shaped like Retrieval.retrieve() returns them
CHUNKS = [
    {"id": 11, "company": "3M", "doc_name": "3M_2018_10K", "page_index": 58, "page_end": 59,
     "content": "Purchases of property, plant and equipment (PP&E) (1,577)\n"},
    {"id": 12, "company": "3M", "doc_name": "3M_2018_10K", "page_index": 6, "page_end": 6,
     "content": "  Business overview  "},
]


@pytest.mark.parametrize(
    ("chunk", "expected"),
    [
        ({"page_index": 59, "page_end": 60}, "pages 60-61"),  # spans two pages
        ({"page_index": 59, "page_end": 59}, "page 60"),      # one page
        ({"page_index": 59}, "page 60"),                      # no page_end: falls back to start
    ],
)
def test_page_label_is_one_based_page_or_range(chunk, expected):
    assert Generate.page_label(chunk) == expected


# ---------- build_context: what the LLM is shown ----------

def test_build_context_numbers_sources_from_one_with_pages():
    context = Generate.build_context(CHUNKS)
    assert context.startswith("[1] 3M | 3M_2018_10K | pages 59-60\n")
    assert "\n\n[2] 3M | 3M_2018_10K | page 7\nBusiness overview" in context

def test_build_context_of_no_chunks_is_empty():
    assert Generate.build_context([]) == ""


# ---------- extract_citations: mapping [n] in the answer back to chunks ----------

def test_citation_maps_marker_to_chunk_and_pages():
    cited = Generate.extract_citations("Capex was $1,577 million [1].", CHUNKS)
    assert cited == [
        {"source": 1, "chunk_id": 11, "doc_name": "3M_2018_10K",
         "page_index": 58, "page_end": 59, "pages": "pages 59-60"}
    ]


def test_repeated_marker_is_cited_once_in_first_cited_order():
    cited = Generate.extract_citations("A [2]. B [1]. C [2] and [1].", CHUNKS)
    assert [c["source"] for c in cited] == [2, 1]


@pytest.mark.parametrize(
    "answer",
    [
        "I don't know based on the provided filings.",  # no markers
        "See [0] and [3].",                              # outside 1..len(chunks)
        "Revenue grew [a] in [1a] and (1).",             # not of the form [n]
    ],
)
def test_answers_without_valid_markers_cite_nothing(answer):
    assert Generate.extract_citations(answer, CHUNKS) == []
