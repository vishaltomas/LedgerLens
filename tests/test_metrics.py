import pytest

from eval.run_eval import Metrics

GOLD = {("3M_2018_10K", 59)}

def test_chunk_spanning_the_gold_page_is_a_hit():
    retrieved = [("3M_2018_10K", 58, 59)]
    assert Metrics.page_hit(GOLD, retrieved)
    assert not Metrics.start_page_hit(GOLD, retrieved)

def test_same_page_in_another_filing_is_not_a_hit():
    retrieved = [("3M_2022_10K", 59, 59)]
    assert not Metrics.doc_hit(GOLD, retrieved)
    assert not Metrics.page_hit(GOLD, retrieved)

@pytest.mark.parametrize(
    ("retrieved", "expected"),
    [
        ([("A", 9, 11)], 0.5),                 # covers 10, not 20
        ([("A", 9, 11), ("A", 20, 20)], 1.0),  # covers both
        ([("A", 9, 11), ("A", 10, 10)], 0.5),  # two chunks on page 10 still count once
        ([], 0.0),                             # nothing retrieved
    ]
)
def test_page_fraction(retrieved, expected):
    assert Metrics.page_fraction({('A', 10), ('A', 20)}, retrieved) == expected