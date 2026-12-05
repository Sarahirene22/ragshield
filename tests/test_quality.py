import pymupdf

from ragshield.ingest.pipeline import ingest_file
from ragshield.ingest.quality import low_quality_reason
from ragshield.ingest.store import Store

TOC = ("Description . . . . . . . . . . . . . . . . . . . . . . . . . . . . 3 "
       "Types of Prompt Injection . . . . . . . . . . . . . . . . . . . . . . 4 "
       "Prevention . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 5")
REFS = ("[327] A. Author, B. Writer. Some title, 2023. URL: https://example.org/a.pdf, "
        "doi:10.1000/xyz. [328] C. Person. Another title. arxiv.org/abs/2312.00001. "
        "URL: https://example.org/b")
GOOD = ("In a data poisoning attack, an adversary controls a subset of the training "
        "data by inserting or modifying training samples [40].")


def test_toc_is_noise():
    assert low_quality_reason(TOC) == "table of contents"


def test_references_are_noise():
    assert low_quality_reason(REFS) == "reference list"


def test_real_content_is_kept():
    assert low_quality_reason(GOOD) is None
    # a few citation marks or one URL inside real prose must NOT trigger the filter
    prose = GOOD + " See https://example.org for details [41][42]."
    assert low_quality_reason(prose) is None


def test_mostly_numbers_is_noise():
    assert low_quality_reason("1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21") \
        == "mostly symbols/numbers"


def _pdf(tmp_path, texts):
    p = tmp_path / "t.pdf"
    d = pymupdf.open()
    for t in texts:
        page = d.new_page()
        page.insert_textbox(pymupdf.Rect(40, 40, 560, 800), t, fontsize=9)
    d.save(p)
    d.close()
    return p


def test_pipeline_drops_noise_and_reports_it(tmp_path):
    store = Store(":memory:")
    r = ingest_file(_pdf(tmp_path, [GOOD, REFS]), store)
    assert r.status == "added"
    assert "dropped" in r.message
    texts = [c.text for c in store.get_chunks()]
    assert any("data poisoning" in t for t in texts)
    assert not any("doi:" in t for t in texts)


def test_pipeline_keep_noise_flag(tmp_path):
    store = Store(":memory:")
    r = ingest_file(_pdf(tmp_path, [GOOD, REFS]), store, filter_noise=False)
    assert any("doi:" in c.text for c in store.get_chunks())


def test_all_noise_file_is_reported_empty(tmp_path):
    store = Store(":memory:")
    r = ingest_file(_pdf(tmp_path, [REFS]), store)
    assert r.status == "empty" and "dropped" in r.message
    assert store.count_chunks() == 0
