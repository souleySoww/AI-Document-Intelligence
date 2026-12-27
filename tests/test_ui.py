from types import SimpleNamespace

from docintel.ui import FilteredStore, highlight


def test_highlight_marks_words_and_escapes_html():
    result = highlight("<b>Robots</b> walk", "How do robots move?")

    assert result == "&lt;b&gt;<mark>Robots</mark>&lt;/b&gt; walk"


def test_filtered_store_keeps_selected_documents():
    results = [{"arxiv_id": "a"}, {"arxiv_id": "b"}]
    store = SimpleNamespace(
        index=SimpleNamespace(ntotal=2), search=lambda query, k: results[:k]
    )

    assert FilteredStore(store, ["b"]).search("q", k=1) == [{"arxiv_id": "b"}]