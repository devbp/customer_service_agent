"""The knowledge base search's relevance cut-off (offline: fake vector store and re-ranker)."""

from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

import customer_support_agent.chroma_knowledge_base as kb_module


def make_kb(scores, min_score=0.5):
    """A knowledge base whose vector search returns one candidate per score, and whose
    re-ranker gives these scores (None = re-ranking failed)."""
    real = getattr(kb_module, "RealChromaFAQKnowledgeBase", kb_module.ChromaFAQKnowledgeBase)
    kb = real.__new__(real)
    docs = [Document(f"passage {i}") for i in range(len(scores))]
    kb.store = SimpleNamespace(similarity_search=lambda query, k: docs[:k])
    kb.reranker = SimpleNamespace(rerank=lambda query, candidates: sorted(
        zip(candidates, scores), key=lambda pair: -1 if pair[1] is None else pair[1], reverse=True))
    kb.mode, kb.fetch_k, kb.min_rerank_score = "online", len(scores), min_score
    kb._reload_if_changed = lambda: None
    return kb


def texts(docs):
    return [d.page_content for d in docs]


def test_low_scoring_passages_are_dropped():
    found = make_kb([0.1, 1.0, 0.0, 0.7, 0.4]).search("q", k=4)
    assert texts(found) == ["passage 1", "passage 3"]
    assert [d.metadata["rerank_score"] for d in found] == [1.0, 0.7]


def test_at_most_k_passages():
    assert len(make_kb([0.9] * 8).search("q", k=4)) == 4


def test_nothing_relevant_returns_nothing():
    """The agent then says it has no answer instead of answering from filler."""
    assert make_kb([0.1, 0.0, 0.2]).search("q", k=4) == []


def test_the_threshold_itself_passes():
    assert texts(make_kb([0.5, 0.49]).search("q", k=4)) == ["passage 0"]


def test_no_cut_off_when_re_ranking_failed():
    found = make_kb([None, None, None, None, None]).search("q", k=4)
    assert texts(found) == ["passage 0", "passage 1", "passage 2", "passage 3"]


def test_no_cut_off_without_a_threshold():
    assert len(make_kb([0.0, 0.0, 0.0], min_score=None).search("q", k=4)) == 3


def test_modes_thresholds():
    assert kb_module.MODES["online"]["min_rerank_score"] == pytest.approx(0.5)
    assert kb_module.MODES["local"].get("min_rerank_score") is None


def test_online_reranker_uses_fallback_models_and_reports_failure(monkeypatch):
    from customer_support_agent.models import rerankers

    class Broken:
        def invoke(self, *args, **kwargs):
            raise RuntimeError("403 blocked")

    reranker = rerankers.LLMReranker("openrouter:some/model")
    reranker._model = Broken()
    docs = [Document("a"), Document("b")]
    assert reranker.rerank("q", docs) == [(docs[0], None), (docs[1], None)]

    built = []
    monkeypatch.setattr(rerankers, "FALLBACK_MODELS", ["openrouter:fallback/one", "openrouter:some/model"])
    import langchain.chat_models as chat_models

    class FakeModel:
        def __init__(self, name):
            self.name = name

        def with_structured_output(self, schema):
            built.append(self.name)
            return SimpleNamespace(
                with_fallbacks=lambda rest: SimpleNamespace(
                    with_config=lambda tags: ("chain", self.name, len(rest), tags)
                )
            )

    monkeypatch.setattr(chat_models, "init_chat_model", FakeModel)
    # the model and one fallback (duplicates dropped), tagged so their cost counts as search
    assert rerankers.LLMReranker("openrouter:some/model")._load() == ("chain", "openrouter:some/model", 1, ["kb_search"])
    assert built == ["openrouter:some/model", "openrouter:fallback/one"]  # no duplicates


def test_later_chunks_of_a_long_page_repeat_its_opening(tmp_path):
    import json

    header = "Country Delivery Time Shipping costs - order value 0€-200€ Shipping costs - order value over 200€"
    rows = "\n".join(f"Country{i}\n{i} - {i + 2} working days\n{i}.99 €\n{i - 1}.99 €" for i in range(2, 120))
    page = {"url": "https://x.example/rates", "title": "Delivery Rates", "text": f"Delivery Rates\n{header}\n{rows}"}
    path = tmp_path / "site.json"
    path.write_text(json.dumps({"site": "x.example", "start_url": page["url"], "pages": [page]}), encoding="utf-8")

    chunks = kb_module.load_website_chunks(path)
    assert len(chunks) > 2
    for chunk in chunks:
        assert chunk.page_content.startswith("Delivery Rates\n\n")
        assert header in chunk.page_content  # every chunk says what the columns mean
    assert "[...]" not in chunks[0].page_content  # the first chunk already starts with it


def test_page_lead_keeps_whole_lines():
    assert kb_module.page_lead("first line\nsecond line\n" + "x" * 900, limit=30) == "first line second line"
    assert kb_module.page_lead("y" * 900, limit=30) == "y" * 60  # one very long line: shortened
