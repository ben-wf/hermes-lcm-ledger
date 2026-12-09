from contextlib import closing
import sqlite3
import threading


from hermes_lcm import embedding_follow as follow
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryDAG, SummaryNode
from hermes_lcm.embedding_provider import EmbeddedDocumentBatch, PassageVector
from hermes_lcm.store import MessageStore
from hermes_lcm.vector_store import VectorStore


def test_new_text_is_resumable_and_local(tmp_path, monkeypatch):
    path = tmp_path / "ledger.db"
    config = LCMConfig(embeddings_enabled=True, embedding_auto_index=True,
                       embedding_provider="local-e5", embedding_model="intfloat/multilingual-e5-small")
    stop = threading.Event()
    calls = []

    class Provider:
        provider_id = "local-e5"
        model_id = config.embedding_model

        def embed_follow_batches(self, texts):
            for i, text in enumerate(texts):
                if text == "interrupt here" and calls.count(text) == 0:
                    calls.append(text)
                    raise RuntimeError("interrupt")
                calls.append(text)
                v = PassageVector([1, 0], [(0, len(text), [1, 0])])
                yield EmbeddedDocumentBatch((i,), (v,))

    monkeypatch.setattr(follow, "resolve_provider", lambda *a, **k: Provider())
    with closing(MessageStore(path)) as messages, closing(SummaryDAG(path)) as dag:
        with closing(VectorStore(path)) as vectors:
            for task in ("summary", "chunk"):
                vectors.register_profile(config.embedding_model, "local-e5", 2, task=task)
        messages.append("old", {"role": "user", "content": "historical"})
        dag.add_node(SummaryNode(session_id="old", summary="old summary"))
        follow.enroll(path)
        for role, content in [("user", "yes"), ("assistant", "ok"), ("tool", "interrupt here"),
                              ("system", "session instruction"), ("assistant", "")]:
            messages.append("new", dict(role=role, content=content))
        dag.add_node(SummaryNode(session_id="new", summary="new summary"))
        follow.follow_once(path, config, stop)
        follow.enroll(path)
        follow.follow_once(path, config, stop)
        assert calls == ["new summary", "yes", "ok", "interrupt here", "interrupt here", "session instruction"]
        follow.follow_once(path, config, stop)
        assert len(calls) == 6
        with closing(sqlite3.connect(path)) as db:
            assert db.execute("SELECT COUNT(*) FROM lcm_chunk_meta").fetchone()[0] == 4
            assert db.execute("SELECT COUNT(*) FROM lcm_e5_passages").fetchone()[0] == 1
        config.embedding_provider = "voyage"
        messages.append("new", {"role": "user", "content": "local only"})
        follow.follow_once(path, config, stop)
        assert len(calls) == 6


def test_local_follow_reuses_load_and_resumes_partial_responses(monkeypatch):
    from hermes_lcm.embedding_provider import LocalE5Provider

    p = LocalE5Provider("intfloat/multilingual-e5-small", 120)
    requests = []

    def request(texts, kind, timeout, *, slice_seconds):
        requests.append(list(texts))
        assert kind == "document" and slice_seconds == 3 and timeout == 120
        # Simulate the worker yielding early to other callers.
        return [{"mean": [1], "spans": [(0, len(t), [1])]} for t in texts[:3]]

    monkeypatch.setattr(p, "_request", request)
    texts = list(map(str, range(20))) + ["L" * 32769, "last"]
    batches = list(p.embed_follow_batches(texts))
    assert len(requests[0]) == 16
    assert [i for b in batches for i in b.indexes] == list(range(len(texts)))
    assert [v.spans[0][1] for b in batches for v in b.vectors] == list(map(len, texts))
    assert requests[-2:] == [[texts[-2]], ["last"]]
    assert list(p.embed_follow_batches([])) == []


def test_local_follow_rejects_invalid_worker_progress(monkeypatch):
    import pytest
    from hermes_lcm.embedding_provider import LocalE5Provider, EmbeddingProviderError

    p = LocalE5Provider("intfloat/multilingual-e5-small", 120)
    for response in [[], [{}, {}], None]:
        monkeypatch.setattr(p, "_request", lambda *a, **k: response)
        with pytest.raises(EmbeddingProviderError):
            list(p.embed_follow_batches(["one"]))


def test_worker_yields_between_texts_and_always_completes_first(monkeypatch):
    from hermes_lcm import local_e5_worker as worker

    clock = [4.]
    monkeypatch.setattr(worker.time, "monotonic", lambda: clock[0])
    job = dict(texts=["a", "b", "c"], slice_seconds=3., soft_timeout=90.)
    stream = worker._texts_for_request(job, requested_at=0.)
    assert next(stream) == "a"
    clock[0] += 2
    assert next(stream) == "b"
    clock[0] += 2
    assert list(stream) == []
    clock[0] = 100
    assert list(worker._texts_for_request(job, 0.)) == ["a"]
    assert list(worker._texts_for_request({"texts": job["texts"]}, 0.)) == job["texts"]
