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

        def embed_document_batches(self, texts):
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
