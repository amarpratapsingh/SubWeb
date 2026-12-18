from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.db import Database
from app.embeddings import EmbeddingService, compose_video_text
from app.graph import build_search_graph
from app.main import create_app


def _make_settings(tmp_path: Path) -> Settings:
    data_dir = tmp_path / "data"
    return Settings(
        data_dir=data_dir,
        db_path=data_dir / "subweb.db",
        client_secrets_path=data_dir / "client_secrets.json",
        token_path=data_dir / "token.json",
    )


def test_reconcile_subscriptions_lifecycle(tmp_path: Path) -> None:
    db = Database(tmp_path / "test.db")
    try:
        diff1 = db.reconcile_subscriptions(
            [
                {"channel_id": "UC_A", "title": "Alpha", "uploads_playlist_id": "UU_A"},
                {"channel_id": "UC_B", "title": "Beta", "uploads_playlist_id": "UU_B"},
            ]
        )
        assert set(diff1["added"]) == {"UC_A", "UC_B"}
        assert diff1["removed"] == []

        # New channel C added, B unsubscribed, A stayed
        diff2 = db.reconcile_subscriptions(
            [
                {"channel_id": "UC_A", "title": "Alpha", "uploads_playlist_id": "UU_A"},
                {"channel_id": "UC_C", "title": "Gamma", "uploads_playlist_id": "UU_C"},
            ]
        )
        assert diff2["added"] == ["UC_C"]
        assert diff2["removed"] == ["UC_B"]
        assert diff2["existing"] == ["UC_A"]

        active_ids = {c["channel_id"] for c in db.list_channels(only_subscribed=True)}
        assert active_ids == {"UC_A", "UC_C"}

        # Re-subscribing to B brings it back as added
        diff3 = db.reconcile_subscriptions(
            [
                {"channel_id": "UC_A", "title": "Alpha"},
                {"channel_id": "UC_B", "title": "Beta"},
                {"channel_id": "UC_C", "title": "Gamma"},
            ]
        )
        assert diff3["added"] == ["UC_B"]
        assert diff3["removed"] == []
    finally:
        db.close()


def test_build_search_graph_creates_star_and_video_web() -> None:
    q = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    videos = [
        {
            "video_id": "v1",
            "channel_id": "c1",
            "channel_title": "Ch1",
            "title": "Rust Ownership Deep Dive",
            "thumbnail_url": "https://example.com/1.jpg",
            "published_at": "2026-01-01",
            "embedding": np.array([0.95, 0.3, 0.0], dtype=np.float32),
        },
        {
            "video_id": "v2",
            "channel_id": "c2",
            "channel_title": "Ch2",
            "title": "Rust Lifetimes Explained",
            "thumbnail_url": "https://example.com/2.jpg",
            "published_at": "2026-01-02",
            "embedding": np.array([0.90, 0.4, 0.0], dtype=np.float32),
        },
        {
            "video_id": "v3",
            "channel_id": "c3",
            "channel_title": "Ch3",
            "title": "Sourdough Starter Guide",
            "thumbnail_url": "https://example.com/3.jpg",
            "published_at": "2026-01-03",
            "embedding": np.array([0.1, 0.0, 0.99], dtype=np.float32),
        },
    ]

    graph = build_search_graph(
        query="rust programming",
        query_vector=q,
        videos=videos,
        top_k=3,
        link_threshold=0.8,
    )

    assert graph["queryNode"]["id"] == "__search__"
    assert len(graph["nodes"]) == 4

    search_links = [l for l in graph["links"] if l["type"] == "search"]
    video_links = [l for l in graph["links"] if l["type"] == "video"]

    assert len(search_links) == 3
    # v1 and v2 are very similar to each other; v3 is orthogonal
    assert len(video_links) == 1
    pair = {video_links[0]["source"], video_links[0]["target"]}
    assert pair == {"v1", "v2"}

    # Video nodes expose both watchUrl and embedUrl
    v1_node = next(n for n in graph["nodes"] if n["id"] == "v1")
    assert v1_node["watchUrl"] == "https://www.youtube.com/watch?v=v1"
    assert "youtube.com/embed/v1" in v1_node["embedUrl"]


def test_api_search_and_unsubscribed_filtering(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    app = create_app(
        app_settings=cfg,
        prefer_fallback_embeddings=True,
        enable_background_sync=False,
    )

    with TestClient(app) as client:
        assert client.get("/api/health").json() == {"status": "ok"}
        home = client.get("/")
        assert home.status_code == 200
        assert '<div id="root"></div>' in home.text

        status = client.get("/api/status").json()
        assert status["connected"] is False
        assert status["hasClientSecrets"] is False

        assert client.get("/api/auth/login").status_code == 400
        assert client.post("/api/sync").status_code == 400

        db: Database = app.state.db
        embedder: EmbeddingService = app.state.embedder
        db.reconcile_subscriptions(
            [
                {"channel_id": "UC_RUST", "title": "Systems Craft"},
                {"channel_id": "UC_COOK", "title": "Home Bakery"},
            ]
        )
        samples = [
            {
                "video_id": "vid_rust_1",
                "channel_id": "UC_RUST",
                "title": "Async Rust runtime internals and epoll",
                "description": "Deep dive into async rust tokio runtime scheduler",
                "transcript": "In async rust we poll futures using an epoll reactor and wakers.",
            },
            {
                "video_id": "vid_rust_2",
                "channel_id": "UC_RUST",
                "title": "Understanding Rust async executors from scratch",
                "description": "Build a minimal async rust executor with futures",
                "transcript": "Today we build a tiny async rust executor with futures and wakers.",
            },
            {
                "video_id": "vid_bread",
                "channel_id": "UC_COOK",
                "title": "Baking crusty sourdough bread at home",
                "description": "Hydration, fermentation, and dutch oven baking",
                "transcript": "Mix flour water salt and sourdough starter then fold gently.",
            },
        ]
        vecs = embedder.embed_texts(
            [
                compose_video_text(s["title"], description=s["description"], transcript=s["transcript"])
                for s in samples
            ]
        )
        for s, vec in zip(samples, vecs):
            db.upsert_video(
                {**s, "embedding": vec, "embedding_model": embedder.model_id}
            )

        res = client.get("/api/search", params={"q": "async rust", "top_k": 3, "threshold": 0.2})
        assert res.status_code == 200
        payload = res.json()
        video_nodes = [n for n in payload["nodes"] if n["type"] == "video"]
        assert len(video_nodes) == 3
        top_two = {video_nodes[0]["id"], video_nodes[1]["id"]}
        assert top_two == {"vid_rust_1", "vid_rust_2"}
        # Expect video-to-video link between the two rust videos
        video_links = [l for l in payload["links"] if l["type"] == "video"]
        assert any({l["source"], l["target"]} == {"vid_rust_1", "vid_rust_2"} for l in video_links)

        # Unsubscribe UC_COOK -> bread video disappears from search results immediately
        db.reconcile_subscriptions([{"channel_id": "UC_RUST", "title": "Systems Craft"}])
        res2 = client.get("/api/search", params={"q": "sourdough bread", "top_k": 5})
        ids2 = {n["id"] for n in res2.json()["nodes"] if n["type"] == "video"}
        assert "vid_bread" not in ids2
        assert ids2 == {"vid_rust_1", "vid_rust_2"}

        # Liked video from an unsubscribed channel IS included in search & stats
        liked_vec = embedder.embed_texts(["Distributed consensus Raft algorithm explained"])[0]
        db.sync_liked_videos(
            [
                {
                    "video_id": "vid_liked_1",
                    "channel_id": "UC_UNSUB",
                    "channel_title": "Distributed Lab",
                    "title": "Distributed consensus Raft algorithm explained",
                    "description": "Leader election and log replication in Raft",
                    "embedding": liked_vec,
                    "embedding_model": embedder.model_id,
                }
            ]
        )
        stats = client.get("/api/status").json()["stats"]
        assert stats["liked_videos"] == 1
        res3 = client.get("/api/search", params={"q": "raft consensus", "top_k": 5})
        ids3 = [n["id"] for n in res3.json()["nodes"] if n["type"] == "video"]
        assert ids3[0] == "vid_liked_1"
