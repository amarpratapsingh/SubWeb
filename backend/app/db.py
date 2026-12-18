from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def vector_to_blob(vec: np.ndarray) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes()


def blob_to_vector(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32).copy()


class Database:
    """Thread-safe SQLite store for subscribed channels, videos, embeddings, and sync state."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.executescript(
                """
                PRAGMA journal_mode = WAL;
                PRAGMA foreign_keys = ON;

                CREATE TABLE IF NOT EXISTS channels (
                    channel_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    thumbnail_url TEXT DEFAULT '',
                    uploads_playlist_id TEXT DEFAULT '',
                    subscribed INTEGER NOT NULL DEFAULT 1,
                    first_seen_at TEXT NOT NULL,
                    last_video_sync_at TEXT
                );

                CREATE TABLE IF NOT EXISTS videos (
                    video_id TEXT PRIMARY KEY,
                    channel_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    description TEXT DEFAULT '',
                    transcript TEXT DEFAULT '',
                    transcript_fetched INTEGER NOT NULL DEFAULT 0,
                    liked INTEGER NOT NULL DEFAULT 0,
                    thumbnail_url TEXT DEFAULT '',
                    published_at TEXT DEFAULT '',
                    embedding BLOB,
                    embedding_model TEXT DEFAULT '',
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (channel_id) REFERENCES channels(channel_id)
                );

                CREATE INDEX IF NOT EXISTS idx_videos_channel
                    ON videos(channel_id);
                CREATE INDEX IF NOT EXISTS idx_videos_published
                    ON videos(published_at DESC);

                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )
            cols = {
                r["name"]
                for r in self._conn.execute("PRAGMA table_info(videos)").fetchall()
            }
            if "transcript_fetched" not in cols:
                self._conn.execute(
                    "ALTER TABLE videos ADD COLUMN transcript_fetched INTEGER NOT NULL DEFAULT 0"
                )
            if "liked" not in cols:
                self._conn.execute(
                    "ALTER TABLE videos ADD COLUMN liked INTEGER NOT NULL DEFAULT 0"
                )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def get_meta(self, key: str, default: str | None = None) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM meta WHERE key = ?", (key,)
            ).fetchone()
            return row["value"] if row else default

    def set_meta(self, key: str, value: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO meta (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (key, value),
            )

    def reconcile_subscriptions(
        self, subscriptions: list[dict[str, Any]]
    ) -> dict[str, list[str]]:
        """Sync the subscribed channels table.

        Returns channel IDs categorized as:
          - added: newly discovered or re-subscribed channels
          - removed: previously subscribed channels no longer in the feed
          - existing: channels that stayed subscribed
        """
        now = utc_now_iso()
        incoming_ids = {sub["channel_id"] for sub in subscriptions}

        with self._lock, self._conn:
            rows = self._conn.execute(
                "SELECT channel_id, subscribed FROM channels"
            ).fetchall()
            previous_state = {r["channel_id"]: bool(r["subscribed"]) for r in rows}

            added: list[str] = []
            existing: list[str] = []
            removed: list[str] = []

            for sub in subscriptions:
                cid = sub["channel_id"]
                was_subscribed = previous_state.get(cid, False)
                if cid not in previous_state or not was_subscribed:
                    added.append(cid)
                else:
                    existing.append(cid)

                self._conn.execute(
                    """
                    INSERT INTO channels (
                        channel_id, title, thumbnail_url, uploads_playlist_id,
                        subscribed, first_seen_at
                    ) VALUES (?, ?, ?, ?, 1, ?)
                    ON CONFLICT(channel_id) DO UPDATE SET
                        title = excluded.title,
                        thumbnail_url = excluded.thumbnail_url,
                        uploads_playlist_id = COALESCE(
                            NULLIF(excluded.uploads_playlist_id, ''),
                            channels.uploads_playlist_id
                        ),
                        subscribed = 1
                    """,
                    (
                        cid,
                        sub.get("title", ""),
                        sub.get("thumbnail_url", ""),
                        sub.get("uploads_playlist_id", ""),
                        now,
                    ),
                )

            for cid, was_subscribed in previous_state.items():
                if was_subscribed and cid not in incoming_ids:
                    removed.append(cid)
                    self._conn.execute(
                        "UPDATE channels SET subscribed = 0 WHERE channel_id = ?",
                        (cid,),
                    )

            return {"added": added, "removed": removed, "existing": existing}

    def list_channels(self, only_subscribed: bool = True) -> list[dict[str, Any]]:
        query = (
            """
            SELECT c.*, COUNT(v.video_id) AS video_count
            FROM channels c
            LEFT JOIN videos v ON v.channel_id = c.channel_id
            {where}
            GROUP BY c.channel_id
            ORDER BY c.title COLLATE NOCASE
            """
        ).format(where="WHERE c.subscribed = 1" if only_subscribed else "")
        with self._lock:
            rows = self._conn.execute(query).fetchall()
            return [dict(r) for r in rows]

    def get_channels_needing_video_sync(
        self, max_age_seconds: int, force_ids: set[str] | None = None
    ) -> list[dict[str, Any]]:
        channels = self.list_channels(only_subscribed=True)
        now = datetime.now(timezone.utc)
        result: list[dict[str, Any]] = []
        force = force_ids or set()
        for ch in channels:
            cid = ch["channel_id"]
            if cid in force or not ch["last_video_sync_at"]:
                result.append(ch)
                continue
            try:
                last_dt = datetime.fromisoformat(ch["last_video_sync_at"])
                if last_dt.tzinfo is None:
                    last_dt = last_dt.replace(tzinfo=timezone.utc)
                if (now - last_dt).total_seconds() >= max_age_seconds:
                    result.append(ch)
            except ValueError:
                result.append(ch)
        return result

    def mark_channel_synced(
        self, channel_id: str, uploads_playlist_id: str | None = None
    ) -> None:
        now = utc_now_iso()
        with self._lock, self._conn:
            if uploads_playlist_id:
                self._conn.execute(
                    """
                    UPDATE channels
                    SET last_video_sync_at = ?, uploads_playlist_id = ?
                    WHERE channel_id = ?
                    """,
                    (now, uploads_playlist_id, channel_id),
                )
            else:
                self._conn.execute(
                    "UPDATE channels SET last_video_sync_at = ? WHERE channel_id = ?",
                    (now, channel_id),
                )

    def get_existing_video_ids(self, channel_id: str) -> set[str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT video_id FROM videos WHERE channel_id = ?",
                (channel_id,),
            ).fetchall()
            return {r["video_id"] for r in rows}

    def upsert_video(self, video: dict[str, Any]) -> None:
        now = utc_now_iso()
        emb = video.get("embedding")
        blob = vector_to_blob(emb) if emb is not None else None
        model = video.get("embedding_model", "") if emb is not None else ""
        liked_flag = 1 if video.get("liked") else 0
        with self._lock, self._conn:
            # Ensure channel row exists even for liked videos from unsubscribed channels.
            self._conn.execute(
                """
                INSERT OR IGNORE INTO channels (
                    channel_id, title, thumbnail_url, uploads_playlist_id,
                    subscribed, first_seen_at
                ) VALUES (?, ?, '', '', 0, ?)
                """,
                (
                    video["channel_id"],
                    video.get("channel_title", ""),
                    now,
                ),
            )
            self._conn.execute(
                """
                INSERT INTO videos (
                    video_id, channel_id, title, description, transcript,
                    liked, thumbnail_url, published_at, embedding, embedding_model, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(video_id) DO UPDATE SET
                    title = excluded.title,
                    description = excluded.description,
                    transcript = COALESCE(NULLIF(excluded.transcript, ''), videos.transcript),
                    liked = MAX(videos.liked, excluded.liked),
                    thumbnail_url = excluded.thumbnail_url,
                    published_at = excluded.published_at,
                    embedding = COALESCE(excluded.embedding, videos.embedding),
                    embedding_model = COALESCE(NULLIF(excluded.embedding_model, ''), videos.embedding_model),
                    updated_at = excluded.updated_at
                """,
                (
                    video["video_id"],
                    video["channel_id"],
                    video.get("title", ""),
                    video.get("description", ""),
                    video.get("transcript", ""),
                    liked_flag,
                    video.get("thumbnail_url", ""),
                    video.get("published_at", ""),
                    blob,
                    model,
                    now,
                ),
            )

    def sync_liked_videos(self, videos: list[dict[str, Any]]) -> int:
        """Upsert liked videos and unmark any previously liked videos no longer in the list."""
        liked_ids = {v["video_id"] for v in videos}
        for video in videos:
            self.upsert_video({**video, "liked": True})
        with self._lock, self._conn:
            rows = self._conn.execute(
                "SELECT video_id FROM videos WHERE liked = 1"
            ).fetchall()
            removed = [r["video_id"] for r in rows if r["video_id"] not in liked_ids]
            if removed:
                placeholders = ",".join("?" for _ in removed)
                self._conn.execute(
                    f"UPDATE videos SET liked = 0 WHERE video_id IN ({placeholders})",
                    removed,
                )
        return len(videos)

    def update_video_embedding(
        self, video_id: str, embedding: np.ndarray, model_id: str
    ) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                UPDATE videos
                SET embedding = ?, embedding_model = ?, updated_at = ?
                WHERE video_id = ?
                """,
                (vector_to_blob(embedding), model_id, utc_now_iso(), video_id),
            )

    def get_videos_needing_transcript(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT v.video_id, v.title, v.description, c.title AS channel_title
                FROM videos v
                JOIN channels c ON c.channel_id = v.channel_id
                WHERE (c.subscribed = 1 OR v.liked = 1) AND v.transcript_fetched = 0
                ORDER BY v.published_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def set_video_transcript(
        self, video_id: str, transcript: str, embedding: np.ndarray | None = None, model_id: str = ""
    ) -> None:
        now = utc_now_iso()
        with self._lock, self._conn:
            if embedding is not None:
                self._conn.execute(
                    """
                    UPDATE videos
                    SET transcript = ?, transcript_fetched = 1,
                        embedding = ?, embedding_model = ?, updated_at = ?
                    WHERE video_id = ?
                    """,
                    (transcript, vector_to_blob(embedding), model_id, now, video_id),
                )
            else:
                self._conn.execute(
                    """
                    UPDATE videos
                    SET transcript = ?, transcript_fetched = 1, updated_at = ?
                    WHERE video_id = ?
                    """,
                    (transcript, now, video_id),
                )

    def get_videos_needing_embedding(self, model_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT v.video_id, v.title, v.description, v.transcript, c.title AS channel_title
                FROM videos v
                JOIN channels c ON c.channel_id = v.channel_id
                WHERE (c.subscribed = 1 OR v.liked = 1)
                  AND (v.embedding IS NULL OR v.embedding_model != ?)
                """,
                (model_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_searchable_videos(self, model_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT
                    v.video_id,
                    v.channel_id,
                    c.title AS channel_title,
                    v.title,
                    v.thumbnail_url,
                    v.published_at,
                    v.embedding,
                    v.embedding_model
                FROM videos v
                JOIN channels c ON c.channel_id = v.channel_id
                WHERE (c.subscribed = 1 OR v.liked = 1)
                  AND v.embedding IS NOT NULL
                  AND v.embedding_model = ?
                ORDER BY v.published_at DESC
                """,
                (model_id,),
            ).fetchall()
            items: list[dict[str, Any]] = []
            for r in rows:
                item = dict(r)
                item["embedding"] = blob_to_vector(r["embedding"])
                items.append(item)
            return items

    def get_stats(self) -> dict[str, int]:
        with self._lock:
            channels = self._conn.execute(
                "SELECT COUNT(*) FROM channels WHERE subscribed = 1"
            ).fetchone()[0]
            videos = self._conn.execute(
                """
                SELECT COUNT(*) FROM videos v
                JOIN channels c ON c.channel_id = v.channel_id
                WHERE (c.subscribed = 1 OR v.liked = 1)
                """
            ).fetchone()[0]
            embedded = self._conn.execute(
                """
                SELECT COUNT(*) FROM videos v
                JOIN channels c ON c.channel_id = v.channel_id
                WHERE (c.subscribed = 1 OR v.liked = 1) AND v.embedding IS NOT NULL
                """
            ).fetchone()[0]
            liked = self._conn.execute(
                "SELECT COUNT(*) FROM videos WHERE liked = 1"
            ).fetchone()[0]
            return {
                "channels": int(channels),
                "videos": int(videos),
                "embedded_videos": int(embedded),
                "liked_videos": int(liked),
            }
