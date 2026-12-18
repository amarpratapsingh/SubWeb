from __future__ import annotations

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any

from .config import Settings
from .db import Database, utc_now_iso
from .embeddings import EmbeddingService, compose_video_text
from .youtube import YouTubeOAuthClient, fetch_video_transcript

logger = logging.getLogger(__name__)


@dataclass
class SyncStatus:
    syncing: bool = False
    last_sync_at: str | None = None
    last_result: dict[str, Any] = field(default_factory=dict)
    last_error: str | None = None


class SyncManager:
    """Continuously watches YouTube subscriptions and indexes new channels/videos automatically."""

    def __init__(
        self,
        settings: Settings,
        db: Database,
        yt: YouTubeOAuthClient,
        embedder: EmbeddingService,
    ) -> None:
        self.settings = settings
        self.db = db
        self.yt = yt
        self.embedder = embedder
        self.status = SyncStatus(last_sync_at=db.get_meta("last_sync_at"))
        self._lock = asyncio.Lock()
        self._bg_task: asyncio.Task[None] | None = None
        self._transcript_task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()

    def start_background_loop(self) -> None:
        if self._bg_task and not self._bg_task.done():
            return
        self._stop_event.clear()
        self._bg_task = asyncio.create_task(self._poll_loop(), name="subweb-auto-sync")

    async def stop_background_loop(self) -> None:
        self._stop_event.set()
        for task in (self._bg_task, self._transcript_task):
            if task:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        self._bg_task = None
        self._transcript_task = None

    async def _poll_loop(self) -> None:
        try:
            await asyncio.wait_for(self._stop_event.wait(), timeout=2.0)
            return
        except asyncio.TimeoutError:
            pass

        while not self._stop_event.is_set():
            if self.yt.is_connected():
                try:
                    await self.sync_once(force_video_refresh=False)
                except Exception as exc:
                    logger.exception("Auto-sync tick failed: %s", exc)
            try:
                await asyncio.wait_for(
                    self._stop_event.wait(),
                    timeout=max(30, self.settings.subscription_poll_seconds),
                )
            except asyncio.TimeoutError:
                continue

    def _fetch_channel_metadata_one(self, ch: dict[str, Any]) -> tuple[str, str, list[dict[str, Any]]]:
        cid = ch["channel_id"]
        known_ids = self.db.get_existing_video_ids(cid)
        playlist_id, fetched = self.yt.fetch_channel_videos(
            channel_id=cid,
            uploads_playlist_id=ch.get("uploads_playlist_id", ""),
            max_results=self.settings.videos_per_channel,
            known_video_ids=known_ids,
            fetch_transcripts=False,
        )
        return cid, playlist_id, fetched

    def _run_sync_blocking(self, force_video_refresh: bool = False) -> dict[str, Any]:
        self.yt.load_credentials()
        subscriptions = self.yt.fetch_subscriptions()
        diff = self.db.reconcile_subscriptions(subscriptions)
        added_set = set(diff["added"])

        if force_video_refresh:
            channels_to_fetch = self.db.list_channels(only_subscribed=True)
        else:
            channels_to_fetch = self.db.get_channels_needing_video_sync(
                max_age_seconds=self.settings.video_refresh_seconds,
                force_ids=added_set,
            )

        new_videos_count = 0
        embedded_count = 0

        if channels_to_fetch:
            with ThreadPoolExecutor(max_workers=6) as pool:
                futures = {
                    pool.submit(self._fetch_channel_metadata_one, ch): ch
                    for ch in channels_to_fetch
                }
                batch_counter = 0
                for fut in as_completed(futures):
                    ch = futures[fut]
                    try:
                        cid, playlist_id, fetched = fut.result()
                    except Exception as exc:
                        logger.warning("Channel sync failed for %s: %s", ch["channel_id"], exc)
                        continue
                    for video in fetched:
                        self.db.upsert_video(video)
                        new_videos_count += 1
                    self.db.mark_channel_synced(cid, uploads_playlist_id=playlist_id or None)
                    batch_counter += 1
                    if batch_counter % 5 == 0:
                        embedded_count += self._embed_pending_blocking()

        embedded_count += self._embed_pending_blocking()

        liked_videos_count = 0
        if self.settings.liked_videos_limit > 0:
            try:
                liked_videos = self.yt.fetch_liked_videos(
                    max_results=self.settings.liked_videos_limit
                )
                liked_videos_count = self.db.sync_liked_videos(liked_videos)
                embedded_count += self._embed_pending_blocking()
            except Exception as exc:
                logger.warning("Liked videos sync failed: %s", exc)

        now = utc_now_iso()
        self.db.set_meta("last_sync_at", now)
        return {
            "synced_at": now,
            "total_subscriptions": len(subscriptions),
            "channels_added": len(diff["added"]),
            "channels_removed": len(diff["removed"]),
            "channels_checked": len(channels_to_fetch),
            "videos_added": new_videos_count,
            "liked_videos": liked_videos_count,
            "videos_embedded": embedded_count,
        }

    def _embed_pending_blocking(self, batch_size: int = 64) -> int:
        model_id = self.embedder.model_id
        pending = self.db.get_videos_needing_embedding(model_id)
        if not pending:
            return 0
        total = 0
        for start in range(0, len(pending), batch_size):
            chunk = pending[start : start + batch_size]
            texts = [
                compose_video_text(
                    title=row.get("title", ""),
                    channel_title=row.get("channel_title", ""),
                    description=row.get("description", ""),
                    transcript=row.get("transcript", ""),
                )
                for row in chunk
            ]
            vectors = self.embedder.embed_texts(texts)
            for row, vec in zip(chunk, vectors):
                self.db.update_video_embedding(row["video_id"], vec, model_id)
            total += len(chunk)
        return total

    def _enrich_transcripts_batch_blocking(self, limit: int = 80) -> int:
        pending = self.db.get_videos_needing_transcript(limit=limit)
        if not pending:
            return 0

        def _fetch_one(row: dict[str, Any]) -> tuple[dict[str, Any], str]:
            return row, fetch_video_transcript(row["video_id"])

        rows_with_text: list[tuple[dict[str, Any], str]] = []
        with ThreadPoolExecutor(max_workers=8) as pool:
            for row, transcript in pool.map(_fetch_one, pending):
                rows_with_text.append((row, transcript))

        to_reembed = [(r, t) for r, t in rows_with_text if t]
        no_transcript = [r for r, t in rows_with_text if not t]

        for row in no_transcript:
            self.db.set_video_transcript(row["video_id"], "")

        if to_reembed:
            model_id = self.embedder.model_id
            texts = [
                compose_video_text(
                    title=row.get("title", ""),
                    channel_title=row.get("channel_title", ""),
                    description=row.get("description", ""),
                    transcript=transcript,
                )
                for row, transcript in to_reembed
            ]
            vectors = self.embedder.embed_texts(texts)
            for (row, transcript), vec in zip(to_reembed, vectors):
                self.db.set_video_transcript(
                    row["video_id"], transcript, embedding=vec, model_id=model_id
                )

        return len(rows_with_text)

    def _start_transcript_enrichment(self) -> None:
        if not self.settings.fetch_transcripts:
            return
        if self._transcript_task and not self._transcript_task.done():
            return

        async def _runner() -> None:
            while not self._stop_event.is_set():
                processed = await asyncio.to_thread(self._enrich_transcripts_batch_blocking, 80)
                if processed == 0:
                    break
                await asyncio.sleep(0.5)

        self._transcript_task = asyncio.create_task(_runner(), name="subweb-transcripts")

    async def ensure_embeddings(self) -> int:
        return await asyncio.to_thread(self._embed_pending_blocking)

    async def sync_once(self, force_video_refresh: bool = False) -> dict[str, Any]:
        if self._lock.locked():
            return {"status": "already_syncing"}
        async with self._lock:
            self.status.syncing = True
            self.status.last_error = None
            try:
                result = await asyncio.to_thread(
                    self._run_sync_blocking, force_video_refresh
                )
                self.status.last_sync_at = result["synced_at"]
                self.status.last_result = result
                logger.info("SubWeb sync complete: %s", result)
                self._start_transcript_enrichment()
                return result
            except Exception as exc:
                self.status.last_error = str(exc)
                raise
            finally:
                self.status.syncing = False

    def trigger_background_sync(self, force_video_refresh: bool = False) -> bool:
        if self._lock.locked():
            return False

        async def _runner() -> None:
            try:
                await self.sync_once(force_video_refresh=force_video_refresh)
            except Exception as exc:
                logger.warning("Background sync failed: %s", exc)

        asyncio.create_task(_runner(), name="subweb-manual-sync")
        return True
