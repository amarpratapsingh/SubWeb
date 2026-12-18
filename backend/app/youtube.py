from __future__ import annotations

import json
import logging
import os
import secrets
import threading
import time
from pathlib import Path
from typing import Any

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import Flow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

logger = logging.getLogger(__name__)

YOUTUBE_READONLY_SCOPES = ["https://www.googleapis.com/auth/youtube.readonly"]


def derive_uploads_playlist_id(channel_id: str) -> str:
    """Standard YouTube UC... -> UU... uploads playlist mapping."""
    if channel_id.startswith("UC") and len(channel_id) > 2:
        return "UU" + channel_id[2:]
    return ""


def fetch_video_transcript(video_id: str, max_chars: int = 4000) -> str:
    """Fetch transcript text via youtube-transcript-api without burning Data API quota.

    Supports both v1.x instance API and v0.6.x classmethod API.
    """
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
    except ImportError:
        return ""

    try:
        if hasattr(YouTubeTranscriptApi, "get_transcript"):
            entries = YouTubeTranscriptApi.get_transcript(
                video_id, languages=["en", "en-US", "en-GB"]
            )
            text = " ".join(
                (entry.get("text", "") if isinstance(entry, dict) else getattr(entry, "text", ""))
                for entry in entries
            )
        else:
            api = YouTubeTranscriptApi()
            fetched = api.fetch(video_id, languages=["en", "en-US", "en-GB"])
            text = " ".join(getattr(snippet, "text", "") for snippet in fetched)
        return " ".join(text.split())[:max_chars]
    except Exception as exc:
        logger.debug("No transcript for %s: %s", video_id, exc)
        return ""


class YouTubeOAuthClient:
    """Handles YouTube Data API v3 OAuth 2.0 and subscription/video fetching."""

    def __init__(
        self,
        client_secrets_path: Path,
        token_path: Path,
        redirect_uri: str,
        allow_insecure_local_oauth: bool = True,
    ) -> None:
        self.client_secrets_path = Path(client_secrets_path)
        self.token_path = Path(token_path)
        self.redirect_uri = redirect_uri
        self.allow_insecure_local_oauth = allow_insecure_local_oauth
        # state -> (created_at, code_verifier)
        self._pending_states: dict[str, tuple[float, str | None]] = {}
        self._cred_lock = threading.Lock()

    @property
    def has_client_secrets(self) -> bool:
        return self.client_secrets_path.is_file()

    @property
    def has_token(self) -> bool:
        return self.token_path.is_file()

    def redirect_uri_warning(self) -> str | None:
        if not self.has_client_secrets:
            return None
        try:
            data = json.loads(self.client_secrets_path.read_text(encoding="utf-8"))
        except Exception as exc:
            return f"Could not parse client_secrets.json: {exc}"
        block = data.get("web") or data.get("installed")
        if not isinstance(block, dict):
            return "client_secrets.json is missing a 'web' or 'installed' section."
        if "web" in data:
            uris = block.get("redirect_uris") or []
            if self.redirect_uri not in uris:
                return (
                    f"client_secrets.json does not list {self.redirect_uri} under "
                    f"Authorized redirect URIs. Add it in Google Cloud Console "
                    f"(OAuth Client → Authorized redirect URIs), save, and re-download."
                )
        return None

    def _prepare_oauth_env(self) -> None:
        if self.allow_insecure_local_oauth and self.redirect_uri.startswith("http://localhost"):
            os.environ["OAUTHLIB_INSECURE_TRANSPORT"] = "1"
        elif self.allow_insecure_local_oauth and self.redirect_uri.startswith("http://127.0.0.1"):
            os.environ["OAUTHLIB_INSECURE_TRANSPORT"] = "1"

    def _prune_states(self, ttl_seconds: int = 600) -> None:
        now = time.time()
        expired = [k for k, (ts, _) in self._pending_states.items() if now - ts > ttl_seconds]
        for k in expired:
            self._pending_states.pop(k, None)

    def create_auth_url(self) -> str:
        if not self.has_client_secrets:
            raise FileNotFoundError(
                f"Missing OAuth client secrets file at {self.client_secrets_path}"
            )
        self._prepare_oauth_env()
        self._prune_states()
        state = secrets.token_urlsafe(32)
        flow = Flow.from_client_secrets_file(
            str(self.client_secrets_path),
            scopes=YOUTUBE_READONLY_SCOPES,
            redirect_uri=self.redirect_uri,
        )
        auth_url, _ = flow.authorization_url(
            access_type="offline",
            include_granted_scopes="true",
            prompt="consent",
            state=state,
        )
        self._pending_states[state] = (time.time(), getattr(flow, "code_verifier", None))
        return auth_url

    def exchange_code(self, code: str, state: str) -> None:
        self._prune_states()
        entry = self._pending_states.pop(state, None)
        if entry is None:
            raise ValueError("Invalid or expired OAuth state parameter")
        _, code_verifier = entry

        self._prepare_oauth_env()
        flow = Flow.from_client_secrets_file(
            str(self.client_secrets_path),
            scopes=YOUTUBE_READONLY_SCOPES,
            redirect_uri=self.redirect_uri,
            state=state,
        )
        if code_verifier:
            flow.code_verifier = code_verifier
        flow.fetch_token(code=code)
        self._save_credentials(flow.credentials)

    def _save_credentials(self, creds: Credentials) -> None:
        self.token_path.parent.mkdir(parents=True, exist_ok=True)
        self.token_path.write_text(creds.to_json(), encoding="utf-8")
        try:
            os.chmod(self.token_path, 0o600)
        except OSError:
            pass

    def load_credentials(self) -> Credentials | None:
        with self._cred_lock:
            if not self.has_token:
                return None
            try:
                creds = Credentials.from_authorized_user_file(
                    str(self.token_path), scopes=YOUTUBE_READONLY_SCOPES
                )
            except Exception as exc:
                logger.error("Failed to read YouTube OAuth token: %s", exc)
                return None

            if creds and creds.expired and creds.refresh_token:
                try:
                    creds.refresh(Request())
                    self._save_credentials(creds)
                except Exception as exc:
                    logger.error("Failed to refresh YouTube OAuth token: %s", exc)
                    return None

            return creds if creds and creds.valid else None

    def is_connected(self) -> bool:
        return self.load_credentials() is not None

    def disconnect(self) -> None:
        if self.token_path.exists():
            self.token_path.unlink()

    def _build_service(self):
        creds = self.load_credentials()
        if creds is None:
            raise RuntimeError("YouTube account is not connected")
        return build("youtube", "v3", credentials=creds, cache_discovery=False)

    def fetch_subscriptions(self) -> list[dict[str, Any]]:
        """Fetch every subscribed channel for the authenticated YouTube account."""
        service = self._build_service()
        subscriptions: list[dict[str, Any]] = []
        page_token: str | None = None

        while True:
            resp = (
                service.subscriptions()
                .list(
                    part="snippet",
                    mine=True,
                    maxResults=50,
                    pageToken=page_token,
                )
                .execute()
            )
            for item in resp.get("items", []):
                snippet = item.get("snippet", {})
                resource = snippet.get("resourceId", {})
                channel_id = resource.get("channelId")
                if not channel_id:
                    continue
                thumbs = snippet.get("thumbnails", {})
                thumb_url = (
                    thumbs.get("medium", {}).get("url")
                    or thumbs.get("default", {}).get("url")
                    or ""
                )
                subscriptions.append(
                    {
                        "channel_id": channel_id,
                        "title": snippet.get("title", ""),
                        "thumbnail_url": thumb_url,
                        "uploads_playlist_id": derive_uploads_playlist_id(channel_id),
                    }
                )
            page_token = resp.get("nextPageToken")
            if not page_token:
                break

        return subscriptions

    def fetch_uploads_playlist_id(self, channel_id: str) -> str:
        derived = derive_uploads_playlist_id(channel_id)
        if derived:
            return derived
        service = self._build_service()
        resp = (
            service.channels()
            .list(part="contentDetails", id=channel_id, maxResults=1)
            .execute()
        )
        items = resp.get("items", [])
        if not items:
            return ""
        return (
            items[0]
            .get("contentDetails", {})
            .get("relatedPlaylists", {})
            .get("uploads", "")
        )

    def fetch_channel_videos(
        self,
        channel_id: str,
        uploads_playlist_id: str = "",
        max_results: int = 25,
        known_video_ids: set[str] | None = None,
        fetch_transcripts: bool = True,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Fetch latest uploads from a channel's uploads playlist."""
        playlist_id = uploads_playlist_id or self.fetch_uploads_playlist_id(channel_id)
        if not playlist_id:
            return "", []

        service = self._build_service()
        known = known_video_ids or set()
        videos: list[dict[str, Any]] = []
        page_token: str | None = None
        remaining = max_results

        while remaining > 0:
            batch_size = min(50, remaining)
            try:
                resp = (
                    service.playlistItems()
                    .list(
                        part="snippet,contentDetails",
                        playlistId=playlist_id,
                        maxResults=batch_size,
                        pageToken=page_token,
                    )
                    .execute()
                )
            except HttpError as exc:
                logger.warning(
                    "Could not fetch uploads playlist %s for channel %s: %s",
                    playlist_id,
                    channel_id,
                    exc,
                )
                break

            items = resp.get("items", [])
            if not items:
                break

            for item in items:
                content = item.get("contentDetails", {})
                snippet = item.get("snippet", {})
                video_id = content.get("videoId") or snippet.get("resourceId", {}).get(
                    "videoId"
                )
                if not video_id:
                    continue
                if video_id in known:
                    # Uploads are reverse-chronological; stop once we reach known videos?
                    # Skip without re-fetching transcript.
                    continue

                thumbs = snippet.get("thumbnails", {})
                thumb_url = (
                    thumbs.get("maxres", {}).get("url")
                    or thumbs.get("standard", {}).get("url")
                    or thumbs.get("high", {}).get("url")
                    or thumbs.get("medium", {}).get("url")
                    or f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg"
                )
                transcript = (
                    fetch_video_transcript(video_id) if fetch_transcripts else ""
                )
                videos.append(
                    {
                        "video_id": video_id,
                        "channel_id": channel_id,
                        "title": snippet.get("title", ""),
                        "description": snippet.get("description", ""),
                        "transcript": transcript,
                        "thumbnail_url": thumb_url,
                        "published_at": content.get("videoPublishedAt")
                        or snippet.get("publishedAt", ""),
                    }
                )
                remaining -= 1
                if remaining <= 0:
                    break

            page_token = resp.get("nextPageToken")
            if not page_token:
                break

        return playlist_id, videos

    def fetch_liked_videos(self, max_results: int = 200) -> list[dict[str, Any]]:
        """Fetch videos liked by the authenticated user via videos.list(myRating='like')."""
        service = self._build_service()
        liked: list[dict[str, Any]] = []
        page_token: str | None = None
        remaining = max_results

        while remaining > 0:
            batch_size = min(50, remaining)
            try:
                resp = (
                    service.videos()
                    .list(
                        part="snippet",
                        myRating="like",
                        maxResults=batch_size,
                        pageToken=page_token,
                    )
                    .execute()
                )
            except HttpError as exc:
                logger.warning("Could not fetch liked videos: %s", exc)
                break

            items = resp.get("items", [])
            if not items:
                break

            for item in items:
                video_id = item.get("id")
                snippet = item.get("snippet", {})
                channel_id = snippet.get("channelId")
                if not video_id or not channel_id:
                    continue
                thumbs = snippet.get("thumbnails", {})
                thumb_url = (
                    thumbs.get("maxres", {}).get("url")
                    or thumbs.get("standard", {}).get("url")
                    or thumbs.get("high", {}).get("url")
                    or thumbs.get("medium", {}).get("url")
                    or f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg"
                )
                liked.append(
                    {
                        "video_id": video_id,
                        "channel_id": channel_id,
                        "channel_title": snippet.get("channelTitle", ""),
                        "title": snippet.get("title", ""),
                        "description": snippet.get("description", ""),
                        "transcript": "",
                        "thumbnail_url": thumb_url,
                        "published_at": snippet.get("publishedAt", ""),
                        "liked": True,
                    }
                )
                remaining -= 1
                if remaining <= 0:
                    break

            page_token = resp.get("nextPageToken")
            if not page_token:
                break

        return liked
