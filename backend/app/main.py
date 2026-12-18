from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from .config import PROJECT_ROOT, Settings, settings as default_settings
from .db import Database
from .embeddings import EmbeddingService
from .graph import build_search_graph
from .sync import SyncManager
from .youtube import YouTubeOAuthClient

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_app(
    app_settings: Settings | None = None,
    prefer_fallback_embeddings: bool = False,
    enable_background_sync: bool = True,
) -> FastAPI:
    cfg = app_settings or default_settings
    cfg.ensure_dirs()

    db = Database(cfg.db_path)
    embedder = EmbeddingService(
        cfg.embedding_model, prefer_fallback=prefer_fallback_embeddings
    )
    yt = YouTubeOAuthClient(
        client_secrets_path=cfg.client_secrets_path,
        token_path=cfg.token_path,
        redirect_uri=cfg.redirect_uri,
        allow_insecure_local_oauth=cfg.allow_insecure_local_oauth,
    )
    sync_manager = SyncManager(settings=cfg, db=db, yt=yt, embedder=embedder)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if enable_background_sync:
            sync_manager.start_background_loop()
        try:
            yield
        finally:
            if enable_background_sync:
                await sync_manager.stop_background_loop()
            db.close()

    app = FastAPI(title="SubWeb API", version="0.1.0", lifespan=lifespan)

    origins = {
        cfg.frontend_origin,
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    }
    app.add_middleware(
        CORSMiddleware,
        allow_origins=sorted(origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Expose internals for tests and extensions
    app.state.db = db
    app.state.embedder = embedder
    app.state.yt = yt
    app.state.sync_manager = sync_manager
    app.state.settings = cfg

    @app.get("/api/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/status")
    async def status() -> dict[str, Any]:
        stats = db.get_stats()
        connected = yt.is_connected()
        model_id, backend_name, is_ml = embedder.status_snapshot()
        return {
            "hasClientSecrets": yt.has_client_secrets,
            "clientSecretsPath": str(cfg.client_secrets_path),
            "redirectUri": cfg.redirect_uri,
            "redirectUriWarning": yt.redirect_uri_warning(),
            "connected": connected,
            "syncing": sync_manager.status.syncing,
            "lastSyncAt": sync_manager.status.last_sync_at,
            "lastSyncResult": sync_manager.status.last_result,
            "lastError": sync_manager.status.last_error,
            "pollIntervalSeconds": cfg.subscription_poll_seconds,
            "videoRefreshSeconds": cfg.video_refresh_seconds,
            "embeddingModel": model_id,
            "embeddingBackend": backend_name,
            "isMlModel": is_ml,
            "stats": stats,
        }

    @app.get("/api/auth/login")
    async def auth_login() -> dict[str, str]:
        if not yt.has_client_secrets:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Place your Google OAuth client_secrets.json at "
                    f"{cfg.client_secrets_path} to connect YouTube."
                ),
            )
        auth_url = yt.create_auth_url()
        return {"authUrl": auth_url}

    @app.get("/api/auth/callback")
    async def auth_callback(code: str = Query(...), state: str = Query(...)):
        try:
            yt.exchange_code(code=code, state=state)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("OAuth callback failed")
            raise HTTPException(status_code=500, detail=f"OAuth failed: {exc}") from exc

        # Immediately pull subscriptions & index videos after connecting.
        sync_manager.trigger_background_sync(force_video_refresh=False)
        target = cfg.frontend_origin.strip()
        redirect_target = "/" if not target or target == "/" else f"{target}/?connected=1"
        return RedirectResponse(url=redirect_target)

    @app.post("/api/auth/disconnect")
    async def auth_disconnect() -> dict[str, bool]:
        yt.disconnect()
        return {"connected": False}

    @app.post("/api/sync")
    async def trigger_sync(
        force: bool = Query(default=False),
        wait: bool = Query(default=False),
    ) -> dict[str, Any]:
        if not yt.is_connected():
            raise HTTPException(
                status_code=400,
                detail="YouTube account is not connected yet.",
            )
        if wait:
            return await sync_manager.sync_once(force_video_refresh=force)
        started = sync_manager.trigger_background_sync(force_video_refresh=force)
        return {"started": started, "syncing": True}

    @app.get("/api/channels")
    async def list_channels() -> dict[str, Any]:
        return {"channels": db.list_channels(only_subscribed=True)}

    @app.get("/api/search")
    async def search(
        q: str = Query(default="", max_length=300),
        top_k: int = Query(default=cfg.default_top_k, ge=1, le=30),
        threshold: float = Query(default=cfg.default_link_threshold, ge=0.0, le=0.99),
    ) -> dict[str, Any]:
        query = q.strip()
        if not query:
            return {
                "query": "",
                "queryNode": {"id": "__search__", "type": "search", "label": "SEARCH"},
                "nodes": [{"id": "__search__", "type": "search", "label": "SEARCH"}],
                "links": [],
                "embeddingModel": embedder.model_id,
                "isMlModel": embedder.is_ml_model,
            }

        # Ensure any unembedded videos (or videos embedded with a previous model) are indexed.
        await sync_manager.ensure_embeddings()
        model_id = embedder.model_id
        videos = await asyncio.to_thread(db.get_searchable_videos, model_id)
        query_vector = await asyncio.to_thread(embedder.embed_query, query)

        graph = build_search_graph(
            query=query,
            query_vector=query_vector,
            videos=videos,
            top_k=top_k,
            link_threshold=threshold,
        )
        graph["embeddingModel"] = model_id
        graph["isMlModel"] = embedder.is_ml_model
        return graph

    dist_dir = PROJECT_ROOT / "frontend" / "dist"
    assets_dir = dist_dir / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    async def spa_fallback(full_path: str):
        if full_path.startswith("api/") or full_path == "api":
            raise HTTPException(status_code=404, detail="Not found")
        index_file = dist_dir / "index.html"
        if index_file.is_file():
            return FileResponse(str(index_file))
        raise HTTPException(
            status_code=404,
            detail="Frontend not built yet. Run `npm run build` in frontend/.",
        )

    return app


app = create_app()
