from __future__ import annotations

import re
from typing import Any

import numpy as np

_QUERY_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")


def _lexical_boost(query: str, title: str, channel_title: str) -> float:
    q_tokens = _QUERY_TOKEN_RE.findall(query.lower())
    if not q_tokens:
        return 0.0
    haystack = f"{title} {channel_title}".lower()
    hits = sum(1 for tok in q_tokens if tok in haystack)
    return 0.14 * (hits / len(q_tokens))


def youtube_watch_url(video_id: str) -> str:
    return f"https://www.youtube.com/watch?v={video_id}"


def youtube_embed_url(video_id: str) -> str:
    return f"https://www.youtube.com/embed/{video_id}?autoplay=1&rel=0"


def build_search_graph(
    query: str,
    query_vector: np.ndarray,
    videos: list[dict[str, Any]],
    top_k: int = 12,
    link_threshold: float = 0.35,
    max_video_links_per_node: int = 4,
) -> dict[str, Any]:
    """Build the star + web graph centered on the SEARCH node.

    - SEARCH node connects to each of the top_k matching video nodes.
    - Video nodes connect to each other when pairwise cosine similarity
      meets or exceeds `link_threshold` (capped per node to stay readable).
    """
    query_id = "__search__"
    query_node = {
        "id": query_id,
        "type": "search",
        "label": query.strip() or "SEARCH",
    }

    if not videos:
        return {
            "query": query,
            "queryNode": query_node,
            "nodes": [query_node],
            "links": [],
        }

    q = np.asarray(query_vector, dtype=np.float32)
    q_norm = np.linalg.norm(q)
    if q_norm > 0:
        q = q / q_norm

    matrix = np.stack([v["embedding"] for v in videos], axis=0).astype(np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    matrix = matrix / norms

    semantic_scores = matrix @ q
    lexical_bonuses = np.array(
        [
            _lexical_boost(query, v.get("title", ""), v.get("channel_title", ""))
            for v in videos
        ],
        dtype=np.float32,
    )
    scores = semantic_scores + lexical_bonuses
    k = max(1, min(top_k, len(videos)))
    top_indices = np.argsort(scores)[::-1][:k]

    selected_videos = [videos[int(i)] for i in top_indices]
    selected_matrix = matrix[top_indices]
    selected_scores = scores[top_indices]

    # Normalize relative relevance for visual spacing while keeping raw cosine score.
    s_min = float(np.min(selected_scores))
    s_max = float(np.max(selected_scores))
    s_span = max(s_max - s_min, 1e-6)

    nodes: list[dict[str, Any]] = [query_node]
    links: list[dict[str, Any]] = []

    for idx, vid in enumerate(selected_videos):
        raw_score = float(selected_scores[idx])
        rel_score = (raw_score - s_min) / s_span if len(selected_videos) > 1 else 1.0
        video_id = vid["video_id"]
        thumb = vid.get("thumbnail_url") or f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg"
        nodes.append(
            {
                "id": video_id,
                "type": "video",
                "videoId": video_id,
                "title": vid.get("title", ""),
                "channelTitle": vid.get("channel_title", ""),
                "thumbnailUrl": thumb,
                "publishedAt": vid.get("published_at", ""),
                "watchUrl": youtube_watch_url(video_id),
                "embedUrl": youtube_embed_url(video_id),
                "score": round(raw_score, 4),
                "relevance": round(float(rel_score), 4),
            }
        )
        links.append(
            {
                "source": query_id,
                "target": video_id,
                "type": "search",
                "weight": round(raw_score, 4),
                "strength": round(float(rel_score), 4),
            }
        )

    # Pairwise video-to-video similarity edges.
    n = len(selected_videos)
    if n >= 2:
        sim_matrix = selected_matrix @ selected_matrix.T
        seen_edges: set[tuple[str, str]] = set()
        candidates: list[tuple[float, int, int]] = []
        for i in range(n):
            row_pairs = []
            for j in range(n):
                if i == j:
                    continue
                sim = float(sim_matrix[i, j])
                if sim >= link_threshold:
                    row_pairs.append((sim, i, j))
            row_pairs.sort(key=lambda item: item[0], reverse=True)
            for item in row_pairs[:max_video_links_per_node]:
                candidates.append(item)

        candidates.sort(key=lambda item: item[0], reverse=True)
        for sim, i, j in candidates:
            a, b = (i, j) if i < j else (j, i)
            if (a, b) in seen_edges:
                continue
            seen_edges.add((a, b))
            links.append(
                {
                    "source": selected_videos[a]["video_id"],
                    "target": selected_videos[b]["video_id"],
                    "type": "video",
                    "weight": round(sim, 4),
                    "strength": round(max(0.0, min(1.0, sim)), 4),
                }
            )

    return {
        "query": query,
        "queryNode": query_node,
        "nodes": nodes,
        "links": links,
    }
