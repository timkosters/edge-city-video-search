"""
Edge City Video Search — Remote MCP Server.

Deployed on Railway. Team members add one URL to Claude Desktop config.
Data files (embeddings.db, cache.json) are bundled in the deployment.
Only needs a GEMINI_API_KEY env var for embedding search queries.

Env vars (set in Railway):
  GEMINI_API_KEY    — Google AI Studio API key (get from aistudio.google.com)
  MCP_TRANSPORT     — "streamable-http" for Railway, "stdio" for local
  PORT              — set automatically by Railway
"""

import json
import os
import sqlite3
from pathlib import Path

import numpy as np
from google import genai
from google.genai import types
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

# ── Config ────────────────────────────────────────────────────────────────

EMBED_MODEL = "gemini-embedding-2-preview"
EMBED_DIMS = 768

# Data files bundled alongside this script
SCRIPT_DIR = Path(__file__).parent
DB_PATH = SCRIPT_DIR / "embeddings.db"
CACHE_PATH = SCRIPT_DIR / "cache.json"

# ── Globals (loaded once at startup) ──────────────────────────────────────

_ids = None
_text_mat = None
_video_mat = None
_has_text = None
_has_video = None
_results_by_id = None
_results_list = None
_genai_client = None


def _load_index():
    """Load everything into memory."""
    global _ids, _text_mat, _video_mat, _has_text, _has_video
    global _results_by_id, _results_list, _genai_client

    if not DB_PATH.exists():
        raise RuntimeError(f"embeddings.db not found at {DB_PATH}")
    if not CACHE_PATH.exists():
        raise RuntimeError(f"cache.json not found at {CACHE_PATH}")

    with open(CACHE_PATH) as f:
        cache = json.load(f)
    _results_list = cache.get("results", [])
    _results_by_id = {r["drive_id"]: r for r in _results_list}

    conn = sqlite3.connect(str(DB_PATH))
    rows = conn.execute(
        "SELECT drive_id, text_embedding, video_embedding FROM embeddings"
    ).fetchall()
    conn.close()

    _ids = [r[0] for r in rows]
    n = len(_ids)
    _has_text = np.array([r[1] is not None for r in rows], dtype=bool)
    _has_video = np.array([r[2] is not None for r in rows], dtype=bool)

    _text_mat = np.zeros((n, EMBED_DIMS), dtype=np.float32)
    _video_mat = np.zeros((n, EMBED_DIMS), dtype=np.float32)
    for i, r in enumerate(rows):
        if r[1] is not None:
            _text_mat[i] = np.frombuffer(r[1], dtype=np.float32)
        if r[2] is not None:
            _video_mat[i] = np.frombuffer(r[2], dtype=np.float32)

    # Gemini client for query embedding
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY env var not set")
    _genai_client = genai.Client(api_key=api_key)

    print(f"Loaded: {len(_results_list)} clips, {int(_has_video.sum())} video-embedded")


def _cosine_sim(query_vec, matrix):
    norms = np.linalg.norm(matrix, axis=1)
    norms[norms == 0] = 1e-10
    return matrix @ query_vec / (norms * np.linalg.norm(query_vec))


def _embed_query(text):
    resp = _genai_client.models.embed_content(
        model=EMBED_MODEL,
        contents=text,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=EMBED_DIMS,
        ),
    )
    return np.array(resp.embeddings[0].values, dtype=np.float32)


def _format_result(drive_id, score, rank):
    r = _results_by_id.get(drive_id, {})
    title = r.get("title") or r.get("name", "Unknown")
    event = r.get("event_code", "unknown")
    content_type = r.get("content_type", "unknown")
    quality = r.get("video_quality", "unknown")
    mood = r.get("mood", "unknown")
    setting = r.get("setting", "unknown")
    description = r.get("description", "")
    themes = r.get("themes", [])
    if isinstance(themes, list):
        themes = ", ".join(themes)
    best_uses = r.get("best_uses", [])
    if isinstance(best_uses, list):
        best_uses = ", ".join(best_uses)
    duration_ms = r.get("duration_millis", 0)
    duration_s = duration_ms / 1000 if duration_ms else 0
    drive_link = f"https://drive.google.com/file/d/{drive_id}/view"
    path = r.get("full_path", "")

    lines = [
        f"#{rank} — {title}  (score: {score:.3f})",
        f"  Link: {drive_link}",
        f"  Event: {event} | Type: {content_type} | Quality: {quality}",
        f"  Mood: {mood} | Setting: {setting} | Duration: {duration_s:.0f}s",
    ]
    if themes:
        lines.append(f"  Themes: {themes}")
    if best_uses:
        lines.append(f"  Best uses: {best_uses}")
    if description:
        lines.append(f"  Description: {description}")
    if path:
        lines.append(f"  Path: {path}")
    return "\n".join(lines)


# ── MCP Server ────────────────────────────────────────────────────────────

mcp = FastMCP(
    "edge-city-videos",
    transport_security=TransportSecuritySettings(
        enable_dns_rebinding_protection=False,
    ),
    instructions=(
        "Search and browse Edge City's video library (5,000+ clips from events "
        "like Edge Esmeralda, Edge City Lanna, Edge City Patagonia, etc). "
        "Use search_videos for natural language queries about what's IN the videos. "
        "Use browse_videos to filter by metadata (event, type, quality, mood). "
        "Use get_video_stats for an overview of the library."
    ),
)


@mcp.tool()
def search_videos(
    query: str,
    top_n: int = 10,
    event: str = "",
    content_type: str = "",
    min_quality: str = "",
) -> str:
    """Search Edge City video clips using natural language.

    This searches the actual visual/audio content of videos using AI embeddings.
    Ask for anything you'd visually see or hear in the footage.

    Args:
        query: What you're looking for, e.g. "people celebrating at sunset",
               "someone giving a talk about governance", "aerial drone shot of village"
        top_n: Number of results to return (default 10, max 30)
        event: Filter by event code: EE24, ECL24, EE25, ECP25, ECA25, ECSA25, ECB25, EE26
        content_type: Filter by type: b-roll, interview, talk, panel, demo,
                      social-moment, announcement, ceremony, workshop, montage
        min_quality: Minimum quality: broadcast, professional, prosumer, phone
    """
    if _ids is None:
        _load_index()

    top_n = min(max(top_n, 1), 30)
    query_vec = _embed_query(query)

    scores = np.zeros(len(_ids), dtype=np.float32)
    if _has_text.any():
        scores[_has_text] = _cosine_sim(query_vec, _text_mat)[_has_text]
    if _has_video.any():
        video_scores = _cosine_sim(query_vec, _video_mat)
        has_both = _has_text & _has_video
        has_video_only = _has_video & ~_has_text
        if has_both.any():
            scores[has_both] = 0.65 * scores[has_both] + 0.35 * video_scores[has_both]
        if has_video_only.any():
            scores[has_video_only] = video_scores[has_video_only]

    mask = np.ones(len(_ids), dtype=bool)
    if event:
        mask &= np.array([
            _results_by_id.get(id_, {}).get("event_code", "").upper() == event.upper()
            for id_ in _ids
        ])
    if content_type:
        mask &= np.array([
            _results_by_id.get(id_, {}).get("content_type", "").lower() == content_type.lower()
            for id_ in _ids
        ])
    if min_quality:
        quality_order = [
            "low", "phone", "screen-recording", "prosumer", "professional", "broadcast",
        ]
        min_idx = quality_order.index(min_quality) if min_quality in quality_order else 0
        mask &= np.array([
            quality_order.index(_results_by_id.get(id_, {}).get("video_quality", "low"))
            >= min_idx
            if _results_by_id.get(id_, {}).get("video_quality", "low") in quality_order
            else False
            for id_ in _ids
        ])

    filtered = np.where(mask)[0]
    if len(filtered) == 0:
        return "No clips matched your filters. Try broadening your search."

    top_indices = filtered[np.argsort(scores[filtered])[::-1][:top_n]]

    parts = [
        f'Search results for: "{query}"',
        f"Showing {len(top_indices)} of {len(filtered)} matching clips\n",
    ]
    for rank, idx in enumerate(top_indices, 1):
        parts.append(_format_result(_ids[idx], scores[idx], rank))
        parts.append("")

    return "\n".join(parts)


@mcp.tool()
def browse_videos(
    event: str = "",
    content_type: str = "",
    mood: str = "",
    quality: str = "",
    setting: str = "",
    theme: str = "",
    best_use: str = "",
    limit: int = 15,
) -> str:
    """Browse the video library by metadata filters. Good for finding specific
    types of footage without a visual query.

    Args:
        event: Event code: EE24, ECL24, EE25, ECP25, ECA25, ECSA25, ECB25, EE26
        content_type: b-roll, interview, talk, panel, demo, social-moment,
                      announcement, ceremony, workshop, montage
        mood: energetic, contemplative, celebratory, professional, casual, intimate, dramatic
        quality: broadcast, professional, prosumer, phone, screen-recording, low
        setting: indoor-stage, indoor-workshop, indoor-social, outdoor-nature,
                 outdoor-village, outdoor-event, screen-recording, mixed
        theme: community, technology, governance, AI, biotech, health, crypto,
               art, music, food, outdoor, nature, sports, celebration, learning
        best_use: social-media-reel, b-roll-background, highlight-reel,
                  archive-only, interview-clip, talk-recording, community-story
        limit: Max results (default 15, max 50)
    """
    if _results_list is None:
        _load_index()

    limit = min(max(limit, 1), 50)
    matches = []

    for r in _results_list:
        if event and r.get("event_code", "").upper() != event.upper():
            continue
        if content_type and r.get("content_type", "").lower() != content_type.lower():
            continue
        if mood and r.get("mood", "").lower() != mood.lower():
            continue
        if quality and r.get("video_quality", "").lower() != quality.lower():
            continue
        if setting and r.get("setting", "").lower() != setting.lower():
            continue
        if theme:
            themes_list = r.get("themes", [])
            if isinstance(themes_list, str):
                themes_list = [themes_list]
            if not any(theme.lower() in t.lower() for t in themes_list):
                continue
        if best_use:
            uses = r.get("best_uses", [])
            if isinstance(uses, str):
                uses = [uses]
            if not any(best_use.lower() in u.lower() for u in uses):
                continue
        matches.append(r)

    if not matches:
        return "No clips matched those filters. Try fewer or different filters."

    quality_rank = {
        "broadcast": 5, "professional": 4, "prosumer": 3,
        "phone": 2, "screen-recording": 1, "low": 0,
    }
    matches.sort(
        key=lambda r: quality_rank.get(r.get("video_quality", ""), 0),
        reverse=True,
    )
    matches = matches[:limit]

    parts = [f"Found {len(matches)} clips matching filters\n"]
    for i, r in enumerate(matches, 1):
        drive_id = r.get("drive_id", "")
        title = r.get("title") or r.get("name", "Unknown")
        link = f"https://drive.google.com/file/d/{drive_id}/view"
        dur = r.get("duration_millis", 0) / 1000
        parts.append(
            f"#{i} — {title}\n"
            f"  Link: {link}\n"
            f"  Event: {r.get('event_code','?')} | Type: {r.get('content_type','?')} | "
            f"Quality: {r.get('video_quality','?')} | Mood: {r.get('mood','?')} | "
            f"Duration: {dur:.0f}s\n"
            f"  {r.get('description', '')}\n"
        )

    return "\n".join(parts)


@mcp.tool()
def get_video_stats() -> str:
    """Get an overview of the entire video library: clips per event,
    content types, quality breakdown, etc."""
    if _results_list is None:
        _load_index()

    total = len(_results_list)
    embedded = len(_ids) if _ids else 0
    video_embedded = int(_has_video.sum()) if _has_video is not None else 0

    events = {}
    content_types = {}
    qualities = {}
    moods = {}
    for r in _results_list:
        events[r.get("event_code", "unknown")] = events.get(r.get("event_code", "unknown"), 0) + 1
        content_types[r.get("content_type", "unknown")] = content_types.get(r.get("content_type", "unknown"), 0) + 1
        qualities[r.get("video_quality", "unknown")] = qualities.get(r.get("video_quality", "unknown"), 0) + 1
        moods[r.get("mood", "unknown")] = moods.get(r.get("mood", "unknown"), 0) + 1

    lines = [
        "Edge City Video Library",
        "=======================",
        f"Total clips: {total}",
        f"Video-embedded (searchable by visual content): {video_embedded}",
        "",
        "By Event:",
    ]
    for e, c in sorted(events.items(), key=lambda x: -x[1]):
        lines.append(f"  {e}: {c}")
    lines.append("\nBy Content Type:")
    for t, c in sorted(content_types.items(), key=lambda x: -x[1]):
        lines.append(f"  {t}: {c}")
    lines.append("\nBy Quality:")
    for q, c in sorted(qualities.items(), key=lambda x: -x[1]):
        lines.append(f"  {q}: {c}")
    lines.append("\nBy Mood:")
    for m, c in sorted(moods.items(), key=lambda x: -x[1]):
        lines.append(f"  {m}: {c}")

    return "\n".join(lines)


# ── Entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Loading video index...")
    _load_index()
    print("Ready.")

    transport = os.environ.get("MCP_TRANSPORT", "stdio")
    if transport == "streamable-http":
        port = int(os.environ.get("PORT", 8000))
        mcp.settings.host = "0.0.0.0"
        mcp.settings.port = port
        mcp.run(transport="streamable-http")
    else:
        mcp.run(transport="stdio")
