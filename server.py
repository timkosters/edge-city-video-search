"""
Edge City Video Search — Remote MCP Server + Web UI.

Deployed on Railway. Team members add the /mcp URL to Claude Desktop config.
External collaborators use the web UI at the root URL with an access code.
Data files (embeddings.db, cache.json) are bundled in the deployment.

Env vars (set in Railway):
  GEMINI_API_KEY    — Google AI Studio API key
  MCP_TRANSPORT     — "streamable-http" for Railway, "stdio" for local
  ACCESS_CODE       — access code for web UI (default: edgecity)
  PORT              — set automatically by Railway
"""

import json
import os
import sqlite3
from pathlib import Path

import numpy as np
import uvicorn
from google import genai
from google.genai import types
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Mount, Route

# ── Config ────────────────────────────────────────────────────────────────

EMBED_MODEL = "gemini-embedding-2-preview"
EMBED_DIMS = 768

SCRIPT_DIR = Path(__file__).parent
DB_PATH = SCRIPT_DIR / "embeddings.db"
CACHE_PATH = SCRIPT_DIR / "cache.json"

ACCESS_CODE = os.environ.get("ACCESS_CODE", "edgecity")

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


# ── Core search logic (shared by MCP + Web API) ──────────────────────────

def _do_search(query, top_n=10, event="", content_type="", min_quality="", media_type=""):
    """Returns list of result dicts."""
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
    if media_type:
        mask &= np.array([
            _results_by_id.get(id_, {}).get("media_type", "video").lower() == media_type.lower()
            for id_ in _ids
        ])

    filtered = np.where(mask)[0]
    if len(filtered) == 0:
        return []

    top_indices = filtered[np.argsort(scores[filtered])[::-1][:top_n]]

    results = []
    for rank, idx in enumerate(top_indices, 1):
        drive_id = _ids[idx]
        r = _results_by_id.get(drive_id, {})
        themes = r.get("themes", [])
        if isinstance(themes, list):
            themes = ", ".join(themes)
        best_uses = r.get("best_uses", [])
        if isinstance(best_uses, list):
            best_uses = ", ".join(best_uses)
        duration_ms = r.get("duration_millis", 0)
        results.append({
            "rank": rank,
            "score": round(float(scores[idx]), 3),
            "drive_id": drive_id,
            "title": r.get("title") or r.get("name", "Unknown"),
            "event": r.get("event_code", "unknown"),
            "media_type": r.get("media_type", "video"),
            "content_type": r.get("content_type", "unknown"),
            "quality": r.get("video_quality", "unknown"),
            "mood": r.get("mood", "unknown"),
            "setting": r.get("setting", "unknown"),
            "duration_s": round(duration_ms / 1000, 0) if duration_ms else 0,
            "themes": themes,
            "best_uses": best_uses,
            "description": r.get("description", ""),
            "drive_link": f"https://drive.google.com/file/d/{drive_id}/view",
        })
    return results


def _do_browse(event="", content_type="", mood="", quality="",
               setting="", theme="", best_use="", media_type="", limit=15):
    """Returns list of result dicts."""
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
        if media_type and r.get("media_type", "video").lower() != media_type.lower():
            continue
        matches.append(r)

    quality_rank = {
        "broadcast": 5, "professional": 4, "prosumer": 3,
        "phone": 2, "screen-recording": 1, "low": 0,
    }
    matches.sort(
        key=lambda r: quality_rank.get(r.get("video_quality", ""), 0),
        reverse=True,
    )
    matches = matches[:limit]

    results = []
    for i, r in enumerate(matches, 1):
        drive_id = r.get("drive_id", "")
        themes = r.get("themes", [])
        if isinstance(themes, list):
            themes = ", ".join(themes)
        best_uses = r.get("best_uses", [])
        if isinstance(best_uses, list):
            best_uses = ", ".join(best_uses)
        dur = r.get("duration_millis", 0) / 1000
        results.append({
            "rank": i,
            "drive_id": drive_id,
            "title": r.get("title") or r.get("name", "Unknown"),
            "event": r.get("event_code", "?"),
            "media_type": r.get("media_type", "video"),
            "content_type": r.get("content_type", "?"),
            "quality": r.get("video_quality", "?"),
            "mood": r.get("mood", "?"),
            "setting": r.get("setting", "?"),
            "duration_s": round(dur, 0),
            "themes": themes,
            "best_uses": best_uses,
            "description": r.get("description", ""),
            "drive_link": f"https://drive.google.com/file/d/{drive_id}/view",
        })
    return results


def _do_stats():
    """Returns stats dict."""
    if _results_list is None:
        _load_index()

    events = {}
    content_types = {}
    qualities = {}
    moods = {}
    media_types = {}
    for r in _results_list:
        events[r.get("event_code", "unknown")] = events.get(r.get("event_code", "unknown"), 0) + 1
        content_types[r.get("content_type", "unknown")] = content_types.get(r.get("content_type", "unknown"), 0) + 1
        qualities[r.get("video_quality", "unknown")] = qualities.get(r.get("video_quality", "unknown"), 0) + 1
        moods[r.get("mood", "unknown")] = moods.get(r.get("mood", "unknown"), 0) + 1
        mt = r.get("media_type", "video")
        media_types[mt] = media_types.get(mt, 0) + 1

    return {
        "total_clips": len(_results_list),
        "video_embedded": int(_has_video.sum()) if _has_video is not None else 0,
        "by_event": dict(sorted(events.items(), key=lambda x: -x[1])),
        "by_media_type": dict(sorted(media_types.items(), key=lambda x: -x[1])),
        "by_content_type": dict(sorted(content_types.items(), key=lambda x: -x[1])),
        "by_quality": dict(sorted(qualities.items(), key=lambda x: -x[1])),
        "by_mood": dict(sorted(moods.items(), key=lambda x: -x[1])),
    }


def _format_result_text(r, rank, score=None):
    """Format a result dict as text for MCP."""
    lines = [f"#{rank} — {r['title']}" + (f"  (score: {score:.3f})" if score else "")]
    lines.append(f"  Link: {r['drive_link']}")
    lines.append(f"  Event: {r['event']} | Type: {r['content_type']} | Quality: {r['quality']}")
    lines.append(f"  Mood: {r['mood']} | Setting: {r['setting']} | Duration: {r['duration_s']:.0f}s")
    if r.get("themes"):
        lines.append(f"  Themes: {r['themes']}")
    if r.get("best_uses"):
        lines.append(f"  Best uses: {r['best_uses']}")
    if r.get("description"):
        lines.append(f"  Description: {r['description']}")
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
    media_type: str = "",
) -> str:
    """Search Edge City media library (videos + photos) using natural language.

    Args:
        query: What you're looking for, e.g. "people celebrating at sunset"
        top_n: Number of results (default 10, max 30)
        event: Filter: EE24, ECL24, EE25, ECP25, ECA25, ECSA25, ECB25, EE26
        content_type: Filter: b-roll, interview, talk, panel, demo, portrait, landscape-photo, etc.
        min_quality: Minimum: broadcast, professional, prosumer, phone
        media_type: Filter: video, photo (empty = all)
    """
    results = _do_search(query, top_n, event, content_type, min_quality, media_type)
    if not results:
        return "No clips matched your filters. Try broadening your search."
    parts = [
        f'Search results for: "{query}"',
        f"Showing {len(results)} clips\n",
    ]
    for r in results:
        parts.append(_format_result_text(r, r["rank"], r["score"]))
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
    media_type: str = "",
    limit: int = 15,
) -> str:
    """Browse media library by metadata filters.

    Args:
        event: EE24, ECL24, EE25, ECP25, ECA25, ECSA25, ECB25, EE26
        content_type: b-roll, interview, talk, panel, demo, social-moment, portrait, landscape-photo, etc.
        mood: energetic, contemplative, celebratory, professional, casual, etc.
        quality: broadcast, professional, prosumer, phone, screen-recording, low
        setting: indoor-stage, indoor-workshop, outdoor-nature, outdoor-village, etc.
        theme: community, technology, governance, AI, biotech, crypto, art, etc.
        best_use: social-media-reel, b-roll-background, highlight-reel, website-hero, etc.
        media_type: video, photo (empty = all)
        limit: Max results (default 15, max 50)
    """
    results = _do_browse(event, content_type, mood, quality, setting, theme, best_use, media_type, limit)
    if not results:
        return "No clips matched those filters. Try fewer or different filters."
    parts = [f"Found {len(results)} clips matching filters\n"]
    for r in results:
        parts.append(_format_result_text(r, r["rank"]))
        parts.append("")
    return "\n".join(parts)


@mcp.tool()
def get_video_stats() -> str:
    """Get overview of the video library."""
    s = _do_stats()
    lines = [
        "Edge City Video Library",
        "=======================",
        f"Total clips: {s['total_clips']}",
        f"Video-embedded (searchable by visual content): {s['video_embedded']}",
        "",
        "By Event:",
    ]
    for e, c in s["by_event"].items():
        lines.append(f"  {e}: {c}")
    lines.append("\nBy Content Type:")
    for t, c in s["by_content_type"].items():
        lines.append(f"  {t}: {c}")
    lines.append("\nBy Quality:")
    for q, c in s["by_quality"].items():
        lines.append(f"  {q}: {c}")
    lines.append("\nBy Mood:")
    for m, c in s["by_mood"].items():
        lines.append(f"  {m}: {c}")
    return "\n".join(lines)


# ── Web UI ────────────────────────────────────────────────────────────────

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Edge City Video Search</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', system-ui, sans-serif;
    background: #0a0a0a; color: #e0e0e0;
    min-height: 100vh;
  }
  .container { max-width: 860px; margin: 0 auto; padding: 24px 16px; }
  h1 { font-size: 1.6rem; font-weight: 600; margin-bottom: 4px; color: #fff; }
  .subtitle { color: #888; font-size: 0.9rem; margin-bottom: 24px; }
  .auth-wall, .search-ui { display: none; }
  .auth-wall.active, .search-ui.active { display: block; }
  .auth-box {
    max-width: 360px; margin: 120px auto; text-align: center;
    background: #161616; border: 1px solid #2a2a2a; border-radius: 12px; padding: 40px 32px;
  }
  .auth-box h2 { font-size: 1.2rem; margin-bottom: 8px; color: #fff; }
  .auth-box p { color: #888; font-size: 0.85rem; margin-bottom: 20px; }
  .auth-box input {
    width: 100%; padding: 10px 14px; background: #0a0a0a; border: 1px solid #333;
    border-radius: 8px; color: #fff; font-size: 0.95rem; text-align: center;
    outline: none; margin-bottom: 12px;
  }
  .auth-box input:focus { border-color: #4f8cff; }
  .auth-box .error { color: #ff6b6b; font-size: 0.8rem; min-height: 20px; }
  .search-row {
    display: flex; gap: 8px; margin-bottom: 12px;
  }
  .search-row input {
    flex: 1; padding: 10px 14px; background: #161616; border: 1px solid #2a2a2a;
    border-radius: 8px; color: #fff; font-size: 0.95rem; outline: none;
  }
  .search-row input:focus { border-color: #4f8cff; }
  .search-row button {
    padding: 10px 20px; background: #4f8cff; color: #fff; border: none;
    border-radius: 8px; font-size: 0.95rem; cursor: pointer; font-weight: 500;
    white-space: nowrap;
  }
  .search-row button:hover { background: #3d7ae8; }
  .search-row button:disabled { background: #333; cursor: wait; }
  .filters {
    display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 16px;
  }
  .filters select {
    padding: 6px 10px; background: #161616; border: 1px solid #2a2a2a;
    border-radius: 6px; color: #ccc; font-size: 0.8rem; outline: none;
  }
  .results-info {
    color: #888; font-size: 0.85rem; margin-bottom: 12px; min-height: 20px;
  }
  .result-card {
    background: #161616; border: 1px solid #2a2a2a; border-radius: 10px;
    padding: 16px; margin-bottom: 10px; transition: border-color 0.15s;
  }
  .result-card:hover { border-color: #4f8cff; }
  .result-header {
    display: flex; justify-content: space-between; align-items: flex-start;
    margin-bottom: 8px;
  }
  .result-title { font-weight: 600; color: #fff; font-size: 0.95rem; }
  .result-score {
    font-size: 0.75rem; color: #4f8cff; background: #1a2744;
    padding: 2px 8px; border-radius: 4px; white-space: nowrap;
  }
  .result-meta {
    display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 8px;
  }
  .tag {
    font-size: 0.75rem; padding: 2px 8px; border-radius: 4px;
    background: #1a1a1a; color: #aaa; border: 1px solid #2a2a2a;
  }
  .tag.event { background: #1a2720; color: #6fcf97; border-color: #2a3a30; }
  .tag.quality { background: #2a1a2a; color: #bb86fc; border-color: #3a2a3a; }
  .result-desc { font-size: 0.85rem; color: #999; line-height: 1.4; margin-bottom: 8px; }
  .result-link a {
    font-size: 0.8rem; color: #4f8cff; text-decoration: none;
  }
  .result-link a:hover { text-decoration: underline; }
  .loading { text-align: center; padding: 40px; color: #666; }
  .stats-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 12px; margin-top: 16px;
  }
  .stat-card {
    background: #161616; border: 1px solid #2a2a2a; border-radius: 10px;
    padding: 16px;
  }
  .stat-card h3 { font-size: 0.85rem; color: #888; margin-bottom: 8px; }
  .stat-item { font-size: 0.8rem; color: #ccc; padding: 2px 0; }
  .stat-item span { color: #4f8cff; float: right; }
  .tabs {
    display: flex; gap: 0; margin-bottom: 20px;
    border-bottom: 1px solid #2a2a2a;
  }
  .tab {
    padding: 8px 16px; font-size: 0.85rem; color: #888; cursor: pointer;
    border-bottom: 2px solid transparent; transition: all 0.15s;
  }
  .tab:hover { color: #ccc; }
  .tab.active { color: #4f8cff; border-bottom-color: #4f8cff; }
  .tab-content { display: none; }
  .tab-content.active { display: block; }
</style>
</head>
<body>

<div class="auth-wall active" id="authWall">
  <div class="auth-box">
    <h2>Edge City Video Search</h2>
    <p>Search videos and photos from Edge City events</p>
    <input type="password" id="codeInput" placeholder="Enter access code" autofocus>
    <div class="error" id="authError"></div>
  </div>
</div>

<div class="search-ui" id="searchUI">
  <div class="container">
    <h1>Edge City Video Search</h1>
    <p class="subtitle">Search videos and photos from Edge Esmeralda, Edge City Lanna, Patagonia, and more</p>

    <div class="tabs">
      <div class="tab active" data-tab="search">Search</div>
      <div class="tab" data-tab="browse">Browse</div>
      <div class="tab" data-tab="stats">Library Stats</div>
    </div>

    <div class="tab-content active" id="tab-search">
      <div class="search-row">
        <input type="text" id="queryInput" placeholder="Describe what you're looking for, e.g. &quot;people dancing at sunset&quot;">
        <button id="searchBtn" onclick="doSearch()">Search</button>
      </div>
      <div class="filters">
        <select id="filterEvent">
          <option value="">All events</option>
          <option value="EE24">Edge Esmeralda 2024</option>
          <option value="ECL24">Edge City Lanna 2024</option>
          <option value="EE25">Edge Esmeralda 2025</option>
          <option value="ECP25">Patagonia 2025</option>
          <option value="ECA25">Austin 2025</option>
          <option value="ECSA25">South Africa 2025</option>
          <option value="ECB25">Bhutan 2025</option>
          <option value="EE26">Edge Esmeralda 2026</option>
        </select>
        <select id="filterType">
          <option value="">All types</option>
          <option value="b-roll">B-Roll</option>
          <option value="interview">Interview</option>
          <option value="talk">Talk</option>
          <option value="panel">Panel</option>
          <option value="demo">Demo</option>
          <option value="social-moment">Social Moment</option>
          <option value="ceremony">Ceremony</option>
          <option value="workshop">Workshop</option>
          <option value="montage">Montage</option>
        </select>
        <select id="filterMedia">
          <option value="">All media</option>
          <option value="video">Video only</option>
          <option value="photo">Photos only</option>
        </select>
        <select id="filterQuality">
          <option value="">Any quality</option>
          <option value="broadcast">Broadcast</option>
          <option value="professional">Professional</option>
          <option value="prosumer">Prosumer</option>
          <option value="phone">Phone</option>
        </select>
      </div>
      <div class="results-info" id="searchInfo"></div>
      <div id="searchResults"></div>
    </div>

    <div class="tab-content" id="tab-browse">
      <div class="filters" style="margin-bottom:16px">
        <select id="browseEvent">
          <option value="">All events</option>
          <option value="EE24">Edge Esmeralda 2024</option>
          <option value="ECL24">Edge City Lanna 2024</option>
          <option value="EE25">Edge Esmeralda 2025</option>
          <option value="ECP25">Patagonia 2025</option>
          <option value="ECA25">Austin 2025</option>
          <option value="ECSA25">South Africa 2025</option>
          <option value="ECB25">Bhutan 2025</option>
          <option value="EE26">Edge Esmeralda 2026</option>
        </select>
        <select id="browseType">
          <option value="">All types</option>
          <option value="b-roll">B-Roll</option>
          <option value="interview">Interview</option>
          <option value="talk">Talk</option>
          <option value="panel">Panel</option>
          <option value="demo">Demo</option>
          <option value="social-moment">Social Moment</option>
        </select>
        <select id="browseMood">
          <option value="">Any mood</option>
          <option value="energetic">Energetic</option>
          <option value="contemplative">Contemplative</option>
          <option value="celebratory">Celebratory</option>
          <option value="professional">Professional</option>
          <option value="casual">Casual</option>
          <option value="intimate">Intimate</option>
          <option value="dramatic">Dramatic</option>
        </select>
        <select id="browseMedia">
          <option value="">All media</option>
          <option value="video">Video only</option>
          <option value="photo">Photos only</option>
        </select>
        <select id="browseQuality">
          <option value="">Any quality</option>
          <option value="broadcast">Broadcast</option>
          <option value="professional">Professional</option>
          <option value="prosumer">Prosumer</option>
          <option value="phone">Phone</option>
        </select>
        <select id="browseTheme">
          <option value="">Any theme</option>
          <option value="community">Community</option>
          <option value="technology">Technology</option>
          <option value="governance">Governance</option>
          <option value="AI">AI</option>
          <option value="biotech">Biotech</option>
          <option value="crypto">Crypto</option>
          <option value="art">Art</option>
          <option value="music">Music</option>
          <option value="nature">Nature</option>
          <option value="food">Food</option>
          <option value="celebration">Celebration</option>
        </select>
        <select id="browseBestUse">
          <option value="">Any use</option>
          <option value="social-media-reel">Social Media Reel</option>
          <option value="b-roll-background">B-Roll Background</option>
          <option value="highlight-reel">Highlight Reel</option>
          <option value="interview-clip">Interview Clip</option>
          <option value="talk-recording">Talk Recording</option>
          <option value="community-story">Community Story</option>
        </select>
        <button onclick="doBrowse()" style="padding:6px 14px;background:#4f8cff;color:#fff;border:none;border-radius:6px;font-size:0.85rem;cursor:pointer;">Browse</button>
      </div>
      <div class="results-info" id="browseInfo"></div>
      <div id="browseResults"></div>
    </div>

    <div class="tab-content" id="tab-stats">
      <div id="statsContent"><div class="loading">Loading stats...</div></div>
    </div>
  </div>
</div>

<script>
let accessCode = '';

document.getElementById('codeInput').addEventListener('keydown', async (e) => {
  if (e.key !== 'Enter') return;
  const code = e.target.value.trim();
  if (!code) return;
  try {
    const res = await fetch('/api/stats', {
      headers: { 'X-Access-Code': code }
    });
    if (res.status === 403) {
      document.getElementById('authError').textContent = 'Invalid access code';
      return;
    }
    accessCode = code;
    document.getElementById('authWall').classList.remove('active');
    document.getElementById('searchUI').classList.add('active');
    document.getElementById('queryInput').focus();
    showStats(await res.json());
  } catch (err) {
    document.getElementById('authError').textContent = 'Connection error';
  }
});

document.querySelectorAll('.tab').forEach(tab => {
  tab.addEventListener('click', () => {
    document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
    document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
    tab.classList.add('active');
    document.getElementById('tab-' + tab.dataset.tab).classList.add('active');
    if (tab.dataset.tab === 'stats' && !document.querySelector('.stat-card')) loadStats();
  });
});

document.getElementById('queryInput').addEventListener('keydown', (e) => {
  if (e.key === 'Enter') doSearch();
});

async function doSearch() {
  const query = document.getElementById('queryInput').value.trim();
  if (!query) return;
  const btn = document.getElementById('searchBtn');
  btn.disabled = true; btn.textContent = 'Searching...';
  document.getElementById('searchInfo').textContent = '';
  document.getElementById('searchResults').innerHTML = '<div class="loading">Searching videos...</div>';
  try {
    const res = await fetch('/api/search', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-Access-Code': accessCode },
      body: JSON.stringify({
        query,
        top_n: 15,
        event: document.getElementById('filterEvent').value,
        content_type: document.getElementById('filterType').value,
        min_quality: document.getElementById('filterQuality').value,
        media_type: document.getElementById('filterMedia').value,
      })
    });
    if (res.status === 403) { location.reload(); return; }
    const data = await res.json();
    document.getElementById('searchInfo').textContent =
      data.results.length ? `Found ${data.total_matching} matching clips, showing top ${data.results.length}` : 'No results found';
    document.getElementById('searchResults').innerHTML = data.results.map(renderCard).join('');
  } catch (err) {
    document.getElementById('searchResults').innerHTML = '<div class="loading">Search failed. Try again.</div>';
  }
  btn.disabled = false; btn.textContent = 'Search';
}

async function doBrowse() {
  document.getElementById('browseInfo').textContent = '';
  document.getElementById('browseResults').innerHTML = '<div class="loading">Loading...</div>';
  try {
    const res = await fetch('/api/browse', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-Access-Code': accessCode },
      body: JSON.stringify({
        event: document.getElementById('browseEvent').value,
        content_type: document.getElementById('browseType').value,
        mood: document.getElementById('browseMood').value,
        quality: document.getElementById('browseQuality').value,
        theme: document.getElementById('browseTheme').value,
        best_use: document.getElementById('browseBestUse').value,
        media_type: document.getElementById('browseMedia').value,
        limit: 30,
      })
    });
    if (res.status === 403) { location.reload(); return; }
    const data = await res.json();
    document.getElementById('browseInfo').textContent =
      data.results.length ? `Showing ${data.results.length} clips` : 'No clips matched those filters';
    document.getElementById('browseResults').innerHTML = data.results.map(renderCard).join('');
  } catch (err) {
    document.getElementById('browseResults').innerHTML = '<div class="loading">Failed. Try again.</div>';
  }
}

async function loadStats() {
  try {
    const res = await fetch('/api/stats', { headers: { 'X-Access-Code': accessCode } });
    if (res.status === 403) { location.reload(); return; }
    showStats(await res.json());
  } catch (err) {}
}

function showStats(s) {
  const html = `
    <div style="display:flex;gap:24px;margin-bottom:16px">
      <div><span style="font-size:2rem;color:#fff;font-weight:700">${s.total_clips.toLocaleString()}</span><br><span style="color:#888;font-size:0.85rem">Total clips</span></div>
      <div><span style="font-size:2rem;color:#4f8cff;font-weight:700">${s.video_embedded.toLocaleString()}</span><br><span style="color:#888;font-size:0.85rem">Video-embedded</span></div>
    </div>
    <div class="stats-grid">
      ${statsCard('By Event', s.by_event)}
      ${s.by_media_type ? statsCard('By Media Type', s.by_media_type) : ''}
      ${statsCard('By Content Type', s.by_content_type)}
      ${statsCard('By Quality', s.by_quality)}
      ${statsCard('By Mood', s.by_mood)}
    </div>`;
  document.getElementById('statsContent').innerHTML = html;
}

function statsCard(title, obj) {
  const items = Object.entries(obj).map(([k,v]) =>
    `<div class="stat-item">${k} <span>${v}</span></div>`).join('');
  return `<div class="stat-card"><h3>${title}</h3>${items}</div>`;
}

function renderCard(r) {
  return `<div class="result-card">
    <div class="result-header">
      <div class="result-title">${esc(r.title)}</div>
      ${r.score != null ? `<div class="result-score">${r.score.toFixed(3)}</div>` : ''}
    </div>
    <div class="result-meta">
      <span class="tag" style="${r.media_type==='photo'?'background:#1a2a1a;color:#8bc34a;border-color:#2a3a2a':''}">${r.media_type==='photo'?'📷 Photo':'🎬 Video'}</span>
      <span class="tag event">${esc(r.event)}</span>
      <span class="tag">${esc(r.content_type)}</span>
      <span class="tag quality">${esc(r.quality)}</span>
      <span class="tag">${esc(r.mood)}</span>
      ${r.media_type!=='photo'?`<span class="tag">${Math.round(r.duration_s)}s</span>`:''}
    </div>
    ${r.description ? `<div class="result-desc">${esc(r.description)}</div>` : ''}
    ${r.themes ? `<div style="font-size:0.8rem;color:#777;margin-bottom:4px">Themes: ${esc(r.themes)}</div>` : ''}
    ${r.best_uses ? `<div style="font-size:0.8rem;color:#777;margin-bottom:6px">Best for: ${esc(r.best_uses)}</div>` : ''}
    <div class="result-link"><a href="${esc(r.drive_link)}" target="_blank">Open in Google Drive &#8599;</a></div>
  </div>`;
}

function esc(s) {
  if (!s) return '';
  return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}
</script>
</body>
</html>"""


# ── Web API routes ────────────────────────────────────────────────────────

def _check_code(request: Request) -> bool:
    return request.headers.get("X-Access-Code", "") == ACCESS_CODE


async def web_homepage(request: Request):
    return HTMLResponse(HTML_PAGE)


async def api_search(request: Request):
    if not _check_code(request):
        return JSONResponse({"error": "Invalid access code"}, status_code=403)
    body = await request.json()
    results = _do_search(
        query=body.get("query", ""),
        top_n=body.get("top_n", 10),
        event=body.get("event", ""),
        content_type=body.get("content_type", ""),
        min_quality=body.get("min_quality", ""),
        media_type=body.get("media_type", ""),
    )
    return JSONResponse({
        "results": results,
        "total_matching": len(results),
    })


async def api_browse(request: Request):
    if not _check_code(request):
        return JSONResponse({"error": "Invalid access code"}, status_code=403)
    body = await request.json()
    results = _do_browse(
        event=body.get("event", ""),
        content_type=body.get("content_type", ""),
        mood=body.get("mood", ""),
        quality=body.get("quality", ""),
        setting=body.get("setting", ""),
        theme=body.get("theme", ""),
        best_use=body.get("best_use", ""),
        media_type=body.get("media_type", ""),
        limit=body.get("limit", 15),
    )
    return JSONResponse({"results": results})


async def api_stats(request: Request):
    if not _check_code(request):
        return JSONResponse({"error": "Invalid access code"}, status_code=403)
    return JSONResponse(_do_stats())


# ── Entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Loading video index...")
    _load_index()
    print("Ready.")

    transport = os.environ.get("MCP_TRANSPORT", "stdio")
    if transport == "streamable-http":
        port = int(os.environ.get("PORT", 8000))

        # Combined Starlette app: web UI + MCP
        # MCP app registers its handler at /mcp internally.
        # Mount at root so the route becomes /mcp on the combined app.
        # We need the MCP session manager's lifespan for task group init.
        mcp_app = mcp.streamable_http_app()

        from contextlib import asynccontextmanager

        @asynccontextmanager
        async def lifespan(app):
            async with mcp._session_manager.run():
                yield

        app = Starlette(
            routes=[
                Route("/", web_homepage),
                Route("/api/search", api_search, methods=["POST"]),
                Route("/api/browse", api_browse, methods=["POST"]),
                Route("/api/stats", api_stats, methods=["GET"]),
                Mount("/", app=mcp_app),
            ],
            lifespan=lifespan,
        )

        uvicorn.run(app, host="0.0.0.0", port=port)
    else:
        mcp.run(transport="stdio")
