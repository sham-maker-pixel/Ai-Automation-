import asyncio
import base64
import ipaddress
import json
import os
import re
import socket
import time
from collections import defaultdict
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

app = FastAPI(title="Launch Control Pro API")

# 1. Low Mobile Data: GZip responses (<15 KB)
app.add_middleware(GZipMiddleware, minimum_size=500)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Lock to your Vercel/Lovable URL once deployed
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

# 2. In-Memory Rate Limiter (5 runs per IP per 60s, zero DB storage)
RATE_LIMIT_STORE: dict[str, list[float]] = defaultdict(list)

def check_rate_limit(ip: str, limit: int = 5, window: int = 60):
    now = time.time()
    RATE_LIMIT_STORE[ip] = [t for t in RATE_LIMIT_STORE[ip] if now - t < window]
    if len(RATE_LIMIT_STORE[ip]) >= limit:
        raise HTTPException(status_code=429, detail="Rate limit reached. Wait 60 seconds.")
    RATE_LIMIT_STORE[ip].append(now)

class LaunchRequest(BaseModel):
    site_url: str | None = None
    github_repo: str | None = None  # Format: "owner/repo"
    update_notes: str | None = None
    media_base64: str | None = None  # Optional compressed screenshot or short audio/video clip
    media_mime_type: str | None = None  # e.g., "image/jpeg", "audio/mp3", "video/mp4"
    tasks: list[str] = Field(
        default_factory=list,
        description="Checked boxes: site_audit, linkedin, x_thread, yt_short, github_release",
    )

def is_safe_public_url(url: str) -> bool:
    try:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            return False
        ip = ipaddress.ip_address(socket.gethostbyname(parsed.hostname))
        return ip.is_global
    except Exception:
        return False

def redact_secrets(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"(sk-[a-zA-Z0-9]{20,}|AIza[0-9A-Za-z-_]{35}|ghp_[a-zA-Z0-9]{36})", "[REDACTED_KEY]", text)
    text = re.sub(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", "[REDACTED_EMAIL]", text)
    return text[:4000]

# 3. Upgraded Pure-Python Deep Website Health & SEO Audit (0 AI Tokens)
async def audit_website(url: str) -> dict:
    if not is_safe_public_url(url):
        return {"error": "Invalid or private URL blocked for security."}

    async with httpx.AsyncClient(timeout=8.0, follow_redirects=True) as http:
        try:
            resp = await http.get(url)
            soup = BeautifulSoup(resp.text[:150_000], "html.parser")

            title = soup.title.string.strip() if soup.title and soup.title.string else None
            meta_desc = soup.find("meta", attrs={"name": "description"})
            og_image = soup.find("meta", attrs={"property": "og:image"})
            viewport = soup.find("meta", attrs={"name": "viewport"})
            h1_tags = [h.get_text(strip=True) for h in soup.find_all("h1") if h.get_text(strip=True)]
            images = soup.find_all("img")
            missing_alt = sum(1 for img in images if not img.get("alt"))

            raw_links = [urljoin(url, a["href"]) for a in soup.find_all("a", href=True)]
            unique_links = [l for l in dict.fromkeys(raw_links) if l.startswith("http")][:15]

            async def check_link(link: str):
                try:
                    r = await http.head(link)
                    return {"url": link, "status": r.status_code}
                except Exception:
                    return {"url": link, "status": "UNREACHABLE"}

            link_results = await asyncio.gather(*(check_link(l) for l in unique_links))
            broken = [l for l in link_results if l["status"] not in (200, 301, 302, 403)]

            issues = []
            if not title:
                issues.append("Missing <title> tag (hurts Google ranking)")
            if not (meta_desc and meta_desc.get("content")):
                issues.append("Missing meta description")
            if not (og_image and og_image.get("content")):
                issues.append("Missing og:image (links shared on LinkedIn/X won't show a preview card)")
            if not viewport:
                issues.append("Missing mobile viewport tag")
            if not h1_tags:
                issues.append("No <h1> main heading found")
            if missing_alt > 0:
                issues.append(f"{missing_alt} image(s) missing alt text")
            if broken:
                issues.append(f"{len(broken)} broken/unreachable link(s) detected")

            return {
                "status_code": resp.status_code,
                "https_enabled": str(resp.url).startswith("https://"),
                "load_ms": int(resp.elapsed.total_seconds() * 1000),
                "title": title or "Missing",
                "h1": h1_tags[0] if h1_tags else "Missing",
                "links_checked": len(unique_links),
                "broken_links": broken,
                "detected_issues": issues,
            }
        except Exception as e:
            return {"error": f"Site unreachable: {str(e)}"}

# 4. Read-Only Public GitHub Commits + Repo Metadata Fetcher (0 AI Tokens)
async def fetch_github_context(repo: str) -> dict:
    clean_repo = repo.replace("https://github.com", "").strip("/")
    commits_url = f"https://github.com{clean_repo}/commits?per_page=5"
    async with httpx.AsyncClient(timeout=6.0) as http:
        try:
            r = await http.get(commits_url, headers={"Accept": "application/vnd.github+json"})
            if r.status_code == 200:
                msgs = [redact_secrets(c["commit"]["message"].split("\n")[0]) for c in r.json()]
                return {"repo": clean_repo, "recent_commits": msgs}
        except Exception:
            pass
    return {"repo": clean_repo, "recent_commits": []}

# 5. Single Batched Multimodal Gemini 2.5 Flash Call
async def generate_batched_outputs(payload: dict, tasks: list[str], media_b64: str | None, media_mime: str | None) -> dict:
    ai_tasks = [t for t in tasks if t in ("site_audit", "linkedin", "x_thread", "yt_short", "github_release")]
    if not ai_tasks:
        return {}

    prompt = f"""
You are a sharp growth engineer and product strategist for solo founders.
Analyze ALL provided context (website audit metrics, GitHub commits, update notes, and any attached screenshot/audio/video) and return ONLY valid JSON containing the requested keys.

Strict Rules:
- Zero AI buzzwords ("delve", "game-changer", "unleash", "elevate", "revolutionize").
- Write like a real human founder sharing concrete proof of work.
- Strictly create-only drafts; never modify or delete existing user posts.

Requested JSON keys: {json.dumps(ai_tasks)}
Format requirements for each requested key:
- "site_audit": Object with {{"priority_fixes": ["exact fix 1", "exact fix 2"], "ui_or_ux_feedback": "feedback from screenshot or HTML structure"}}.
- "linkedin": Object with {{"hook_score": "X/10", "alt_hook": "stronger opening line", "post": "complete LinkedIn post under 1,200 chars"}}.
- "x_thread": Object with {{"tweets": ["tweet 1 (hook)", "tweet 2 (proof/metrics)", "tweet 3 (takeaway + CTA)"]}}.
- "yt_short": Object with {{"spoken_hook_3s": "...", "script": "...", "caption": "..."}}.
- "github_release": String containing clean Markdown release notes (## What's New, ## Fixes).

Context:
{json.dumps(payload, indent=2)}
"""

    contents: list = [prompt]
    if media_b64 and media_mime:
        try:
            raw_bytes = base64.b64decode(media_b64)
            if len(raw_bytes) <= 8 * 1024 * 1024:  # Cap at 8MB to protect mobile data & RAM
                contents.append(types.Part.from_bytes(data=raw_bytes, mime_type=media_mime))
        except Exception:
            pass

    response = await asyncio.to_thread(
        client.models.generate_content,
        model="gemini-2.5-flash",
        contents=contents,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.6,
        ),
    )
    return json.loads(response.text)

@app.get("/health")
async def health_check():
    return {"status": "ok", "storage": "stateless-ram-only"}

@app.post("/api/launch")
async def run_launch_control(req: LaunchRequest, request: Request):
    client_ip = request.client.host if request.client else "unknown"
    check_rate_limit(client_ip)

    if not req.tasks:
        raise HTTPException(status_code=400, detail="Select at least one checkbox.")

    site_task = audit_website(req.site_url) if (req.site_url and "site_audit" in req.tasks) else asyncio.sleep(0, result=None)
    gh_task = fetch_github_context(req.github_repo) if req.github_repo else asyncio.sleep(0, result={})

    site_report, gh_context = await asyncio.gather(site_task, gh_task)

    sanitized_context = {
        "site_url": req.site_url,
        "site_health_raw": site_report,
        "github": gh_context,
        "update_notes": redact_secrets(req.update_notes or ""),
    }

    ai_outputs = await generate_batched_outputs(
        sanitized_context,
        req.tasks,
        req.media_base64,
        req.media_mime_type,
    )

    return {
        "site_metrics": site_report,
        "generated": ai_outputs,
        "safety_guarantee": "Stateless run complete. Zero credentials stored; zero existing posts modified.",
    }
