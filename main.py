import asyncio
import ipaddress
import json
import os
import re
import socket
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

app = FastAPI(title="Launch Control API")

# 1. Low Mobile Data: Compress all JSON responses (<15 KB)
app.add_middleware(GZipMiddleware, minimum_size=500)

# 2. Security: Lock CORS to your frontend domain in production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Replace "*" with your Vercel URL once deployed
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))


class LaunchRequest(BaseModel):
    site_url: str | None = None
    github_repo: str | None = None  # Format: "owner/repo"
    update_notes: str | None = None
    video_transcript_or_summary: str | None = None
    tasks: list[str] = Field(
        default_factory=list,
        description="Checked boxes: site_audit, linkedin, x_thread, yt_short, github_release",
    )


# 3. Security: Block private/localhost IPs (SSRF Protection)
def is_safe_public_url(url: str) -> bool:
    try:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            return False
        ip = ipaddress.ip_address(socket.gethostbyname(parsed.hostname))
        return ip.is_global
    except Exception:
        return False


# 4. Privacy: Strip accidental API keys, emails, or tokens before sending to AI
def redact_secrets(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"(sk-[a-zA-Z0-9]{20,}|AIza[0-9A-Za-z-_]{35}|ghp_[a-zA-Z0-9]{36})", "[REDACTED_KEY]", text)
    text = re.sub(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", "[REDACTED_EMAIL]", text)
    return text[:4000]  # Cap length to save tokens


# 5. Pure Python Worker A: Fast Async Site Link & Health Audit (0 AI Tokens)
async def audit_website(url: str) -> dict:
    if not is_safe_public_url(url):
        return {"error": "Invalid or private URL blocked for security."}

    async with httpx.AsyncClient(timeout=8.0, follow_redirects=True) as http:
        try:
            resp = await http.get(url)
            soup = BeautifulSoup(resp.text[:100_000], "html.parser")
            title = soup.title.string.strip() if soup.title and soup.title.string else "Missing <title>"
            meta_desc = soup.find("meta", attrs={"name": "description"})
            has_desc = bool(meta_desc and meta_desc.get("content"))

            raw_links = [urljoin(url, a["href"]) for a in soup.find_all("a", href=True)]
            unique_links = [l for l in dict.fromkeys(raw_links) if l.startswith("http")][:12]

            async def check_link(link: str):
                try:
                    r = await http.head(link)
                    return {"url": link, "status": r.status_code}
                except Exception:
                    return {"url": link, "status": "UNREACHABLE"}

            link_results = await asyncio.gather(*(check_link(l) for l in unique_links))
            broken = [l for l in link_results if l["status"] != 200]

            return {
                "status_code": resp.status_code,
                "load_ms": int(resp.elapsed.total_seconds() * 1000),
                "title": title,
                "has_meta_description": has_desc,
                "links_checked": len(unique_links),
                "broken_links": broken,
            }
        except Exception as e:
            return {"error": f"Site unreachable: {str(e)}"}


# 6. Pure Python Worker B: Fetch Public GitHub Commits (0 AI Tokens, Read-Only)
async def fetch_github_commits(repo: str) -> list[str]:
    clean_repo = repo.replace("https://github.com", "").strip("/")
    api_url = f"https://github.com{clean_repo}/commits?per_page=5"
    async with httpx.AsyncClient(timeout=6.0) as http:
        try:
            r = await http.get(api_url, headers={"Accept": "application/vnd.github+json"})
            if r.status_code == 200:
                return [c["commit"]["message"].split("\n")[0] for c in r.json()]
        except Exception:
            pass
    return []


# 7. Single Batched Multimodal/Multi-Task Gemini Flash Call
async def generate_batched_outputs(payload: dict, tasks: list[str]) -> dict:
    ai_tasks = [t for t in tasks if t in ("site_audit", "linkedin", "x_thread", "yt_short", "github_release")]
    if not ai_tasks:
        return {}

    prompt = f"""
You are a sharp, non-generic growth and engineering assistant for solo builders.
Generate ONLY the requested keys in valid JSON based on the user's inputs below.
Rules:
- Never include emojis spam or cringey AI buzzwords ("delve", "game-changer", "unleash").
- Keep copy punchy, authentic, and platform-native.
- Strictly create-only drafts; never suggest deleting existing user posts.

Requested JSON keys: {json.dumps(ai_tasks)}
Key instructions:
- "site_audit": Plain-English summary of website issues found and exact fixes (only if site_audit data is present).
- "linkedin": High-retention build-in-public LinkedIn post (short hook, bullet takeaways, open question).
- "x_thread": 3-tweet X (Twitter) thread separated by "\\n---\\n".
- "yt_short": 30-second YouTube Shorts / Instagram Reel spoken hook + visual shot cues + caption.
- "github_release": Clean Markdown GitHub Release changelog (What's New, Improvements).

User Inputs (sanitized):
{json.dumps(payload, indent=2)}
"""

    response = await asyncio.to_thread(
        client.models.generate_content,
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.6,
        ),
    )
    return json.loads(response.text)


@app.post("/api/launch")
async def run_launch_control(req: LaunchRequest):
    if not req.tasks:
        raise HTTPException(status_code=400, detail="Select at least one checkbox.")

    # Run Site Audit & GitHub Fetch in parallel!
    site_task = audit_website(req.site_url) if (req.site_url and "site_audit" in req.tasks) else asyncio.sleep(0, result=None)
    gh_task = fetch_github_commits(req.github_repo) if req.github_repo else asyncio.sleep(0, result=[])

    site_report, commits = await asyncio.gather(site_task, gh_task)

    sanitized_context = {
        "site_url": req.site_url,
        "site_health_raw": site_report,
        "recent_commits": [redact_secrets(c) for c in commits],
        "update_notes": redact_secrets(req.update_notes or ""),
        "video_notes": redact_secrets(req.video_transcript_or_summary or ""),
    }

    ai_outputs = await generate_batched_outputs(sanitized_context, req.tasks)

    # Stateless: Nothing is saved to disk or DB; wiped from RAM right after return
    return {
        "site_metrics": site_report,
        "generated": ai_outputs,
        "safety_guarantee": "Stateless run complete. Zero credentials stored; zero existing posts modified.",
    }
