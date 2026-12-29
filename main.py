import asyncio
import ipaddress
import os
import re
import socket
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import Annotated, Any
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from google import genai
from google.genai import types
from pydantic import BaseModel, Field, ValidationError

load_dotenv()

APP_DIR = os.path.dirname(os.path.abspath(__file__))
MAX_DIFF_CHARS = 12_000
MAX_PAGE_BYTES = 250_000
USER_AGENT = "Ship-to-Everywhere-Launch-Control/1.0 (+https://github.com)"
RATE_LIMITS: dict[str, deque[float]] = defaultdict(deque)


class AnalyzeRequest(BaseModel):
    github_url: str | None = Field(default=None, max_length=500)
    raw_diff: str | None = Field(default=None, max_length=30_000)
    live_url: str = Field(min_length=1, max_length=2_000)
    founder_context: str | None = Field(default=None, max_length=1_000)


class LaunchDrafts(BaseModel):
    release_summary: str
    linkedin_post: str
    x_thread: list[str] = Field(min_length=3, max_length=4)
    changelog_entry: str
    reel_script: str


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield
    RATE_LIMITS.clear()


app = FastAPI(title="Ship-to-Everywhere Launch Control", lifespan=lifespan)
cors_origins = [origin.strip() for origin in os.getenv("CORS_ORIGINS", "").split(",") if origin.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-Gemini-Key"],
    allow_credentials=False,
)


def rate_limit(client_ip: str) -> None:
    now = time.monotonic()
    cutoff = now - 60
    for ip in list(RATE_LIMITS):
        while RATE_LIMITS[ip] and RATE_LIMITS[ip][0] <= cutoff:
            RATE_LIMITS[ip].popleft()
        if not RATE_LIMITS[ip]:
            del RATE_LIMITS[ip]
    requests = RATE_LIMITS[client_ip]
    if len(requests) >= 5:
        raise HTTPException(status_code=429, detail="Too many runs. Please wait a minute and try again.")
    requests.append(now)
    if len(RATE_LIMITS) > 2_000:
        RATE_LIMITS.pop(next(iter(RATE_LIMITS)))


async def validate_public_url(url: str) -> str:
    try:
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError
        if parsed.username or parsed.password:
            raise ValueError
        port = parsed.port
        if port is not None and not 1 <= port <= 65535:
            raise ValueError
        host = parsed.hostname.rstrip(".")
        try:
            addresses = [ipaddress.ip_address(host)]
        except ValueError:
            infos = await asyncio.to_thread(
                socket.getaddrinfo, host, port or (443 if parsed.scheme == "https" else 80),
                type=socket.SOCK_STREAM,
            )
            addresses = [ipaddress.ip_address(info[4][0]) for info in infos]
        if not addresses or any(not address.is_global for address in addresses):
            raise ValueError
        return url
    except (ValueError, socket.gaierror, UnicodeError, OSError):
        raise HTTPException(status_code=400, detail="Only valid public HTTP(S) URLs can be fetched.")


async def fetch_limited(
    client: httpx.AsyncClient,
    url: str,
    method: str = "GET",
    max_bytes: int = MAX_PAGE_BYTES,
    headers: dict[str, str] | None = None,
    timeout: float | None = None,
) -> tuple[int, str, httpx.Headers, bytes, int]:
    """Fetch one public URL, validating each redirect target and bounding response bytes."""
    current_url = url
    started = time.perf_counter()
    request_headers = {"User-Agent": USER_AGENT, **(headers or {})}
    original = urlparse(url)
    original_origin = (original.scheme.lower(), (original.hostname or "").lower(), original.port)
    for _ in range(6):
        await validate_public_url(current_url)
        current = urlparse(current_url)
        current_origin = (current.scheme.lower(), (current.hostname or "").lower(), current.port)
        if current_origin != original_origin:
            request_headers = {
                name: value
                for name, value in request_headers.items()
                if name.lower() not in {"authorization", "cookie", "proxy-authorization"}
            }
        stream_options = {"timeout": timeout} if timeout is not None else {}
        async with client.stream(method, current_url, headers=request_headers, **stream_options) as response:
            if response.is_redirect:
                location = response.headers.get("location")
                if not location:
                    return response.status_code, str(response.url), response.headers, b"", int(
                        (time.perf_counter() - started) * 1000
                    )
                current_url = urljoin(str(response.url), location)
                continue
            body = bytearray()
            if method != "HEAD":
                async for chunk in response.aiter_bytes():
                    remaining = max_bytes - len(body)
                    if remaining <= 0:
                        break
                    body.extend(chunk[:remaining])
                    if len(chunk) > remaining:
                        break
            return (
                response.status_code,
                str(response.url),
                response.headers,
                bytes(body),
                int((time.perf_counter() - started) * 1000),
            )
    raise httpx.TooManyRedirects("The URL redirected too many times.")


def github_diff_url(github_url: str) -> str:
    parsed = urlparse(github_url.strip())
    if parsed.scheme != "https" or parsed.netloc.lower() not in {"github.com", "www.github.com"}:
        raise HTTPException(status_code=400, detail="Enter an HTTPS GitHub commit or pull request URL.")
    match = re.fullmatch(r"/([^/]+)/([^/]+)/(commit/([^/]+)|pull/(\d+))(?:/.*)?", parsed.path.rstrip("/"))
    if not match:
        raise HTTPException(
            status_code=400,
            detail="Use a GitHub commit URL (/owner/repo/commit/sha) or pull request URL (/owner/repo/pull/number).",
        )
    owner, repo, _, sha, pr_number = match.groups()
    if repo.endswith(".git"):
        repo = repo[:-4]
    route = f"commit/{sha}" if sha else f"pull/{pr_number}"
    return f"https://github.com/{owner}/{repo}/{route}.diff"


async def fetch_github_diff(github_url: str) -> str:
    diff_url = github_diff_url(github_url)
    headers = {"Accept": "text/plain"}
    token = os.getenv("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    async with httpx.AsyncClient(timeout=httpx.Timeout(15.0), follow_redirects=False) as client:
        status, _, _, body, _ = await fetch_limited(client, diff_url, max_bytes=100_000, headers=headers)
    if status == 404 or status == 401 or status == 403:
        raise HTTPException(
            status_code=422,
            detail="GitHub could not access that commit or pull request (it may be private). Paste its raw diff or release notes instead.",
        )
    if status < 200 or status >= 300:
        raise HTTPException(status_code=502, detail=f"GitHub returned HTTP {status} while fetching the diff.")
    diff = body.decode("utf-8", errors="replace").strip()
    if not diff:
        raise HTTPException(status_code=422, detail="The GitHub diff was empty. Paste raw diff or release notes instead.")
    return diff[:MAX_DIFF_CHARS]


def issue(key: str, label: str, ok: bool, detail: str, severity: str = "warning") -> dict[str, Any]:
    return {"id": key, "label": label, "ok": ok, "detail": detail, "severity": severity}


async def check_link(client: httpx.AsyncClient, url: str, semaphore: asyncio.Semaphore) -> dict[str, Any]:
    async with semaphore:
        try:
            try:
                status, final_url, _, _, _ = await fetch_limited(client, url, method="HEAD", max_bytes=0, timeout=5.0)
            except httpx.HTTPError:
                status, final_url, _, _, _ = await fetch_limited(
                    client, url, method="GET", max_bytes=1_024, timeout=5.0
                )
            else:
                if status in {403, 405, 501}:
                    status, final_url, _, _, _ = await fetch_limited(
                        client, url, method="GET", max_bytes=1_024, timeout=5.0
                    )
            return {"url": url, "final_url": final_url, "status": status, "broken": status >= 400}
        except (httpx.HTTPError, HTTPException, OSError, ValueError):
            return {"url": url, "final_url": None, "status": None, "broken": True}


async def audit_website(url: str) -> dict[str, Any]:
    await validate_public_url(url)
    timeout = httpx.Timeout(8.0, connect=5.0)
    limits = httpx.Limits(max_connections=12, max_keepalive_connections=6)
    async with httpx.AsyncClient(timeout=timeout, limits=limits, follow_redirects=False) as client:
        try:
            status, final_url, headers, body, latency_ms = await fetch_limited(client, url)
        except (httpx.HTTPError, HTTPException) as exc:
            raise HTTPException(status_code=502, detail=f"Could not load the website: {exc}") from exc
        content_type = headers.get("content-type", "")
        if "html" not in content_type.lower() and body and not body.lstrip().startswith(b"<"):
            raise HTTPException(status_code=422, detail="The live URL did not return an HTML page.")
        soup = BeautifulSoup(body.decode("utf-8", errors="replace"), "html.parser")
        title = soup.title.get_text(" ", strip=True) if soup.title else ""
        description_tag = soup.find("meta", attrs={"name": re.compile("^description$", re.I)})
        description = (description_tag.get("content") or "").strip() if description_tag else ""
        canonical_tag = soup.find("link", attrs={"rel": re.compile(r"(?:^|\s)canonical(?:\s|$)", re.I)})
        canonical = (canonical_tag.get("href") or "").strip() if canonical_tag else ""
        h1_count = len(soup.find_all("h1"))
        og = {
            name: bool((tag.get("content") or "").strip()) if tag else False
            for name in ("og:title", "og:description", "og:image")
            for tag in [soup.find("meta", attrs={"property": name})]
        }
        issues = [
            issue("http-status", "Website response", 200 <= status < 400, f"HTTP {status}", "error"),
            issue(
                "title",
                "Page title",
                bool(title) and 10 <= len(title) <= 70,
                f"{len(title)} characters" if title else "Missing <title> tag",
            ),
            issue(
                "description",
                "Meta description",
                bool(description),
                f"{len(description)} characters" if description else "Missing meta description",
            ),
            issue("og-title", "Open Graph title", og["og:title"], "Present" if og["og:title"] else "Missing og:title"),
            issue(
                "og-description", "Open Graph description", og["og:description"],
                "Present" if og["og:description"] else "Missing og:description",
            ),
            issue("og-image", "Open Graph image", og["og:image"], "Present" if og["og:image"] else "Missing og:image"),
            issue("canonical", "Canonical URL", bool(canonical), "Present" if canonical else "Missing canonical link"),
            issue("h1", "Single H1 heading", h1_count == 1, f"{h1_count} found (recommended: exactly 1)"),
        ]
        site_host = (urlparse(final_url).hostname or "").lower()
        found_links: list[str] = []
        for anchor in soup.find_all("a", href=True):
            href = anchor.get("href", "").strip()
            if not href or href.startswith(("#", "mailto:", "tel:", "javascript:")):
                continue
            absolute = urljoin(final_url, href)
            parsed = urlparse(absolute)
            if parsed.scheme not in {"http", "https"} or not parsed.hostname:
                continue
            if absolute not in found_links:
                found_links.append(absolute)
            if len(found_links) == 15:
                break
        semaphore = asyncio.Semaphore(5)
        link_results = await asyncio.gather(*(check_link(client, link, semaphore) for link in found_links))
        broken_links = [link for link in link_results if link["broken"]]
        issues.append(
            issue(
                "links",
                "Internal and external links",
                not broken_links,
                f"{len(found_links)} checked; {len(broken_links)} broken",
            )
        )
        return {
            "url": final_url,
            "status_code": status,
            "latency_ms": latency_ms,
            "title": title,
            "description": description,
            "canonical": canonical,
            "h1_count": h1_count,
            "og": og,
            "issues": issues,
            "broken_links": broken_links,
            "links_checked": len(found_links),
            "truncated_html": len(body) >= MAX_PAGE_BYTES,
            "site_host": site_host,
        }


async def generate_drafts(diff: str, audit: dict[str, Any], founder_context: str, api_key: str) -> LaunchDrafts:
    prompt = f"""Create launch content from the exact change below. Do not invent features, metrics, customer claims, or technical details.
Use a direct, specific founder voice; avoid hype, cheesy emojis, and phrases like "thrilled to announce".

Return:
- release_summary: a concise plain-English explanation of what shipped
- linkedin_post: a founder-style post with a hook, concrete change/problem, and clear CTA
- x_thread: 3 or 4 distinct tweets, each under 280 characters
- changelog_entry: concise Markdown using ### Added, ### Fixed, and/or ### Improved headings as appropriate
- reel_script: spoken script for 30 seconds, with [0-5s Hook], [5-20s Demo], and [20-30s CTA] sections

Founder/product context: {founder_context or "No additional context provided."}
Website audit: {audit}
GitHub diff or release notes (truncated safely):
{diff}
"""
    try:
        client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=60_000))
        response = await asyncio.wait_for(
            client.aio.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=LaunchDrafts,
                    temperature=0.5,
                ),
            ),
            timeout=65,
        )
        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, LaunchDrafts):
            drafts = parsed
        elif parsed is not None:
            drafts = LaunchDrafts.model_validate(parsed)
        elif response.text:
            drafts = LaunchDrafts.model_validate_json(response.text)
        else:
            raise ValueError("Gemini returned an empty response.")
    except (ValidationError, ValueError) as exc:
        raise HTTPException(status_code=502, detail=f"Could not validate the generated launch drafts: {exc}") from exc
    except asyncio.TimeoutError as exc:
        raise HTTPException(status_code=504, detail="Draft generation timed out. Please try again.") from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail="Gemini could not generate the launch drafts. Check the API key and try again.") from exc
    finally:
        if "client" in locals():
            await client.aio.aclose()
    drafts.x_thread = [tweet.strip() for tweet in drafts.x_thread]
    if any(len(tweet) > 280 for tweet in drafts.x_thread):
        raise HTTPException(status_code=502, detail="Gemini returned an X post over 280 characters. Please run again.")
    return drafts


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(os.path.join(APP_DIR, "static", "index.html"))


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "storage": "none"}


@app.post("/api/analyze")
async def analyze(
    payload: AnalyzeRequest,
    request: Request,
    x_gemini_key: Annotated[str | None, Header()] = None,
) -> dict[str, Any]:
    rate_limit(request.client.host if request.client else "unknown")
    if not payload.github_url and not (payload.raw_diff or "").strip():
        raise HTTPException(status_code=422, detail="Provide a GitHub commit/PR URL or paste a raw diff or release notes.")
    api_key = (x_gemini_key or os.getenv("GEMINI_API_KEY", "")).strip()
    if not api_key:
        raise HTTPException(status_code=503, detail="Add GEMINI_API_KEY in the server environment or use API Key Override.")
    audit_task = audit_website(payload.live_url)
    if payload.github_url:
        diff_task = fetch_github_diff(payload.github_url)
        diff_result, audit_result = await asyncio.gather(diff_task, audit_task, return_exceptions=True)
    else:
        diff_result, audit_result = payload.raw_diff.strip()[:MAX_DIFF_CHARS], await asyncio.gather(
            audit_task, return_exceptions=True
        )
        audit_result = audit_result[0]
    if isinstance(diff_result, BaseException):
        if payload.raw_diff and payload.raw_diff.strip():
            diff = payload.raw_diff.strip()[:MAX_DIFF_CHARS]
        else:
            raise diff_result
    else:
        diff = diff_result
    if isinstance(audit_result, BaseException):
        raise audit_result
    drafts = await generate_drafts(diff, audit_result, (payload.founder_context or "").strip(), api_key)
    return {"audit": audit_result, "drafts": drafts.model_dump(), "diff_truncated": len(diff) >= MAX_DIFF_CHARS}
