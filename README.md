# Ship-to-Everywhere Launch Control

A stateless, single-page launch desk. Submit a public GitHub commit or pull request (or paste a raw diff/release notes) and a live website URL to get a pre-launch SEO/link report plus editable LinkedIn, X, changelog, and short-video drafts.

## Run locally

1. Use Python 3.11 or newer and install dependencies:

   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. Set `GEMINI_API_KEY` in your shell or copy `.env.example` to `.env` and add a real key. `GITHUB_TOKEN` is optional and can improve GitHub API access for private repository diffs.

3. Start the server and open the local address:

   ```bash
   uvicorn main:app --reload
   ```

   Visit <http://127.0.0.1:8000>. The API health check is at `/health`.

You can leave the server key unset and enter a key using **API Key Override**. That value stays in the current browser session and is sent only in the `X-Gemini-Key` request header. Do not use the override on a shared device.

## Deploy to Render

1. Push this repository to GitHub and create a new **Web Service** on Render connected to the repository.
2. Choose Python, set the build command to `pip install -r requirements.txt`, and set the start command to `uvicorn main:app --host 0.0.0.0 --port $PORT`.
3. Add `GEMINI_API_KEY` under the service's environment variables (and optionally `GITHUB_TOKEN`), then deploy. Open the generated service URL.

## Deploy to Railway

1. Create a Railway project from this GitHub repository.
2. In the service settings, set the start command to `uvicorn main:app --host 0.0.0.0 --port $PORT`. Railway detects the Python project and installs `requirements.txt`.
3. Add `GEMINI_API_KEY` under **Variables** (and optionally `GITHUB_TOKEN`), deploy, then open the generated public domain.

## Privacy and behavior

- There is no database or disk-backed report storage. Request data and rate-limit counters exist only in process memory; the browser override key is held in `sessionStorage`.
- The site auditor only fetches public HTTP(S) hosts and revalidates every redirect. It checks up to 15 unique links concurrently with bounded requests.
- The app limits launch requests to five per client IP per minute. Configure a trusted proxy appropriately when deploying behind one.
- Same-origin requests work by default. Set `CORS_ORIGINS` to a comma-separated list only if you intentionally host the frontend on other origins.
- A GitHub commit or pull request URL is fetched as a `.diff` and truncated to 12,000 characters. For a private repository or unavailable diff, paste the diff or release notes.
- Drafts are suggestions. Review all claims and audit warnings before posting.
