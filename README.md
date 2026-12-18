# SubWeb

A minimal, dark force-directed knowledge web for your **YouTube subscriptions**.

Type a query inside the center `SEARCH` circle and SubWeb pulls the matching videos from your subscribed channels, links them to your search (closer = stronger match), and links videos **to each other** using an open-source embedding model.

Each video node is just the video itself with two controls:
1. **Top-right corner:** Fullscreen button to play the video fullscreen inside the browser.
2. **Card / YouTube link:** Opens the video directly on YouTube.

## How Auto-Sync Works

YouTube does not send webhooks when you subscribe to a new channel, so SubWeb uses the **YouTube Data API v3 (OAuth 2.0 `youtube.readonly`)** to automatically poll your subscriptions in the background (default: every 5 minutes, configurable via `SUBSCRIPTION_POLL_SECONDS`):

- Whenever you subscribe to a new channel on YouTube, SubWeb detects it on the next poll, fetches its uploads + transcripts (`youtube-transcript-api`, zero API quota), embeds them locally, and adds them to your graph automatically.
- Whenever you unsubscribe from a channel, it is excluded from searches immediately.
- Existing channels are refreshed for new uploads on a slower cadence (`VIDEO_REFRESH_SECONDS`, default 30 minutes) to stay well within the free 10,000 units/day YouTube API quota.

## One-Time Setup

### 1. Google Cloud OAuth credentials (`client_secrets.json`)

1. Open [Google Cloud Console](https://console.cloud.google.com/) and create a project.
2. Enable **YouTube Data API v3**.
3. Configure **OAuth consent screen** (External → add your Google email as a test user).
4. Create **Credentials → OAuth client ID → Web application**.
5. Add Authorized Redirect URI:
   ```
   http://localhost:8000/api/auth/callback
   ```
6. Download the JSON file and save it as:
   ```
   SubWeb/data/client_secrets.json
   ```

### 2. Install backend + open-source ML embeddings

```bash
cd backend
uv sync --extra dev --extra ml
```

*(Prefer a lighter ONNX runtime instead of PyTorch? Use `uv sync --extra dev --extra fastembed` instead. The default open-source model is `BAAI/bge-small-en-v1.5`, configurable via `EMBEDDING_MODEL` in `.env`.)*

### 3. Install frontend

```bash
cd frontend
npm install
```

### 4. Run SubWeb

```bash
./run.sh
```

Open `http://localhost:5173`, click the **SubWeb** pill in the top-left corner, and click **Connect YouTube**. Your subscriptions will sync automatically in the background from then on.

## Controls

- Click **SEARCH** (or press `/`) to search your subscriptions.
- Drag any video node to rearrange the web.
- Drag the background to pan; scroll to zoom.
- Hover a video node to highlight its direct links to other videos.
- Click the **top-right fullscreen icon** on any node to watch it fullscreen in the browser.
- Click the video thumbnail itself to open the YouTube video page.
- Click **SubWeb** (top-left) to view sync status, adjust result count (`top_k`), or tune the video-to-video similarity threshold.

## Running Tests

```bash
cd backend
uv run pytest
```
