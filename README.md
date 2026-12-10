# YT Sinhala Live Translate

A cloud-ready mobile Progressive Web App (PWA) that streams real-time Sinhala (`සිංහල`) speech-to-speech audio translation for YouTube videos using **FastAPI**, **yt-dlp**, **ffmpeg**, **WebSockets**, **Web Audio API**, and the **Google Gemini Live API** (`gemini-4-live-translate` with automatic fallback to `gemini-4-live`).

## Architecture

1. **YouTube Audio Extraction (`yt-dlp`)**: Extracts the direct audio stream URL asynchronously without downloading full files to disk.
2. **On-the-Fly PCM Transcoding (`ffmpeg`)**: Streams and converts the remote audio track at 1x real-time into raw 16-bit signed little-endian mono PCM at 16 kHz (`audio/pcm;rate=16000`).
3. **Gemini Live Translation (`google-genai`)**: Connects via `client.aio.live.connect()` (`v1beta`) to `gemini-4-live-translate` (configured for target language `"si"`), automatically falling back to `gemini-4-live` with a strict real-time Sinhala audio translator system prompt if needed.
4. **Mobile PWA Frontend**: Embeds the YouTube video muted (`mute=1`), streams incoming 24 kHz 16-bit PCM Sinhala audio chunks over `wss://` / `ws://`, and plays them seamlessly through a Web Audio API jitter-buffered queue.

## Deploy to Render.com (Free Tier with Docker)

1. Push this repository to GitHub.
2. On [Render.com](https://dashboard.render.com/), click **New +** -> **Web Service** (or **Blueprint** to use `render.yaml`) and connect your repository.
3. Choose:
   - **Runtime**: `Docker`
   - **Instance Type**: `Free`
4. Under **Environment Variables**, add:
   - `GEMINI_API_KEY`: Your Google Gemini API key.
   - *(Optional)* `YT_COOKIES`: Netscape-format `cookies.txt` contents if a video requires YouTube authentication from cloud datacenter IPs.
5. Click **Deploy Web Service**. Render automatically injects `$PORT` and serves over HTTPS (`wss://` enabled automatically).

## Install on Android Chrome (PWA)

1. Open your deployed `https://<your-app>.onrender.com` URL in **Chrome on Android**.
2. Tap the **Install** button in the top header (or tap the Chrome `⋮` menu -> **Add to Home screen** / **Install app**).
3. Launch **Sinhala Live** directly from your Android home screen in standalone full-screen dark mode.

## Local Development

Ensure Python 3.11+ and `ffmpeg` are installed locally:

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
$env:GEMINI_API_KEY="your_api_key_here"
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Or run locally via Docker:

```bash
docker build -t yt-sinhala-live .
docker run --rm -p 8000:8000 -e GEMINI_API_KEY="your_api_key_here" yt-sinhala-live
```
