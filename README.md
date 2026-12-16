# YouTube stream highlight clipper (n8n + clipper service)

Give the n8n form a link to a **finished** YouTube stream. It finds the best moments,
cuts them, has Claude write a title/description/tags for each, and uploads them to your channel.

## How it finds highlights
1. Downloads the stream's live-chat replay and its audio only (small).
2. Scores every 20-second window by chat burst (message rate and hype words) plus loudness.
3. Picks the top N non-overlapping moments, adds 10 s before and 15 s after.
4. Transcribes just those moments (Whisper) so the metadata can describe what happened.
5. Downloads only those sections of the video and encodes them (optional 9:16 for Shorts).

## Setup
1. **Start the clipper** (next to your existing n8n):
   ```
   docker network ls                 # find your n8n network, e.g. n8n_default
   # edit docker-compose.yml -> networks.n8n_net.name
   docker compose up -d --build
   ```
   If n8n was started with plain `docker run`, attach both to one network instead:
   `docker network create clip && docker network connect clip <n8n-container> && docker network connect clip <clipper-container>`
   The workflow reaches it at `http://clipper:8000`. It is not exposed publicly.

2. **Import** `n8n-workflow.json` (Workflows -> Import from file).

3. **Credentials** (attach them to the nodes after import):
   - **YouTube OAuth2** on "Upload to YouTube". In Google Cloud: enable *YouTube Data API v3*, create an OAuth client
     (Web application), add your n8n redirect URL (`<n8n URL>/rest/oauth2-credential/callback`), then sign in with the
     Google account that owns the target channel. The channel you pick during sign-in is where clips go.
   - **Header Auth** on "Write Metadata": name `x-api-key`, value = your Anthropic API key.
     (You can swap that node for any LLM; "Parse Metadata" expects Anthropic's response shape.)

4. Activate the workflow, open the form URL, paste a stream link.

## Things to know
- **Upload quota:** each upload costs 1,600 of your 10,000 daily units, so about 6 clips per day until you request more.
- **Unverified API projects** can only upload as *private*. Keep Privacy = private until your project passes
  YouTube's API audit; you can flip clips to public in Studio.
- **Streams must be finished** (not live). Live-chat replay must be enabled on the stream for chat-based scoring;
  otherwise it falls back to loudness only (the response has `used_chat: false`).
- **If yt-dlp says "sign in to confirm you're not a bot"**, export a cookies.txt from a logged-in browser, mount it
  (see docker-compose.yml) and set `COOKIES_FILE`. Rebuild the image every month or two to keep yt-dlp current.
- **Vertical mode** centre-crops, so it can cut off facecams and HUD elements.
- **Disk/CPU:** clips are deleted after `KEEP_DAYS` (3). Whisper `base` on CPU is fine; use `tiny` if the host is slow.
- Edit "Check Job" polling (Wait node, 60 s) or the clip length in `JobRequest` in `app.py` to taste.
- Always credit the streamer; the description template links back to the full stream at the clip's timestamp.
