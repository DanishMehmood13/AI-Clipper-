"""Stream clipper: finds highlight moments in a finished YouTube stream and cuts clips.

Flow: metadata + chat replay -> audio-only download -> score every window
(chat bursts + loudness) -> pick top non-overlapping moments -> transcribe them
-> download only those sections of the video and encode them as clips.
"""
import glob
import json
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

DATA_DIR = Path(os.environ.get("DATA_DIR", "/data"))
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "base")  # set to "" to disable transcripts
COOKIES_FILE = os.environ.get("COOKIES_FILE", "")
KEEP_DAYS = float(os.environ.get("KEEP_DAYS", "3"))

HYPE = re.compile(
    r"(lol|lmao|omg|wtf|no way|insane|crazy|clip|pog|holy|\?\?|!!|😂|🤣|😭|🔥|💀)", re.I
)

DATA_DIR.mkdir(parents=True, exist_ok=True)
app = FastAPI(title="stream-clipper")
executor = ThreadPoolExecutor(max_workers=1)  # one heavy job at a time
jobs = {}
lock = threading.Lock()
_whisper = None


class JobRequest(BaseModel):
    url: str
    num_clips: int = Field(5, ge=1, le=20)
    window: int = Field(20, ge=10, le=60)  # length of the core moment, seconds
    pre: int = Field(10, ge=0, le=30)  # lead-in before the moment
    post: int = Field(15, ge=0, le=30)  # tail after the moment
    vertical: bool = False  # centre-crop to 9:16 for Shorts
    max_height: int = Field(1080, ge=360, le=2160)


# ---------------------------------------------------------------- helpers
def run(cmd, check=True):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if check and p.returncode != 0:
        tail = (p.stderr or p.stdout or "").strip().splitlines()[-6:]
        raise RuntimeError(f"{cmd[0]} failed: " + " | ".join(tail))
    return p


def ytdlp(*args):
    cmd = ["yt-dlp", "--no-playlist", "--no-warnings"]
    if COOKIES_FILE and os.path.exists(COOKIES_FILE):
        cmd += ["--cookies", COOKIES_FILE]
    return cmd + list(args)


def set_status(job_id, **kw):
    with lock:
        job = jobs.setdefault(job_id, {"job_id": job_id})
        job.update(kw)
        d = DATA_DIR / job_id
        d.mkdir(parents=True, exist_ok=True)
        (d / "status.json").write_text(json.dumps(job, default=str))


def get_job(job_id):
    if not re.fullmatch(r"[0-9a-f]{32}", job_id):
        raise HTTPException(404, "unknown job")
    with lock:
        if job_id in jobs:
            return dict(jobs[job_id])
    f = DATA_DIR / job_id / "status.json"
    if f.exists():
        job = json.loads(f.read_text())
        if job.get("status") in ("queued", "running"):
            job.update(status="error", error="service restarted while the job was running")
        return job
    raise HTTPException(404, "unknown job")


def cleanup_old():
    cutoff = time.time() - KEEP_DAYS * 86400
    for d in DATA_DIR.iterdir():
        try:
            if d.is_dir() and d.stat().st_mtime < cutoff:
                shutil.rmtree(d, ignore_errors=True)
        except OSError:
            pass


# ---------------------------------------------------------------- analysis
def parse_chat(path):
    """yt-dlp live_chat file: one JSON object per line -> [(seconds, text)]."""
    msgs = []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            try:
                act = json.loads(line)["replayChatItemAction"]
                t = int(act["videoOffsetTimeMsec"]) / 1000
                for a in act.get("actions", []):
                    r = (
                        a.get("addChatItemAction", {})
                        .get("item", {})
                        .get("liveChatTextMessageRenderer")
                    )
                    if not r:
                        continue
                    text = "".join(
                        x.get("text") or (x.get("emoji", {}).get("shortcuts") or [""])[0]
                        for x in r["message"].get("runs", [])
                    ).strip()
                    if text:
                        msgs.append((t, text))
            except Exception:
                continue
    return msgs


def audio_rms(path):
    """Per-second RMS loudness of a mono 16 kHz wav, read in chunks."""
    parts = []
    with wave.open(str(path)) as w:
        sr = w.getframerate()
        while True:
            buf = w.readframes(sr * 60)
            if not buf:
                break
            x = np.frombuffer(buf, dtype=np.int16).astype(np.float32) / 32768
            x = x[: len(x) // sr * sr]
            if len(x):
                parts.append(np.sqrt((x.reshape(-1, sr) ** 2).mean(axis=1)))
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


def window_sum(x, w):
    c = np.concatenate([[0.0], np.cumsum(x.astype(np.float64))])
    s = np.arange(len(x))
    e = np.minimum(s + w, len(x))
    return c[e] - c[s]


def robust_z(x):
    med = np.median(x)
    mad = np.median(np.abs(x - med)) * 1.4826
    if mad < 1e-9:
        mad = float(x.std())
    if mad < 1e-9:
        return np.zeros_like(x, dtype=np.float64)
    return np.clip((x - med) / mad, 0, None)


def pick_peaks(score, k, gap):
    chosen = []
    for i in np.argsort(score)[::-1]:
        if score[i] <= 0 or len(chosen) >= k:
            break
        if all(abs(int(i) - c) >= gap for c in chosen):
            chosen.append(int(i))
    return chosen


def transcribe(audio_path, start, end):
    global _whisper
    if not WHISPER_MODEL:
        return ""
    try:
        from faster_whisper import WhisperModel

        if _whisper is None:
            _whisper = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
        with wave.open(str(audio_path)) as w:
            sr = w.getframerate()
            w.setpos(int(start * sr))
            buf = w.readframes(int((end - start) * sr))
        x = np.frombuffer(buf, np.int16).astype(np.float32) / 32768
        segs, _ = _whisper.transcribe(x, vad_filter=True, beam_size=1)
        return " ".join(s.text.strip() for s in segs).strip()
    except Exception:
        return ""  # transcript is a nice-to-have; never fail the clip over it


# ---------------------------------------------------------------- cutting
def cut_clip(url, jd, idx, start, end, req):
    base = f"clip_{idx:02d}"
    h = req.max_height
    run(
        ytdlp(
            "-f", f"bv*[height<={h}]+ba/b[height<={h}]/b",
            "--download-sections", f"*{start}-{end}",
            "--force-keyframes-at-cuts",
            "--merge-output-format", "mp4",
            "-o", str(jd / f"{base}.raw.%(ext)s"),
            url,
        )
    )
    raws = [p for p in glob.glob(str(jd / f"{base}.raw.*")) if not p.endswith(".part")]
    if not raws:
        raise RuntimeError(f"no video downloaded for clip {idx}")
    out = jd / f"{base}.mp4"
    cmd = ["ffmpeg", "-y", "-i", raws[0]]
    if req.vertical:
        cmd += ["-vf", "crop=ih*9/16:ih,scale=1080:1920"]
    cmd += [
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(out),
    ]
    run(cmd)
    for p in raws:
        os.remove(p)
    return out.name


def process(job_id, req):
    jd = DATA_DIR / job_id
    try:
        set_status(job_id, status="running", step="reading stream info and chat")
        run(
            ytdlp(
                "--skip-download", "--write-info-json", "--write-subs",
                "--sub-langs", "live_chat", "-o", str(jd / "meta"), req.url,
            ),
            check=False,  # chat may be unavailable; info json is what matters
        )
        info_file = jd / "meta.info.json"
        if not info_file.exists():
            raise RuntimeError(
                "could not read the video (private, blocked, or YouTube wants a sign-in; try a cookies file)"
            )
        info = json.loads(info_file.read_text())
        if info.get("live_status") in ("is_live", "is_upcoming", "post_live"):
            raise RuntimeError("the stream has not finished yet; try again after it ends")
        chat_files = glob.glob(str(jd / "meta*.live_chat.json"))
        msgs = parse_chat(chat_files[0]) if chat_files else []

        set_status(job_id, step="downloading audio")
        run(
            ytdlp(
                "-f", "bestaudio/best", "-x", "--audio-format", "wav",
                "--postprocessor-args", "ExtractAudio:-ac 1 -ar 16000",
                "-o", str(jd / "audio.%(ext)s"), req.url,
            )
        )
        audio = jd / "audio.wav"

        set_status(job_id, step="finding highlights")
        rms = audio_rms(audio)
        n, w = len(rms), req.window
        if n <= w:
            raise RuntimeError("video is too short to clip")
        chat = np.zeros(n)
        for t, m in msgs:
            i = int(t)
            if 0 <= i < n:
                chat[i] += 2 if HYPE.search(m) else 1
        use_chat = bool(chat.sum() >= 50)
        loud = robust_z(window_sum(rms, w))
        score = 0.6 * robust_z(window_sum(chat, w)) + 0.4 * loud if use_chat else loud
        score[n - w + 1 :] = 0  # windows must fit inside the video
        picks = pick_peaks(score, req.num_clips, w + req.pre + req.post)
        if not picks:
            raise RuntimeError("no standout moments found")

        vid = info.get("id", "")
        clips = []
        for rank, s in enumerate(picks, 1):
            set_status(job_id, step=f"cutting clip {rank}/{len(picks)}")
            start, end = max(0, s - req.pre), min(n, s + w + req.post)
            inside = [m[:120] for t, m in msgs if start <= t <= end]
            hype = [m for m in inside if HYPE.search(m)]
            sample = (hype + [m for m in inside if m not in hype])[:8]
            clips.append(
                {
                    "rank": rank,
                    "start": start,
                    "end": end,
                    "duration": end - start,
                    "score": round(float(score[s]), 2),
                    "timestamp_url": f"https://youtu.be/{vid}?t={start}",
                    "transcript": transcribe(audio, start, end)[:1500],
                    "chat_sample": sample,
                    "filename": cut_clip(req.url, jd, rank, start, end, req),
                }
            )

        audio.unlink(missing_ok=True)
        set_status(
            job_id,
            status="done",
            step="finished",
            video_title=info.get("title", ""),
            channel=info.get("channel") or info.get("uploader", ""),
            source_url=info.get("webpage_url", req.url),
            used_chat=use_chat,
            clips=clips,
        )
    except Exception as e:  # noqa: BLE001
        set_status(job_id, status="error", error=str(e))


# ---------------------------------------------------------------- API
@app.post("/jobs")
def create_job(req: JobRequest):
    cleanup_old()
    job_id = uuid.uuid4().hex
    set_status(job_id, status="queued", step="waiting", created=time.time())
    executor.submit(process, job_id, req)
    return {"job_id": job_id, "status": "queued"}


@app.get("/jobs/{job_id}")
def job_status(job_id: str):
    job = get_job(job_id)
    if job["status"] == "error":
        raise HTTPException(500, job.get("error", "failed"))  # makes n8n stop with the reason
    return job


@app.get("/files/{job_id}/{name}")
def get_file(job_id: str, name: str):
    get_job(job_id)
    path = DATA_DIR / job_id / Path(name).name
    if not path.is_file() or path.suffix != ".mp4":
        raise HTTPException(404, "no such clip")
    return FileResponse(path, media_type="video/mp4", filename=path.name)


@app.delete("/jobs/{job_id}")
def delete_job(job_id: str):
    get_job(job_id)
    shutil.rmtree(DATA_DIR / job_id, ignore_errors=True)
    with lock:
        jobs.pop(job_id, None)
    return {"deleted": job_id}


@app.get("/health")
def health():
    return {"ok": True}
