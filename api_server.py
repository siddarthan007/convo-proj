

import os
import re
import uuid
import json
import asyncio
import tempfile
import traceback
from pathlib import Path
from typing import Optional, Dict, Any
from datetime import datetime
from contextlib import asynccontextmanager

import torch
from fastapi import (
    FastAPI, File, Form, UploadFile, HTTPException,
    BackgroundTasks, WebSocket, WebSocketDisconnect,
    Depends, Header, Query, status
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel, Field
from loguru import logger

_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE)

class Config:
    HF_TOKEN: str = os.getenv("HF_TOKEN", "")
    API_KEY: str = os.getenv("API_KEY", "")
    ASR_MODEL: str = os.getenv("ASR_MODEL", "large-v3")
    DEVICE: str = os.getenv("DEVICE", "auto")
    MAX_AUDIO_SIZE_MB: int = int(os.getenv("MAX_AUDIO_SIZE_MB", "500"))
    RESULTS_DIR: str = os.getenv("RESULTS_DIR", "./api_results")
    ALLOWED_AUDIO_FORMATS: list = [".wav", ".mp3", ".m4a", ".flac", ".ogg", ".mp4"]
    CORS_ORIGINS: list = [
        origin.strip()
        for origin in os.getenv("CORS_ORIGINS", "http://localhost:7860").split(",")
        if origin.strip()
    ]
    ENABLE_DOCS: bool = os.getenv("ENABLE_DOCS", "false").lower() in ("true", "1", "yes")

config = Config()
os.makedirs(config.RESULTS_DIR, exist_ok=True)


class JobStatus(BaseModel):
    job_id: str
    status: str  # "queued" | "processing" | "completed" | "failed"
    progress: float = 0.0  # 0.0 to 1.0
    message: str = ""
    created_at: str
    completed_at: Optional[str] = None
    result_url: Optional[str] = None
    error: Optional[str] = None

class AnalysisRequest(BaseModel):

    transcript: Dict[str, Any]   # MeetingTranscript.to_dict() format
    meeting_id: Optional[str] = None

class SpeakerSummaryResponse(BaseModel):
    speaker_id: str
    talk_time_percentage: float
    word_count: int
    dominant_emotion: str
    avg_sentiment: float
    summary: str
    action_items: list
    languages_used: list

class ActionItemResponse(BaseModel):
    text: str
    assignee: Optional[str]
    priority: str
    deadline: Optional[str]
    confidence: float

class MeetingSummaryResponse(BaseModel):
    meeting_id: str
    overall_summary: str
    key_topics: list
    meeting_sentiment: str
    dominant_emotion: str
    total_duration: float
    num_speakers: int
    num_action_items: int

class HealthResponse(BaseModel):
    status: str
    gpu_available: bool
    gpu_name: Optional[str]
    models_loaded: list
    version: str = "1.0.0"

jobs: Dict[str, JobStatus] = {}
results: Dict[str, Dict] = {}

ws_connections: Dict[str, list] = {}

_meeting_pipeline = None
_nlp_pipeline = None
_speech_emotion_pipeline = None

def get_meeting_pipeline():
    global _meeting_pipeline
    if _meeting_pipeline is None:
        if not config.HF_TOKEN:
            raise RuntimeError(
                "HF_TOKEN environment variable not set. "
                "Required for speaker diarization. "
                "Get one at: https://huggingface.co/settings/tokens"
            )
        from core_pipeline import MeetingPipeline
        logger.info("Initializing MeetingPipeline...")
        _meeting_pipeline = MeetingPipeline(
            hf_token=config.HF_TOKEN,
            asr_model=config.ASR_MODEL,
            device=config.DEVICE,
        )
    return _meeting_pipeline

def get_nlp_pipeline():
    global _nlp_pipeline
    if _nlp_pipeline is None:
        from nlp_pipeline import NLPPipeline
        logger.info("Initializing NLPPipeline...")
        _nlp_pipeline = NLPPipeline(device=config.DEVICE)
    return _nlp_pipeline

def get_speech_emotion_pipeline():
    global _speech_emotion_pipeline
    if _speech_emotion_pipeline is None:
        from speech_emotion import SpeechEmotionPipeline
        logger.info("Initializing SpeechEmotionPipeline...")
        _speech_emotion_pipeline = SpeechEmotionPipeline(
            backend="wav2vec2",
            device=config.DEVICE,
        )
    return _speech_emotion_pipeline

async def verify_api_key(x_api_key: str = Header(None)):

    if not config.API_KEY:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Server API key not configured. Set the API_KEY environment variable.",
        )
    if not x_api_key or not _constant_time_compare(x_api_key, config.API_KEY):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key. Provide it as X-API-Key header.",
        )


def _constant_time_compare(a: str, b: str) -> bool:
    """Compare two strings in constant time to prevent timing attacks."""
    import hmac
    return hmac.compare_digest(a.encode(), b.encode())


def _validate_job_id(job_id: str) -> str:
    """Validate job_id is a UUID to prevent path traversal."""
    if not _UUID_RE.match(job_id):
        raise HTTPException(
            status_code=400,
            detail="Invalid job ID format. Expected a UUID.",
        )
    return job_id

async def broadcast_progress(job_id: str, progress: float, message: str):

    if job_id not in ws_connections:
        return

    dead_connections = []
    payload = json.dumps({
        "job_id": job_id,
        "progress": progress,
        "message": message,
    })

    for ws in ws_connections[job_id]:
        try:
            await ws.send_text(payload)
        except Exception:
            dead_connections.append(ws)

    for ws in dead_connections:
        ws_connections[job_id].remove(ws)


async def process_audio_job(
    job_id: str,
    audio_path: str,
    num_speakers: Optional[int],
    primary_language: Optional[str],
    use_speech_emotion: bool,
):

    jobs[job_id].status = "processing"
    jobs[job_id].message = "Initializing models..."
    await broadcast_progress(job_id, 0.05, "Initializing models...")

    try:
        jobs[job_id].message = "Running audio preprocessing and diarization..."
        await broadcast_progress(job_id, 0.10, "Preprocessing audio and detecting speakers...")

        pipeline = get_meeting_pipeline()
        transcript = pipeline.process(
            audio_path=audio_path,
            meeting_id=job_id,
            primary_language=primary_language,
        )

        await broadcast_progress(job_id, 0.45, "ASR and diarization complete. Running NLP...")

        jobs[job_id].message = "Running NLP analysis..."
        nlp = get_nlp_pipeline()
        analysis = nlp.analyze(transcript)

        await broadcast_progress(job_id, 0.75, "NLP complete. Running speech emotion analysis...")

        if use_speech_emotion:
            try:
                emo_pipeline = get_speech_emotion_pipeline()
                emo_pipeline.analyze_meeting(
                    transcript=transcript,
                    audio_path=audio_path,
                    update_segments=True,
                )
            except Exception as e:
                logger.warning(f"Speech emotion failed (non-critical): {e}")

        await broadcast_progress(job_id, 0.90, "Saving results...")

        result_data = {
            "transcript": transcript.to_dict(),
            "analysis": analysis.to_dict(),
            "metadata": {
                "job_id": job_id,
                "completed_at": datetime.utcnow().isoformat(),
                "gpu_used": torch.cuda.is_available(),
            },
        }
        results[job_id] = result_data

        result_path = Path(config.RESULTS_DIR) / f"{job_id}.json"
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(result_data, f, ensure_ascii=False, indent=2)

        jobs[job_id].status = "completed"
        jobs[job_id].progress = 1.0
        jobs[job_id].message = "Analysis complete."
        jobs[job_id].completed_at = datetime.utcnow().isoformat()
        jobs[job_id].result_url = f"/results/{job_id}"

        await broadcast_progress(job_id, 1.0, "✅ Analysis complete!")
        logger.info(f"Job {job_id} completed successfully.")

    except Exception as e:
        internal_msg = f"{type(e).__name__}: {str(e)}"
        logger.error(f"Job {job_id} failed: {internal_msg}")
        logger.debug(traceback.format_exc())
        client_msg = "An internal error occurred during analysis."
        jobs[job_id].status = "failed"
        jobs[job_id].error = client_msg
        jobs[job_id].message = f"Failed: {client_msg}"
        await broadcast_progress(job_id, -1, f"❌ Failed: {client_msg}")

    finally:
        try:
            Path(audio_path).unlink(missing_ok=True)
        except Exception:
            pass

async def process_transcript_job(job_id: str, transcript_dict: dict):

    jobs[job_id].status = "processing"
    await broadcast_progress(job_id, 0.1, "Loading transcript...")

    try:
        from core_pipeline import MeetingTranscript, SpeakerSegment
        from nlp_pipeline import NLPPipeline

        segments = []
        for seg_dict in transcript_dict.get("segments", []):
            seg = SpeakerSegment(
                speaker_id=seg_dict["speaker_id"],
                start=seg_dict["start"],
                end=seg_dict["end"],
                text=seg_dict["text"],
                language=seg_dict.get("language", "en"),
                language_confidence=seg_dict.get("language_confidence", 1.0),
                is_code_switch=seg_dict.get("is_code_switch", False),
                code_switch_languages=seg_dict.get("code_switch_languages", []),
                is_interruption=seg_dict.get("is_interruption", False),
                interrupted_speaker=seg_dict.get("interrupted_speaker"),
            )
            segments.append(seg)

        transcript = MeetingTranscript(
            meeting_id=transcript_dict.get("meeting_id", job_id),
            audio_path=transcript_dict.get("audio_path", ""),
            total_duration=transcript_dict.get("total_duration", 0),
            segments=segments,
            speakers=transcript_dict.get("speakers", []),
            dominant_language=transcript_dict.get("dominant_language", "en"),
            languages_detected=transcript_dict.get("languages_detected", []),
        )

        await broadcast_progress(job_id, 0.3, "Running NLP analysis...")
        nlp = get_nlp_pipeline()
        analysis = nlp.analyze(transcript)

        results[job_id] = {
            "transcript": transcript.to_dict(),
            "analysis": analysis.to_dict(),
        }

        result_path = Path(config.RESULTS_DIR) / f"{job_id}.json"
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(results[job_id], f, ensure_ascii=False, indent=2)

        jobs[job_id].status = "completed"
        jobs[job_id].progress = 1.0
        jobs[job_id].completed_at = datetime.utcnow().isoformat()
        jobs[job_id].result_url = f"/results/{job_id}"
        await broadcast_progress(job_id, 1.0, "✅ Analysis complete!")

    except Exception as e:
        jobs[job_id].status = "failed"
        jobs[job_id].error = str(e)
        await broadcast_progress(job_id, -1, f"❌ Failed: {e}")

@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("🚀 Meeting Assistant API starting up...")
    logger.info(f"GPU available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
    logger.info(f"Results dir: {config.RESULTS_DIR}")
    if not config.API_KEY:
        logger.warning(
            "⚠️  API_KEY is not set! All authenticated endpoints will return 503. "
            "Set the API_KEY environment variable before serving traffic."
        )
    logger.info(f"API ready. HF_TOKEN set: {'yes' if config.HF_TOKEN else 'NO - diarization will fail'}")

    yield  # App runs

    logger.info("🛑 Shutting down...")

app = FastAPI(
    title="Multilingual Speaker-Aware Meeting Assistant API",
    description=(
        "Transformer-based meeting analysis: Speaker diarization, "
        "Multilingual ASR, Emotion detection, Action item extraction, "
        "Speaker-aware summarization, and Conversational analytics."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs" if config.ENABLE_DOCS else None,
    redoc_url="/redoc" if config.ENABLE_DOCS else None,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["X-API-Key", "Content-Type", "Authorization"],
)


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():

    gpu_name = None
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)

    models_loaded = []
    if _meeting_pipeline is not None:
        models_loaded.extend(["whisper-large-v3", "pyannote/speaker-diarization-3.1"])
    if _nlp_pipeline is not None:
        models_loaded.extend([
            "emotion-distilroberta", "sentiment-roberta",
            "bart-large-cnn", "flan-t5-base", "bert-ner"
        ])
    if _speech_emotion_pipeline is not None:
        models_loaded.append("wav2vec2-emotion")

    return HealthResponse(
        status="healthy",
        gpu_available=torch.cuda.is_available(),
        gpu_name=gpu_name,
        models_loaded=models_loaded,
    )

@app.post("/analyze", response_model=JobStatus, tags=["Analysis"])
async def analyze_audio(
    background_tasks: BackgroundTasks,
    audio: UploadFile = File(..., description="Meeting audio file (WAV, MP3, M4A, FLAC)"),
    num_speakers: int = Form(0, description="Expected speakers (0 = auto-detect)"),
    primary_language: str = Form("auto", description="Primary language code (e.g. 'en', 'zh')"),
    use_speech_emotion: bool = Form(True, description="Enable audio-level emotion (slower)"),
    _: None = Depends(verify_api_key),
):

    suffix = Path(audio.filename).suffix.lower()
    if suffix not in config.ALLOWED_AUDIO_FORMATS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported format: {suffix}. Allowed: {config.ALLOWED_AUDIO_FORMATS}"
        )

    audio.file.seek(0, 2)  # Seek to end
    size_mb = audio.file.tell() / (1024 * 1024)
    audio.file.seek(0)

    if size_mb > config.MAX_AUDIO_SIZE_MB:
        raise HTTPException(
            status_code=413,
            detail=f"File too large: {size_mb:.1f}MB. Max: {config.MAX_AUDIO_SIZE_MB}MB"
        )

    job_id = str(uuid.uuid4())
    temp_path = Path(tempfile.mkdtemp()) / f"{job_id}{suffix}"

    with open(temp_path, "wb") as f:
        content = await audio.read()
        f.write(content)

    job = JobStatus(
        job_id=job_id,
        status="queued",
        progress=0.0,
        message="Job queued. Processing will begin shortly.",
        created_at=datetime.utcnow().isoformat(),
    )
    jobs[job_id] = job

    background_tasks.add_task(
        process_audio_job,
        job_id=job_id,
        audio_path=str(temp_path),
        num_speakers=num_speakers if num_speakers > 0 else None,
        primary_language=primary_language if primary_language != "auto" else None,
        use_speech_emotion=use_speech_emotion,
    )

    logger.info(f"Job created: {job_id} | file={audio.filename} | size={size_mb:.1f}MB")
    return job

@app.post("/analyze/demo", response_model=JobStatus, tags=["Analysis"])
async def analyze_demo(
    background_tasks: BackgroundTasks,
    _: None = Depends(verify_api_key),
):

    job_id = str(uuid.uuid4())

    from main import create_demo_transcript
    transcript_dict = create_demo_transcript().to_dict()

    job = JobStatus(
        job_id=job_id,
        status="queued",
        progress=0.0,
        message="Demo job queued.",
        created_at=datetime.utcnow().isoformat(),
    )
    jobs[job_id] = job

    background_tasks.add_task(
        process_transcript_job,
        job_id=job_id,
        transcript_dict=transcript_dict,
    )

    return job

@app.post("/analyze/transcript", response_model=JobStatus, tags=["Analysis"])
async def analyze_transcript(
    request: AnalysisRequest,
    background_tasks: BackgroundTasks,
    _: None = Depends(verify_api_key),
):

    job_id = request.meeting_id or str(uuid.uuid4())
    job = JobStatus(
        job_id=job_id,
        status="queued",
        progress=0.0,
        message="Transcript analysis queued.",
        created_at=datetime.utcnow().isoformat(),
    )
    jobs[job_id] = job

    background_tasks.add_task(
        process_transcript_job,
        job_id=job_id,
        transcript_dict=request.transcript,
    )
    return job

@app.get("/jobs/{job_id}", response_model=JobStatus, tags=["Jobs"])
async def get_job_status(job_id: str, _: None = Depends(verify_api_key)):

    _validate_job_id(job_id)
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    return jobs[job_id]

@app.get("/results/{job_id}", tags=["Results"])
async def get_full_results(job_id: str, _: None = Depends(verify_api_key)):

    _validate_job_id(job_id)

    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    job = jobs[job_id]
    if job.status != "completed":
        raise HTTPException(
            status_code=202,
            detail=f"Job not yet complete. Current status: {job.status} ({job.progress*100:.0f}%)"
        )

    if job_id in results:
        return JSONResponse(content=results[job_id])

    result_path = Path(config.RESULTS_DIR) / f"{job_id}.json"
    if result_path.exists():
        with open(result_path) as f:
            return JSONResponse(content=json.load(f))

    raise HTTPException(status_code=404, detail="Results not found")

@app.get("/results/{job_id}/download", tags=["Results"])
async def download_results(job_id: str, _: None = Depends(verify_api_key)):

    _validate_job_id(job_id)
    result_path = (Path(config.RESULTS_DIR) / f"{job_id}.json").resolve()
    results_dir = Path(config.RESULTS_DIR).resolve()
    if not str(result_path).startswith(str(results_dir)):
        raise HTTPException(status_code=400, detail="Invalid job ID")
    if not result_path.exists():
        raise HTTPException(status_code=404, detail="Results file not found")
    return FileResponse(
        path=str(result_path),
        media_type="application/json",
        filename=f"meeting_analysis_{job_id}.json",
    )

@app.get("/summary/{job_id}", response_model=MeetingSummaryResponse, tags=["Results"])
async def get_summary(job_id: str, _: None = Depends(verify_api_key)):

    _check_completed(job_id)
    data = results.get(job_id, {})
    analysis = data.get("analysis", {})

    return MeetingSummaryResponse(
        meeting_id=analysis.get("meeting_id", job_id),
        overall_summary=analysis.get("overall_summary", ""),
        key_topics=analysis.get("key_topics", []),
        meeting_sentiment=analysis.get("meeting_sentiment", "neutral"),
        dominant_emotion=analysis.get("dominant_emotion", "neutral"),
        total_duration=analysis.get("total_duration", 0),
        num_speakers=len(analysis.get("speaker_profiles", {})),
        num_action_items=len(analysis.get("all_action_items", [])),
    )

@app.get("/speakers/{job_id}", tags=["Results"])
async def get_speaker_profiles(job_id: str, _: None = Depends(verify_api_key)):

    _check_completed(job_id)
    data = results.get(job_id, {})
    return data.get("analysis", {}).get("speaker_profiles", {})

@app.get("/action-items/{job_id}", tags=["Results"])
async def get_action_items(job_id: str, _: None = Depends(verify_api_key)):

    _check_completed(job_id)
    data = results.get(job_id, {})
    items = data.get("analysis", {}).get("all_action_items", [])
    return {"job_id": job_id, "count": len(items), "action_items": items}

@app.get("/transcript/{job_id}", tags=["Results"])
async def get_transcript(
    job_id: str,
    speaker: Optional[str] = None,
    language: Optional[str] = None,
    include_metadata: bool = False,
    _: None = Depends(verify_api_key),
):

    _check_completed(job_id)
    data = results.get(job_id, {})
    segments = data.get("transcript", {}).get("segments", [])

    if speaker:
        segments = [s for s in segments if s.get("speaker_id") == speaker]
    if language:
        segments = [s for s in segments if s.get("language") == language]

    if not include_metadata:
        keys = ["speaker_id", "start", "end", "text", "language",
                "emotion", "sentiment_score", "is_interruption", "is_code_switch"]
        segments = [{k: s.get(k) for k in keys} for s in segments]

    return {
        "job_id": job_id,
        "count": len(segments),
        "filters": {"speaker": speaker, "language": language},
        "segments": segments,
    }

@app.get("/analytics/{job_id}", tags=["Results"])
async def get_analytics(job_id: str, _: None = Depends(verify_api_key)):

    _check_completed(job_id)
    data = results.get(job_id, {})
    return data.get("analysis", {}).get("conversational_analytics", {})

@app.delete("/jobs/{job_id}", tags=["Jobs"])
async def delete_job(job_id: str, _: None = Depends(verify_api_key)):

    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    del jobs[job_id]
    results.pop(job_id, None)

    result_path = Path(config.RESULTS_DIR) / f"{job_id}.json"
    result_path.unlink(missing_ok=True)

    return {"message": f"Job {job_id} deleted."}

@app.get("/jobs", tags=["Jobs"])
async def list_jobs(
    status_filter: Optional[str] = None,
    limit: int = 50,
    _: None = Depends(verify_api_key),
):

    job_list = list(jobs.values())
    if status_filter:
        job_list = [j for j in job_list if j.status == status_filter]
    return {
        "total": len(job_list),
        "jobs": job_list[:limit],
    }


@app.websocket("/ws/progress/{job_id}")
async def websocket_progress(websocket: WebSocket, job_id: str, api_key: Optional[str] = Query(None)):

    if not config.API_KEY or not api_key or not _constant_time_compare(api_key, config.API_KEY):
        await websocket.close(code=4401, reason="Invalid or missing API key")
        return
    _validate_job_id(job_id)
    await websocket.accept()

    if job_id not in ws_connections:
        ws_connections[job_id] = []
    ws_connections[job_id].append(websocket)

    if job_id in jobs:
        job = jobs[job_id]
        await websocket.send_text(json.dumps({
            "job_id": job_id,
            "progress": job.progress,
            "message": job.message,
            "status": job.status,
        }))

    try:
        while True:
            if job_id in jobs and jobs[job_id].status in ("completed", "failed"):
                await websocket.send_text(json.dumps({
                    "job_id": job_id,
                    "progress": 1.0 if jobs[job_id].status == "completed" else -1,
                    "status": jobs[job_id].status,
                    "message": jobs[job_id].message,
                }))
                break
            await asyncio.sleep(1.0)

    except WebSocketDisconnect:
        logger.debug(f"WebSocket disconnected: {job_id}")
    finally:
        if job_id in ws_connections and websocket in ws_connections[job_id]:
            ws_connections[job_id].remove(websocket)

def _check_completed(job_id: str):

    if job_id not in jobs:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    job = jobs[job_id]
    if job.status == "failed":
        raise HTTPException(status_code=500, detail=f"Job failed: {job.error}")
    if job.status != "completed":
        raise HTTPException(
            status_code=202,
            detail=f"Job not complete: {job.status} ({job.progress*100:.0f}%)"
        )
    if job_id not in results:
        result_path = Path(config.RESULTS_DIR) / f"{job_id}.json"
        if result_path.exists():
            with open(result_path) as f:
                results[job_id] = json.load(f)
        else:
            raise HTTPException(status_code=404, detail="Results not available")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "06_api_server:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info",
        workers=1,   # Multiple workers would need shared job state (Redis)
    )
