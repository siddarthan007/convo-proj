# Multilingual Speaker-Aware Meeting Assistant

A **production-grade** transformer-based pipeline for analyzing meeting recordings.

## Architecture

```
Raw Audio
    │
    ▼
[01] AudioPreprocessor   ← librosa, noisereduce (denoising + VAD)
    │
    ▼
[01] SpeakerDiarizer     ← pyannote/speaker-diarization-3.1 (WavLM)
    │
    ▼
[01] MultilingualASR     ← Whisper Large-v3 (99 languages)
    │
    ▼
[01] LanguageAnalyzer    ← langdetect (code-switch detection)
    │
    ▼
[02] EmotionDetector     ← j-hartmann/emotion-english-distilroberta-base
[02] SentimentAnalyzer   ← cardiffnlp/twitter-roberta-base-sentiment-latest
[05] SpeechEmotionPipeline ← wav2vec2 + prosodic fusion
    │
    ▼
[02] MeetingSummarizer   ← facebook/bart-large-cnn (hierarchical)
[02] ActionItemExtractor ← google/flan-t5-base (few-shot)
[02] EntityExtractor     ← dslim/bert-base-NER
[02] ConversationalAnalytics ← sentence-transformers (topic drift)
    │
    ▼
[04] Gradio Web UI       ← Interactive dashboard
[06] FastAPI REST API    ← Production server with WebSocket progress
```

## Modules

| File | Description |
|------|-------------|
| `core_pipeline.py` | Audio preprocessing, speaker diarization, multilingual ASR, code-switch detection |
| `nlp_pipeline.py` | Emotion, sentiment, summarization, action items, NER, conversational analytics |
| `app.py` | CLI entry point + Gradio web UI |
| `speech_emotion.py` | Audio-level emotion recognition via Wav2Vec2 + prosodic fusion |
| `api_server.py` | FastAPI REST server with async job processing + WebSocket progress |

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env and add your HuggingFace token
```

You need a free HuggingFace token and must accept the model terms at:
- https://huggingface.co/pyannote/speaker-diarization-3.1
- https://huggingface.co/pyannote/segmentation-3.0

### 3. Run the demo (no GPU, no audio file needed)

```bash
python app.py --demo
```

### 4. Process a real meeting audio

```bash
python app.py \
  --audio path/to/meeting.wav \
  --hf_token YOUR_HF_TOKEN \
  --num_speakers 3 \
  --output ./meeting_report.json
```

### 5. Launch the Gradio Web UI

```bash
python app.py --ui --hf_token YOUR_HF_TOKEN
# Open: http://localhost:7860
```

### 6. Launch the FastAPI Server

```bash
API_KEY=$(python -c "import secrets; print(secrets.token_urlsafe(32))") \
  HF_TOKEN=your_token \
  uvicorn api_server:app --host 0.0.0.0 --port 8000

# Enable interactive docs (disabled by default)
ENABLE_DOCS=true API_KEY=your_key HF_TOKEN=your_token uvicorn api_server:app --host 0.0.0.0 --port 8000
# Docs: http://localhost:8000/docs
```

## CLI Options

```
python app.py --help

  --audio PATH        Path to meeting audio file (WAV, MP3, M4A, FLAC)
  --output PATH       Output JSON path (default: meeting_analysis.json)
  --hf_token TOKEN    HuggingFace token (or set HF_TOKEN env var)
  --num_speakers N    Number of speakers (0 = auto-detect)
  --asr_model SIZE    Whisper size: tiny/small/medium/large-v3 (default: large-v3)
  --device DEVICE     cuda / cpu / auto (default: auto)
  --demo              Run demo on synthetic multilingual transcript
  --ui                Launch Gradio web interface
```

## API Usage

```bash
# Health check
curl http://localhost:8000/health

# Process a meeting
curl -X POST http://localhost:8000/analyze \
     -H "X-API-Key: $API_KEY" \
     -F "audio=@meeting.wav" \
     -F "num_speakers=3" \
     -F "primary_language=en"

# Response: {"job_id": "abc123", "status": "queued", ...}

# Poll progress
curl -H "X-API-Key: $API_KEY" http://localhost:8000/jobs/abc123

# Get results when complete
curl -H "X-API-Key: $API_KEY" http://localhost:8000/results/abc123

# WebSocket progress (JavaScript)
const ws = new WebSocket("ws://localhost:8000/ws/progress/abc123?api_key=YOUR_KEY");
ws.onmessage = (e) => console.log(JSON.parse(e.data));
```

## Features

### Speech Processing
- ✅ **Speaker Diarization** — pyannote.audio 3.1 (WavLM backbone, AMI/VoxConverse trained)
- ✅ **Multilingual ASR** — Whisper Large-v3 (99 languages, 680k hours training)
- ✅ **Code-Switch Detection** — Sliding-window language detection
- ✅ **Audio Preprocessing** — Denoising, normalization, VAD
- ✅ **Interruption Detection** — Timeline-based overlap analysis
- ✅ **Speech Emotion** — Wav2Vec2 + prosodic feature fusion

### NLP & Understanding
- ✅ **Emotion Detection** — DistilRoBERTa (GoEmotions/ISEAR, 7 emotions)
- ✅ **Sentiment Analysis** — RoBERTa (Twitter/multilingual, -1..+1 score)
- ✅ **Per-Speaker Summaries** — BART-large-CNN (hierarchical)
- ✅ **Meeting Summary** — BART abstractive meeting abstract
- ✅ **Action Item Extraction** — Flan-T5 + rule-based patterns + deadline extraction
- ✅ **Named Entity Recognition** — BERT-NER (persons, orgs, locations)
- ✅ **Speaker Profiles** — Talk time, sentiment trend, emotion distribution

### Analytics
- ✅ **Talk Time Distribution** — Per-speaker with silence analysis
- ✅ **Turn-Taking Patterns** — Monologue detection, turn frequency
- ✅ **Interruption Network** — Who interrupts whom graph
- ✅ **Topic Drift** — Semantic similarity between conversation windows
- ✅ **Engagement Score** — Multi-factor engagement per speaker
- ✅ **Code-Switch Stats** — Per-speaker multilingual frequency


## Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| GPU VRAM | 8GB | 16GB+ |
| RAM | 16GB | 32GB |
| Disk | 20GB (models) | 50GB |
| GPU | Any CUDA | A100/RTX 3090+ |

**CPU mode**: Supported via `--device cpu`. Whisper uses int8, significantly slower.

## Output Format

```json
{
  "meeting_id": "demo_standup_2024",
  "overall_summary": "...",
  "meeting_sentiment": "positive",
  "dominant_emotion": "neutral",
  "all_action_items": [
    {"text": "...", "assignee": "SPEAKER_00", "priority": "high", "deadline": "end of day"}
  ],
  "speaker_profiles": {
    "SPEAKER_00": {
      "stats": {"talk_time_percentage": 40.1, "word_count": 312, ...},
      "emotion": {"dominant": "neutral", "avg_sentiment": 0.24},
      "summary": "...",
      "action_items": [...]
    }
  },
  "conversational_analytics": {
    "talk_time": {...},
    "turn_taking": {...},
    "interruption_network": {...},
    "engagement_scores": {"SPEAKER_00": 72.5, ...},
    "code_switch_stats": {...}
  }
}
```
