

import os
import json
import warnings
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional
import time

import numpy as np
import torch
import torchaudio
import librosa
import soundfile as sf
import noisereduce as nr
from pydub import AudioSegment

import whisperx
from whisperx.diarize import DiarizationPipeline, assign_word_speakers

from langdetect import detect, detect_langs, DetectorFactory
from langdetect.lang_detect_exception import LangDetectException

from loguru import logger
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from transformers import logging as transformers_logging
transformers_logging.set_verbosity_error()
logging.getLogger("transformers.modeling_utils").setLevel(logging.ERROR)

DetectorFactory.seed = 42  # reproducibility
warnings.filterwarnings("ignore")

console = Console()

@dataclass
class SpeakerSegment:

    speaker_id: str
    start: float           # seconds
    end: float             # seconds
    text: str
    language: str
    language_confidence: float
    is_code_switch: bool = False
    code_switch_languages: list = field(default_factory=list)
    audio_features: Optional[dict] = None  # pitch, energy, speaking_rate
    emotion: Optional[str] = None
    emotion_confidence: Optional[float] = None
    sentiment_score: Optional[float] = None  # -1..1
    is_interruption: bool = False
    interrupted_speaker: Optional[str] = None

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def word_count(self) -> int:
        return len(self.text.split())

    @property
    def speaking_rate_wpm(self) -> float:
        return (self.word_count / self.duration) * 60 if self.duration > 0 else 0

    def to_dict(self) -> dict:
        return {
            "speaker_id": self.speaker_id,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "duration": round(self.duration, 3),
            "text": self.text,
            "language": self.language,
            "language_confidence": round(self.language_confidence, 3),
            "is_code_switch": self.is_code_switch,
            "code_switch_languages": self.code_switch_languages,
            "word_count": self.word_count,
            "speaking_rate_wpm": round(self.speaking_rate_wpm, 1),
            "emotion": self.emotion,
            "emotion_confidence": self.emotion_confidence,
            "sentiment_score": self.sentiment_score,
            "is_interruption": self.is_interruption,
            "interrupted_speaker": self.interrupted_speaker,
        }

@dataclass
class MeetingTranscript:

    meeting_id: str
    audio_path: str
    total_duration: float
    segments: list[SpeakerSegment] = field(default_factory=list)
    speakers: list[str] = field(default_factory=list)
    dominant_language: str = "en"
    languages_detected: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    def get_speaker_segments(self, speaker_id: str) -> list[SpeakerSegment]:
        return [s for s in self.segments if s.speaker_id == speaker_id]

    def get_speaker_text(self, speaker_id: str) -> str:
        return " ".join(s.text for s in self.get_speaker_segments(speaker_id))

    def to_dict(self) -> dict:
        return {
            "meeting_id": self.meeting_id,
            "audio_path": self.audio_path,
            "total_duration": round(self.total_duration, 2),
            "speakers": self.speakers,
            "dominant_language": self.dominant_language,
            "languages_detected": self.languages_detected,
            "metadata": self.metadata,
            "segments": [s.to_dict() for s in self.segments],
        }

class AudioPreprocessor:

    TARGET_SR = 16000

    def __init__(self, denoise: bool = True, normalize: bool = True):
        self.denoise = denoise
        self.normalize = normalize

    def load(self, audio_path: str) -> tuple[np.ndarray, int]:

        path = Path(audio_path)
        if path.suffix.lower() in [".mp3", ".m4a", ".ogg", ".flac", ".wav"]:
            waveform, sr = librosa.load(audio_path, sr=self.TARGET_SR, mono=True)
        else:
            raise ValueError(f"Unsupported audio format: {path.suffix}")
        return waveform, sr

    def preprocess(self, audio_path: str, output_path: Optional[str] = None) -> str:

        print(f"fixing up audio: {audio_path}")

        waveform, sr = self.load(audio_path)

        if self.denoise:
            logger.debug("Applying spectral noise reduction...")
            noise_sample = waveform[:sr // 2]
            waveform = nr.reduce_noise(
                y=waveform,
                sr=sr,
                y_noise=noise_sample,
                prop_decrease=0.75,
                stationary=False,
            )

        if self.normalize:
            peak = np.max(np.abs(waveform))
            if peak > 0:
                waveform = waveform / peak * 0.707

        if output_path is None:
            output_path = str(Path(audio_path).with_suffix(".clean.wav"))

        sf.write(output_path, waveform, sr, subtype="PCM_16")
        logger.info(f"Clean audio saved: {output_path} ({len(waveform)/sr:.1f}s)")
        return output_path

    @staticmethod
    def extract_audio_features(
        waveform: np.ndarray, sr: int, start: float, end: float
    ) -> dict:

        start_sample = int(start * sr)
        end_sample = int(end * sr)
        segment = waveform[start_sample:end_sample]

        if len(segment) < sr * 0.05:  # Skip very short segments
            return {}

        features = {}

        try:
            f0, voiced_flag, _ = librosa.pyin(
                segment, fmin=50, fmax=500, sr=sr, frame_length=2048
            )
            voiced_f0 = f0[voiced_flag]
            features["pitch_mean_hz"] = float(np.nanmean(voiced_f0)) if len(voiced_f0) > 0 else 0.0
            features["pitch_std_hz"] = float(np.nanstd(voiced_f0)) if len(voiced_f0) > 0 else 0.0
            features["pitch_range_hz"] = float(np.nanmax(voiced_f0) - np.nanmin(voiced_f0)) if len(voiced_f0) > 0 else 0.0
        except Exception as e:
            logger.debug(f"Pitch extraction failed for segment {start:.1f}-{end:.1f}s: {e}")
            features["pitch_mean_hz"] = 0.0
            features["pitch_std_hz"] = 0.0
            features["pitch_range_hz"] = 0.0

        rms = librosa.feature.rms(y=segment, frame_length=512, hop_length=256)[0]
        features["energy_mean"] = float(np.mean(rms))
        features["energy_std"] = float(np.std(rms))

        spectral_centroid = librosa.feature.spectral_centroid(y=segment, sr=sr)[0]
        features["spectral_centroid_mean"] = float(np.mean(spectral_centroid))

        zcr = librosa.feature.zero_crossing_rate(segment)[0]
        features["zcr_mean"] = float(np.mean(zcr))

        return features


class SpeakerDiarizer:

    def __init__(
        self,
        hf_token: str,
        num_speakers: Optional[int] = None,
        min_speakers: int = 1,
        max_speakers: int = 8,
        device: str = "auto",
    ):
        self.num_speakers = num_speakers
        self.min_speakers = min_speakers
        self.max_speakers = max_speakers

        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        logger.info(f"Loading WhisperX diarization pipeline on {self.device}...")
        self.pipeline = DiarizationPipeline(
            token=hf_token,
            device=self.device,
        )
        print("Done loading diarization pipeline")

    def diarize(self, audio):
        """
        Run speaker diarization via WhisperX.
        Returns the raw diarization result suitable for
        whisperx.assign_word_speakers().
        """
        logger.info("Running speaker diarization...")
        start_time = time.time()

        kwargs = {}
        if self.num_speakers:
            kwargs["num_speakers"] = self.num_speakers
        else:
            kwargs["min_speakers"] = self.min_speakers
            kwargs["max_speakers"] = self.max_speakers

        result = self.pipeline(audio, **kwargs)

        elapsed = time.time() - start_time
        logger.info(f"Diarization done in {elapsed:.1f}s")
        return result


class MultilingualASR:

    WHISPER_LANGUAGES = {
        "en": "English", "zh": "Chinese", "de": "German", "es": "Spanish",
        "ru": "Russian", "ko": "Korean", "fr": "French", "ja": "Japanese",
        "pt": "Portuguese", "tr": "Turkish", "pl": "Polish", "ca": "Catalan",
        "nl": "Dutch", "ar": "Arabic", "sv": "Swedish", "it": "Italian",
        "id": "Indonesian", "hi": "Hindi", "fi": "Finnish", "vi": "Vietnamese",
        "he": "Hebrew", "uk": "Ukrainian", "el": "Greek", "ms": "Malay",
        "cs": "Czech", "ro": "Romanian", "da": "Danish", "hu": "Hungarian",
        "ta": "Tamil", "no": "Norwegian", "th": "Thai", "ur": "Urdu",
        "hr": "Croatian", "bg": "Bulgarian", "lt": "Lithuanian", "la": "Latin",
        "mi": "Maori", "ml": "Malayalam", "cy": "Welsh", "sk": "Slovak",
        "te": "Telugu", "fa": "Persian", "lv": "Latvian", "bn": "Bengali",
        "sr": "Serbian", "az": "Azerbaijani", "sl": "Slovenian", "kn": "Kannada",
        "et": "Estonian", "mk": "Macedonian", "br": "Breton", "eu": "Basque",
        "is": "Icelandic", "hy": "Armenian", "ne": "Nepali", "mn": "Mongolian",
        "bs": "Bosnian", "kk": "Kazakh", "sq": "Albanian", "sw": "Swahili",
        "gl": "Galician", "mr": "Marathi", "pa": "Punjabi", "si": "Sinhala",
        "km": "Khmer", "sn": "Shona", "yo": "Yoruba", "so": "Somali",
        "af": "Afrikaans", "oc": "Occitan", "ka": "Georgian", "be": "Belarusian",
        "tg": "Tajik", "sd": "Sindhi", "gu": "Gujarati", "am": "Amharic",
        "yi": "Yiddish", "lo": "Lao", "uz": "Uzbek", "fo": "Faroese",
        "ht": "Haitian Creole", "ps": "Pashto", "tk": "Turkmen", "nn": "Nynorsk",
        "mt": "Maltese", "sa": "Sanskrit", "lb": "Luxembourgish", "my": "Myanmar",
        "bo": "Tibetan", "tl": "Tagalog", "mg": "Malagasy", "as": "Assamese",
        "tt": "Tatar", "haw": "Hawaiian", "ln": "Lingala", "ha": "Hausa",
        "ba": "Bashkir", "jw": "Javanese", "su": "Sundanese",
    }

    def __init__(
        self,
        model_size: str = "large-v3",
        device: str = "auto",
        compute_type: str = "float16",
        language: Optional[str] = None,  # None = auto-detect
        batch_size: int = 4,
    ):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = device
        self.language = language
        self.batch_size = batch_size
        self.model_size = model_size
        self.compute_type = compute_type
        logger.info(f"Loading WhisperX {model_size} on {device} ({compute_type})...")

        self.model = whisperx.load_model(
            model_size,
            device,
            compute_type=compute_type,
            download_root=os.path.expanduser("~/.cache/whisper"),
        )
        logger.info("WhisperX model loaded ✓")

    def unload(self):
        """Free ASR model from GPU memory."""
        del self.model
        self.model = None
        if self.device == "cuda":
            import gc
            gc.collect()
            torch.cuda.empty_cache()
        logger.info("WhisperX ASR model unloaded from GPU ✓")

    def transcribe(self, audio_path: str) -> tuple[dict, np.ndarray]:
        """
        Transcribe full audio using WhisperX batched inference.
        Supports dynamic fallback to smaller batch sizes on CUDA Out Of Memory.
        Returns (result_dict, audio_ndarray).
        """
        audio = whisperx.load_audio(audio_path)
        
        current_batch_size = self.batch_size
        while current_batch_size >= 1:
            try:
                logger.info(f"Running WhisperX transcription (batch_size={current_batch_size})...")
                result = self.model.transcribe(
                    audio,
                    batch_size=current_batch_size,
                    language=self.language,
                )
                return result, audio
            except RuntimeError as e:
                is_oom = "out of memory" in str(e).lower() or "oom" in str(e).lower()
                if is_oom and self.device == "cuda" and current_batch_size > 1:
                    logger.warning(
                        f"CUDA Out of Memory with batch_size={current_batch_size}. "
                        f"Clearing cache and retrying with batch_size={current_batch_size // 2}..."
                    )
                    current_batch_size //= 2
                    import gc
                    gc.collect()
                    torch.cuda.empty_cache()
                else:
                    raise e
        
        raise RuntimeError("WhisperX transcription failed due to CUDA Out of Memory, even with batch_size=1.")

    def align(self, result: dict, audio: np.ndarray) -> dict:
        """
        Run forced alignment for precise word-level timestamps.
        """
        model_a, metadata = whisperx.load_align_model(
            language_code=result["language"], device=self.device
        )
        aligned = whisperx.align(
            result["segments"], model_a, metadata, audio,
            self.device, return_char_alignments=False,
        )
        del model_a
        if self.device == "cuda":
            torch.cuda.empty_cache()
        return aligned

from transformers import pipeline

class LanguageAnalyzer:

    MIN_CHARS = 15
    CHUNK_SIZE = 8

    def __init__(self, primary_language: Optional[str] = None, device: str = "cpu"):
        self.primary_language = primary_language
        
        if device == "auto":
            self.device = 0 if torch.cuda.is_available() else -1
        elif isinstance(device, int):
            self.device = device
        elif isinstance(device, str):
            if device.startswith("cuda"):
                self.device = 0
            elif device == "cpu":
                self.device = -1
            else:
                self.device = -1
        else:
            self.device = 0 if device.type == "cuda" else -1
        
        logger.info("Loading XLM-R model for Code-Switch Detection...")
        try:
            self.xlm_model = pipeline(
                "text-classification",
                model="papluca/xlm-roberta-base-language-detection",
                device=self.device,
                truncation=True,
                max_length=512
            )
            logger.info("XLM-R Code-Switch model loaded ✓")
        except Exception as e:
            logger.error(f"Failed to load XLM-R: {e}.")
            self.xlm_model = None

    def detect_language(self, text: str) -> tuple[str, float]:

        if len(text.strip()) < self.MIN_CHARS:
            return self.primary_language or "en", 0.5

        if self.xlm_model:
            try:
                res = self.xlm_model(text[:512])[0]
                return res["label"], res["score"]
            except Exception as e:
                logger.error(f"XLM-R detection failed: {e}")
                return self.primary_language or "en", 0.5
                
        return self.primary_language or "en", 0.5

    def detect_code_switch(self, text: str) -> tuple[bool, list[str]]:

        words = text.split()
        if len(words) < self.CHUNK_SIZE * 2:
            lang, _ = self.detect_language(text)
            return False, [lang]

        detected_langs = set()
        chunk_langs = []

        for i in range(0, len(words), self.CHUNK_SIZE):
            chunk = " ".join(words[i:i + self.CHUNK_SIZE])
            if len(chunk) >= self.MIN_CHARS:
                lang, conf = self.detect_language(chunk)
                if conf > 0.6:
                    detected_langs.add(lang)
                    chunk_langs.append(lang)

        is_switch = len(detected_langs) > 1
        return is_switch, list(detected_langs)

    def analyze(self, text: str) -> dict:

        lang, conf = self.detect_language(text)
        is_switch, langs = self.detect_code_switch(text)

        return {
            "language": lang,
            "language_confidence": conf,
            "is_code_switch": is_switch,
            "code_switch_languages": langs if is_switch else [lang],
            "language_name": MultilingualASR.WHISPER_LANGUAGES.get(lang, lang),
        }

class MeetingPipeline:

    INTERRUPTION_GAP_THRESHOLD = 0.3

    def __init__(
        self,
        hf_token: str,
        asr_model: str = "large-v3",
        num_speakers: Optional[int] = None,
        device: str = "auto",
    ):
        self.hf_token = hf_token
        self.num_speakers = num_speakers
        self.device = device

        self.preprocessor = AudioPreprocessor(denoise=True, normalize=True)
        self.asr = MultilingualASR(model_size=asr_model, device=device)
        self.lang_analyzer = LanguageAnalyzer(device=device)

        self.diarizer = None

        print("Meeting pipeline ready to go")

    def _detect_interruptions_inplace(self, segments: list[SpeakerSegment]):
        """Mark interruptions directly on SpeakerSegment objects."""
        for i in range(1, len(segments)):
            prev = segments[i - 1]
            curr = segments[i]
            if prev.speaker_id != curr.speaker_id:
                gap = curr.start - prev.end
                if gap < self.INTERRUPTION_GAP_THRESHOLD:
                    curr.is_interruption = True
                    curr.interrupted_speaker = prev.speaker_id

    def process(
        self,
        audio_path: str,
        meeting_id: Optional[str] = None,
        primary_language: Optional[str] = None,
    ) -> MeetingTranscript:

        if torch.cuda.is_available():
            import gc
            gc.collect()
            torch.cuda.empty_cache()

        if meeting_id is None:
            meeting_id = Path(audio_path).stem

        console.rule(f"[bold blue]Processing Meeting: {meeting_id}")

        with console.status("[bold green]Step 1/5: Preprocessing audio..."):
            clean_path = self.preprocessor.preprocess(audio_path)
            waveform_np, sr = librosa.load(clean_path, sr=16000, mono=True)
            total_duration = len(waveform_np) / sr

        with console.status("[bold green]Step 2/5: Transcribing audio (WhisperX batched)..."):
            if primary_language:
                self.asr.language = primary_language
            result, audio = self.asr.transcribe(clean_path)
            detected_language = result["language"]
            logger.info(f"Detected language: {detected_language}")

        with console.status("[bold green]Step 3/5: Aligning words..."):
            result = self.asr.align(result, audio)

        self.asr.unload()

        with console.status("[bold green]Step 4/5: Diarizing speakers..."):
            if self.diarizer is None:
                self.diarizer = SpeakerDiarizer(
                    hf_token=self.hf_token,
                    num_speakers=self.num_speakers,
                    device=self.device,
                )
            diarize_result = self.diarizer.diarize(audio)

        console.print("[bold green]Step 5/5: Assigning speakers & building segments...")
        result = assign_word_speakers(diarize_result, result)

        speaker_segments: list[SpeakerSegment] = []
        all_languages = {}

        for seg in result["segments"]:
            text = seg.get("text", "").strip()
            if not text:
                continue

            speaker = seg.get("speaker", "UNKNOWN")
            start = seg.get("start", 0.0)
            end = seg.get("end", 0.0)

            lang_info = self.lang_analyzer.analyze(text)

            audio_feats = AudioPreprocessor.extract_audio_features(
                waveform_np, sr, start, end
            )

            lang = lang_info["language"]
            all_languages[lang] = all_languages.get(lang, 0) + len(text)

            sp_seg = SpeakerSegment(
                speaker_id=speaker,
                start=start,
                end=end,
                text=text,
                language=lang,
                language_confidence=lang_info["language_confidence"],
                is_code_switch=lang_info["is_code_switch"],
                code_switch_languages=lang_info["code_switch_languages"],
                audio_features=audio_feats,
            )
            speaker_segments.append(sp_seg)

        self._detect_interruptions_inplace(speaker_segments)

        speakers = sorted(list({s.speaker_id for s in speaker_segments}))
        dominant_language = max(all_languages, key=all_languages.get) if all_languages else "en"

        transcript = MeetingTranscript(
            meeting_id=meeting_id,
            audio_path=audio_path,
            total_duration=total_duration,
            segments=speaker_segments,
            speakers=speakers,
            dominant_language=dominant_language,
            languages_detected=list(all_languages.keys()),
            metadata={
                "clean_audio_path": clean_path,
                "asr_model": "whisperx-large-v3",
                "diarization_model": "pyannote/speaker-diarization-3.1",
                "num_segments": len(speaker_segments),
                "whisperx_detected_language": detected_language,
            },
        )

        self._print_summary_table(transcript)
        return transcript

    def _print_summary_table(self, transcript: MeetingTranscript):

        table = Table(title=f"[bold]Meeting: {transcript.meeting_id}", show_lines=True)
        table.add_column("Speaker", style="cyan")
        table.add_column("Segments", justify="right")
        table.add_column("Words", justify="right")
        table.add_column("Talk Time", justify="right")
        table.add_column("Languages")
        table.add_column("Interruptions", justify="right")

        for spk in transcript.speakers:
            segs = transcript.get_speaker_segments(spk)
            total_time = sum(s.duration for s in segs)
            langs = list({s.language for s in segs})
            interruptions = sum(1 for s in segs if s.is_interruption)
            words = sum(s.word_count for s in segs)
            table.add_row(
                spk,
                str(len(segs)),
                str(words),
                f"{total_time:.1f}s",
                ", ".join(langs),
                str(interruptions),
            )

        console.print(table)
        console.print(
            f"\n[bold]Duration:[/] {transcript.total_duration:.1f}s  "
            f"[bold]Language:[/] {transcript.dominant_language}  "
            f"[bold]Segments:[/] {len(transcript.segments)}"
        )

    def save_transcript(self, transcript: MeetingTranscript, output_path: str):

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(transcript.to_dict(), f, ensure_ascii=False, indent=2)
        logger.info(f"Transcript saved: {output_path}")
