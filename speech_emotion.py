

import os
import warnings
import logging
import numpy as np
import torch
import librosa
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, field

from loguru import logger

from transformers import logging as transformers_logging
transformers_logging.set_verbosity_error()
logging.getLogger("transformers.modeling_utils").setLevel(logging.ERROR)

warnings.filterwarnings("ignore")


@dataclass
class SpeechEmotionResult:

    audio_emotion: str          # From SpeechBrain model
    audio_confidence: float
    audio_probs: dict = field(default_factory=dict)

    text_emotion: Optional[str] = None     # From Module 2
    text_confidence: Optional[float] = None

    prosodic_cues: dict = field(default_factory=dict)  # pitch var, energy, rate

    fused_emotion: str = "neutral"          # Final decision
    fused_confidence: float = 0.0

    EMOTION_EMOJI = {
        "happy": "😊", "neutral": "😐", "angry": "😠",
        "sad": "😢", "fearful": "😨", "disgust": "🤢",
        "surprised": "😲", "joy": "😊", "anger": "😠",
        "fear": "😨", "sadness": "😢", "surprise": "😲",
    }

    @property
    def emoji(self) -> str:
        return self.EMOTION_EMOJI.get(self.fused_emotion, "❓")

    def to_dict(self) -> dict:
        return {
            "fused_emotion": self.fused_emotion,
            "fused_confidence": round(self.fused_confidence, 3),
            "audio_emotion": self.audio_emotion,
            "audio_confidence": round(self.audio_confidence, 3),
            "text_emotion": self.text_emotion,
            "prosodic_cues": self.prosodic_cues,
            "emoji": self.emoji,
        }

class ProsodicFeatureExtractor:

    def __init__(self, sr: int = 16000):
        self.sr = sr

    def extract(self, waveform: np.ndarray) -> dict:

        features = {}

        if len(waveform) < self.sr * 0.1:  # < 100ms
            return {"valid": False}

        try:
            f0, voiced_flag, voiced_prob = librosa.pyin(
                waveform,
                fmin=librosa.note_to_hz("C2"),   # ~65 Hz
                fmax=librosa.note_to_hz("C7"),   # ~2093 Hz
                sr=self.sr,
                frame_length=2048,
                hop_length=512,
            )
            voiced_f0 = f0[voiced_flag & (f0 > 0)]
            if len(voiced_f0) > 5:
                features["f0_mean"] = float(np.mean(voiced_f0))
                features["f0_std"] = float(np.std(voiced_f0))
                features["f0_range"] = float(np.max(voiced_f0) - np.min(voiced_f0))
                features["f0_slope"] = float(np.polyfit(
                    np.arange(len(voiced_f0)), voiced_f0, 1
                )[0])  # Rising = question/surprise
                features["voiced_fraction"] = float(voiced_flag.sum() / len(voiced_flag))
            else:
                features.update({"f0_mean": 0.0, "f0_std": 0.0, "f0_range": 0.0,
                                  "f0_slope": 0.0, "voiced_fraction": 0.0})
        except Exception as e:
            logger.debug(f"Prosodic F0 extraction failed: {e}")
            features.update({"f0_mean": 0.0, "f0_std": 0.0, "f0_range": 0.0,
                              "f0_slope": 0.0, "voiced_fraction": 0.0})

        rms = librosa.feature.rms(y=waveform, frame_length=512, hop_length=256)[0]
        features["energy_mean"] = float(np.mean(rms))
        features["energy_std"] = float(np.std(rms))
        features["energy_max"] = float(np.max(rms))
        features["energy_dynamic_range_db"] = float(
            20 * np.log10(features["energy_max"] / (features["energy_mean"] + 1e-8) + 1e-8)
        )

        zcr = librosa.feature.zero_crossing_rate(waveform)[0]
        features["zcr_mean"] = float(np.mean(zcr))

        onset_env = librosa.onset.onset_strength(y=waveform, sr=self.sr)
        onsets = librosa.onset.onset_detect(
            onset_envelope=onset_env, sr=self.sr, backtrack=False
        )
        duration_s = len(waveform) / self.sr
        features["syllable_rate"] = float(len(onsets) / max(duration_s, 0.1))

        #  Spectral Tilt (Voice quality) 
        spec = np.abs(librosa.stft(waveform))
        freq_bins = librosa.fft_frequencies(sr=self.sr, n_fft=2048)
        low_energy = spec[freq_bins < 1000, :].mean()
        high_energy = spec[freq_bins >= 1000, :].mean()
        features["spectral_tilt"] = float(
            20 * np.log10((high_energy + 1e-8) / (low_energy + 1e-8))
        )

        mfccs = librosa.feature.mfcc(y=waveform, sr=self.sr, n_mfcc=13)
        for i, coeff in enumerate(mfccs):
            features[f"mfcc_{i}_mean"] = float(np.mean(coeff))
            features[f"mfcc_{i}_std"] = float(np.std(coeff))

        features["valid"] = True
        features["duration_seconds"] = duration_s
        return features

    def infer_emotion_from_prosody(self, features: dict) -> tuple[str, float]:

        if not features.get("valid", False):
            return "neutral", 0.3

        f0_std = features.get("f0_std", 0)
        energy_mean = features.get("energy_mean", 0)
        syllable_rate = features.get("syllable_rate", 0)
        f0_mean = features.get("f0_mean", 150)  # avg human voice ~150Hz

        scores = {
            "angry":    0.0,
            "sad":      0.0,
            "happy":    0.0,
            "fearful":  0.0,
            "neutral":  0.5,  # default prior
        }

        if energy_mean > 0.08 and f0_std > 50 and syllable_rate > 5:
            scores["angry"] += 0.4
            scores["neutral"] -= 0.2

        if energy_mean < 0.03 and f0_mean < 130 and syllable_rate < 3:
            scores["sad"] += 0.4
            scores["neutral"] -= 0.2

        if f0_mean > 200 and features.get("f0_slope", 0) > 0 and energy_mean > 0.04:
            scores["happy"] += 0.35

        if f0_mean > 220 and features.get("zcr_mean", 0) > 0.15:
            scores["fearful"] += 0.3

        best = max(scores, key=scores.get)
        confidence = min(0.85, scores[best])
        return best, confidence


class SpeechBrainEmotionClassifier:

    MODEL_NAME = "speechbrain/emotion-recognition-wav2vec2-IEMOCAP"

    LABEL_MAP = {
        "neu": "neutral",
        "ang": "angry",
        "hap": "happy",
        "sad": "sad",
        "exc": "happy",    # excited → happy
        "fru": "angry",    # frustrated → angry
        "dis": "disgust",
    }

    def __init__(self, device: str = "auto", use_gpu: bool = None):
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model = None
        self._load_model()

    def _load_model(self):

        try:
            from speechbrain.pretrained import EncoderClassifier
            logger.info(f"Loading SpeechBrain emotion model: {self.MODEL_NAME}")
            self.model = EncoderClassifier.from_hparams(
                source=self.MODEL_NAME,
                run_opts={"device": self.device},
                savedir=str(Path.home() / ".cache" / "speechbrain" / "emotion"),
            )
            logger.info("SpeechBrain emotion model loaded ✓")
        except ImportError:
            logger.warning("SpeechBrain not installed. Using prosodic-only emotion.")
            self.model = None
        except Exception as e:
            logger.warning(f"SpeechBrain load failed ({e}). Using prosodic-only emotion.")
            self.model = None

    def classify(self, waveform: np.ndarray, sr: int = 16000) -> dict:

        if self.model is None:
            return {"label": "neutral", "confidence": 0.5, "all_probs": {"neutral": 0.5}}

        if sr != 16000:
            waveform = librosa.resample(waveform, orig_sr=sr, target_sr=16000)

        waveform_tensor = torch.tensor(waveform).unsqueeze(0).float()
        if self.device == "cuda":
            waveform_tensor = waveform_tensor.cuda()

        try:
            with torch.no_grad():
                out_prob, score, index, text_lab = self.model.classify_batch(waveform_tensor)

            probs = out_prob.squeeze(0).cpu().numpy()
            labels = self.model.hparams.label_encoder.decode_ndim(
                np.arange(len(probs))
            )

            prob_dict = {}
            for lbl, prob in zip(labels, probs):
                mapped = self.LABEL_MAP.get(lbl, lbl)
                prob_dict[mapped] = prob_dict.get(mapped, 0) + float(prob)

            best_label = max(prob_dict, key=prob_dict.get)
            return {
                "label": best_label,
                "confidence": prob_dict[best_label],
                "all_probs": prob_dict,
            }

        except Exception as e:
            logger.warning(f"SpeechBrain inference error: {e}")
            return {"label": "neutral", "confidence": 0.5, "all_probs": {"neutral": 0.5}}

class Wav2Vec2EmotionClassifier:

    MODEL_NAME = "superb/wav2vec2-base-superb-er"

    LABEL_MAP = {
        "angry": "angry",
        "calm": "neutral",
        "disgust": "disgust",
        "fearful": "fearful",
        "happy": "happy",
        "neutral": "neutral",
        "sad": "sad",
        "surprised": "surprised",
        "LABEL_0": "neutral",
        "LABEL_1": "happy",
        "LABEL_2": "angry",
        "LABEL_3": "sad",
        "neu": "neutral",
        "hap": "happy",
        "ang": "angry",
        "sad": "sad",
    }

    def __init__(self, device: str = "auto"):
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        if self.device == "cuda" or (isinstance(self.device, int) and self.device >= 0):
            pipeline_device = 0
        elif isinstance(self.device, str) and self.device.startswith("cuda"):
            pipeline_device = 0
        elif isinstance(self.device, torch.device) and self.device.type == "cuda":
            pipeline_device = 0
        else:
            pipeline_device = -1

        logger.info(f"Loading Wav2Vec2 emotion model: {self.MODEL_NAME}")
        try:
            from transformers import pipeline as hf_pipeline
            self.classifier = hf_pipeline(
                "audio-classification",
                model=self.MODEL_NAME,
                device=pipeline_device,
                return_all_scores=True,
            )
            logger.info("Wav2Vec2 emotion model loaded ✓")
        except Exception as e:
            logger.warning(f"Wav2Vec2 emotion load failed: {e}")
            self.classifier = None

    def classify(self, waveform: np.ndarray, sr: int = 16000) -> dict:
        if self.classifier is None:
            return {"label": "neutral", "confidence": 0.5, "all_probs": {"neutral": 0.5}}

        if sr != 16000:
            waveform = librosa.resample(waveform, orig_sr=sr, target_sr=16000)

        try:
            results = self.classifier({"raw": waveform, "sampling_rate": 16000})[0]
            all_probs = {r["label"]: r["score"] for r in results}
            best = max(results, key=lambda x: x["score"])
            mapped_label = self.LABEL_MAP.get(best["label"], best["label"])
            return {
                "label": mapped_label,
                "confidence": best["score"],
                "all_probs": all_probs,
            }
        except Exception as e:
            logger.warning(f"Wav2Vec2 emotion inference error: {e}")
            return {"label": "neutral", "confidence": 0.5, "all_probs": {"neutral": 0.5}}


class MultimodalEmotionFusion:

    CANONICAL_EMOTIONS = [
        "neutral", "angry", "happy", "sad",
        "fearful", "disgust", "surprised"
    ]

    LABEL_NORMALIZER = {
        "joy": "happy",
        "anger": "angry",
        "fear": "fearful",
        "sadness": "sad",
        "surprise": "surprised",
        "disgust": "disgust",
        "neutral": "neutral",
        "hap": "happy",
        "ang": "angry",
        "neu": "neutral",
        "sad": "sad",
        "exc": "happy",
        "fru": "angry",
        "calm": "neutral",
        "happy": "happy",
        "angry": "angry",
        "fearful": "fearful",
        "surprised": "surprised",
    }

    def __init__(
        self,
        audio_weight: float = 0.40,
        text_weight: float = 0.45,
        prosodic_weight: float = 0.15,
    ):
        self.weights = {
            "audio": audio_weight,
            "text": text_weight,
            "prosodic": prosodic_weight,
        }

    def _normalize(self, label: str) -> str:
        return self.LABEL_NORMALIZER.get(label.lower(), label.lower())

    def fuse(
        self,
        audio_result: dict,           # {label, confidence, all_probs}
        text_emotion: Optional[str],  # Label from text model
        text_confidence: Optional[float],
        prosodic_emotion: str,        # Label from prosodic rules
        prosodic_confidence: float,
    ) -> tuple[str, float]:

        score_map = {e: 0.0 for e in self.CANONICAL_EMOTIONS}

        audio_label = self._normalize(audio_result.get("label", "neutral"))
        audio_conf = audio_result.get("confidence", 0.5)
        if audio_label in score_map:
            score_map[audio_label] += self.weights["audio"] * audio_conf

        if text_emotion:
            text_label = self._normalize(text_emotion)
            text_conf = text_confidence or 0.5
            if text_label in score_map:
                score_map[text_label] += self.weights["text"] * text_conf

        prosodic_label = self._normalize(prosodic_emotion)
        if prosodic_label in score_map:
            score_map[prosodic_label] += self.weights["prosodic"] * prosodic_confidence

        best = max(score_map, key=score_map.get)
        total_weight = sum(self.weights.values())
        confidence = min(1.0, score_map[best] / total_weight)

        return best, confidence


class SpeechEmotionPipeline:

    def __init__(
        self,
        backend: str = "wav2vec2",   # "wav2vec2" or "speechbrain"
        device: str = "auto",
        audio_weight: float = 0.40,
        text_weight: float = 0.45,
        prosodic_weight: float = 0.15,
    ):
        self.prosodic = ProsodicFeatureExtractor()
        self.fusion = MultimodalEmotionFusion(
            audio_weight=audio_weight,
            text_weight=text_weight,
            prosodic_weight=prosodic_weight,
        )

        logger.info(f"Initializing speech emotion pipeline (backend={backend})")

        if backend == "speechbrain":
            self.audio_classifier = SpeechBrainEmotionClassifier(device=device)
        else:
            self.audio_classifier = Wav2Vec2EmotionClassifier(device=device)

        logger.info("Speech Emotion Pipeline ready ✓")

    def _load_segment(
        self, audio_path: str, start: float, end: float
    ) -> np.ndarray:

        waveform, _ = librosa.load(
            audio_path,
            sr=16000,
            offset=start,
            duration=end - start,
            mono=True,
        )
        return waveform

    def analyze_segment(
        self,
        audio_path: str,
        start: float,
        end: float,
        text: str = "",
        text_emotion: Optional[str] = None,
        text_emotion_conf: Optional[float] = None,
    ) -> SpeechEmotionResult:

        try:
            waveform = self._load_segment(audio_path, start, end)
        except Exception as e:
            logger.warning(f"Could not load audio segment {start:.1f}-{end:.1f}s: {e}")
            return SpeechEmotionResult(
                audio_emotion="neutral", audio_confidence=0.5,
                fused_emotion="neutral", fused_confidence=0.5,
            )

        audio_result = self.audio_classifier.classify(waveform, sr=16000)

        prosodic_feats = self.prosodic.extract(waveform)
        prosodic_emotion, prosodic_conf = self.prosodic.infer_emotion_from_prosody(prosodic_feats)

        fused_emotion, fused_conf = self.fusion.fuse(
            audio_result=audio_result,
            text_emotion=text_emotion,
            text_confidence=text_emotion_conf,
            prosodic_emotion=prosodic_emotion,
            prosodic_confidence=prosodic_conf,
        )

        return SpeechEmotionResult(
            audio_emotion=audio_result["label"],
            audio_confidence=audio_result["confidence"],
            audio_probs=audio_result.get("all_probs", {}),
            text_emotion=text_emotion,
            text_confidence=text_emotion_conf,
            prosodic_cues={
                "f0_mean": prosodic_feats.get("f0_mean", 0),
                "f0_std": prosodic_feats.get("f0_std", 0),
                "energy_mean": prosodic_feats.get("energy_mean", 0),
                "syllable_rate": prosodic_feats.get("syllable_rate", 0),
                "inferred_emotion": prosodic_emotion,
                "inferred_confidence": round(prosodic_conf, 3),
            },
            fused_emotion=fused_emotion,
            fused_confidence=fused_conf,
        )

    def analyze_meeting(
        self,
        transcript,        # MeetingTranscript from Module 1
        audio_path: str,
        update_segments: bool = True,  # Write fused emotion back to segments
    ) -> list[SpeechEmotionResult]:

        from rich.progress import Progress, SpinnerColumn, TextColumn
        from rich.console import Console

        console = Console()
        results = []

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            transient=True,
            console=console,
        ) as progress:
            task = progress.add_task(
                f"Analyzing speech emotion ({len(transcript.segments)} segments)...",
                total=len(transcript.segments)
            )

            for seg in transcript.segments:
                result = self.analyze_segment(
                    audio_path=audio_path,
                    start=seg.start,
                    end=seg.end,
                    text=seg.text,
                    text_emotion=seg.emotion,
                    text_emotion_conf=seg.emotion_confidence,
                )
                results.append(result)

                if update_segments:
                    seg.emotion = result.fused_emotion
                    seg.emotion_confidence = result.fused_confidence

                progress.advance(task)

        emotion_counts = {}
        for r in results:
            emotion_counts[r.fused_emotion] = emotion_counts.get(r.fused_emotion, 0) + 1

        logger.info(f"Speech emotion analysis complete. Distribution: {emotion_counts}")
        return results



class ToneAnalyzer:

    TONE_RULES = {
        "authoritative": {
            "f0_mean": ("low", 150),
            "energy_mean": ("high", 0.06),
            "syllable_rate": ("low", 4.0),
            "f0_std": ("low", 30),
        },
        "enthusiastic": {
            "f0_mean": ("high", 200),
            "energy_mean": ("high", 0.07),
            "syllable_rate": ("high", 5.5),
        },
        "uncertain": {
            "energy_mean": ("low", 0.03),
            "f0_std": ("high", 40),
            "syllable_rate": ("low", 3.5),
        },
        "defensive": {
            "syllable_rate": ("high", 5.0),
            "f0_std": ("high", 45),
        },
        "collaborative": {
            "f0_slope": ("positive", 0),
            "energy_mean": ("moderate", 0.05),
        },
    }

    def analyze_tone(self, prosodic_features: dict) -> tuple[str, dict]:

        if not prosodic_features.get("valid", False):
            return "neutral", {}

        scores = {tone: 0.0 for tone in self.TONE_RULES}

        for tone, rules in self.TONE_RULES.items():
            matched = 0
            total = len(rules)
            for feat, (direction, threshold) in rules.items():
                val = prosodic_features.get(feat, None)
                if val is None:
                    continue
                if direction == "high" and val > threshold:
                    matched += 1
                elif direction == "low" and val < threshold:
                    matched += 1
                elif direction == "positive" and val > 0:
                    matched += 1
                elif direction == "moderate" and abs(val - threshold) < threshold * 0.3:
                    matched += 1
            scores[tone] = matched / total

        best = max(scores, key=scores.get)
        if scores[best] < 0.4:
            return "neutral", scores
        return best, scores


def demo_speech_emotion():

    import numpy as np
    from rich.console import Console
    from rich.table import Table

    console = Console()
    console.rule("[bold blue]Speech Emotion Demo")

    sr = 16000
    demo_cases = [
        {"name": "Happy (high pitch, energetic)",  "f0": 250, "amp": 0.15, "rate": 6.0},
        {"name": "Sad (low pitch, quiet)",          "f0": 100, "amp": 0.03, "rate": 2.5},
        {"name": "Angry (mid pitch, loud, fast)",   "f0": 180, "amp": 0.20, "rate": 7.0},
        {"name": "Neutral (moderate)",              "f0": 150, "amp": 0.07, "rate": 4.0},
    ]

    prosodic = ProsodicFeatureExtractor(sr=sr)
    tone = ToneAnalyzer()

    table = Table(title="Prosodic Analysis Demo", show_lines=True)
    table.add_column("Case", style="cyan")
    table.add_column("F0 Mean (Hz)", justify="right")
    table.add_column("Energy", justify="right")
    table.add_column("Syl/s", justify="right")
    table.add_column("Inferred Emotion")
    table.add_column("Tone")

    for case in demo_cases:
        t = np.linspace(0, 2.0, int(sr * 2.0))
        vibrato = np.sin(2 * np.pi * 5 * t) * 0.05  # 5Hz vibrato
        waveform = case["amp"] * np.sin(2 * np.pi * case["f0"] * t + vibrato)
        # Add harmonics
        waveform += (case["amp"] * 0.5) * np.sin(2 * np.pi * case["f0"] * 2 * t)
        waveform += (case["amp"] * 0.25) * np.sin(2 * np.pi * case["f0"] * 3 * t)
        waveform += np.random.normal(0, 0.005, len(t))
        waveform = waveform.astype(np.float32)

        feats = prosodic.extract(waveform)
        emo_label, emo_conf = prosodic.infer_emotion_from_prosody(feats)
        tone_label, _ = tone.analyze_tone(feats)

        table.add_row(
            case["name"],
            f"{feats.get('f0_mean', 0):.1f}",
            f"{feats.get('energy_mean', 0):.4f}",
            f"{feats.get('syllable_rate', 0):.1f}",
            f"{emo_label} ({emo_conf:.2f})",
            tone_label,
        )

    console.print(table)
    console.print("\n[bold green]Demo complete. Run with real audio for full pipeline.[/]")

if __name__ == "__main__":
    demo_speech_emotion()
