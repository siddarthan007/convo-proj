

import re
import json
import warnings
import logging
from typing import Optional
from collections import defaultdict
from dataclasses import dataclass, field

import torch
import numpy as np
from transformers import (
    pipeline,
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
)
from transformers import logging as transformers_logging
transformers_logging.set_verbosity_error()
logging.getLogger("transformers.modeling_utils").setLevel(logging.ERROR)

from sentence_transformers import SentenceTransformer, util

from loguru import logger
from rich.console import Console
from rich.panel import Panel

warnings.filterwarnings("ignore")
console = Console()

import os
from peft import PeftModel


@dataclass
class EmotionResult:
    label: str        # angry, disgust, fear, joy, neutral, sadness, surprise
    score: float
    all_scores: dict = field(default_factory=dict)

    LABEL_EMOJI = {
        "joy": "😊", "neutral": "😐", "anger": "😠", "disgust": "🤢",
        "fear": "😨", "sadness": "😢", "surprise": "😲",
    }

    @property
    def emoji(self) -> str:
        return self.LABEL_EMOJI.get(self.label, "❓")

@dataclass
class ActionItem:
    text: str
    assignee: Optional[str] = None       # Speaker ID if detected
    priority: str = "medium"             # low / medium / high
    deadline: Optional[str] = None       # Extracted date/time if present
    confidence: float = 1.0
    source_segment_index: int = -1
    source_text: str = ""

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "assignee": self.assignee,
            "priority": self.priority,
            "deadline": self.deadline,
            "confidence": round(self.confidence, 3),
            "source_text": self.source_text,
        }

@dataclass
class SpeakerProfile:

    speaker_id: str
    total_talk_time: float = 0.0
    word_count: int = 0
    segment_count: int = 0
    interruptions_caused: int = 0
    interruptions_received: int = 0
    dominant_emotion: str = "neutral"
    emotion_distribution: dict = field(default_factory=dict)
    avg_sentiment: float = 0.0
    sentiment_trend: list = field(default_factory=list)   # chronological
    avg_speaking_rate_wpm: float = 0.0
    avg_pitch_hz: float = 0.0
    languages_used: list = field(default_factory=list)
    key_entities: list = field(default_factory=list)
    summary: str = ""
    action_items: list = field(default_factory=list)
    talk_time_percentage: float = 0.0
    questions_asked: int = 0
    agreements_expressed: int = 0

    def to_dict(self) -> dict:
        return {
            "speaker_id": self.speaker_id,
            "stats": {
                "total_talk_time_seconds": round(self.total_talk_time, 2),
                "talk_time_percentage": round(self.talk_time_percentage, 1),
                "word_count": self.word_count,
                "segment_count": self.segment_count,
                "avg_speaking_rate_wpm": round(self.avg_speaking_rate_wpm, 1),
                "avg_pitch_hz": round(self.avg_pitch_hz, 1),
                "questions_asked": self.questions_asked,
                "agreements_expressed": self.agreements_expressed,
            },
            "interaction": {
                "interruptions_caused": self.interruptions_caused,
                "interruptions_received": self.interruptions_received,
            },
            "emotion": {
                "dominant": self.dominant_emotion,
                "distribution": self.emotion_distribution,
                "avg_sentiment": round(self.avg_sentiment, 3),
            },
            "languages": self.languages_used,
            "key_entities": self.key_entities,
            "summary": self.summary,
            "action_items": [a.to_dict() for a in self.action_items],
        }

@dataclass
class MeetingAnalysis:

    meeting_id: str
    total_duration: float
    speaker_profiles: dict[str, SpeakerProfile] = field(default_factory=dict)
    overall_summary: str = ""
    all_action_items: list[ActionItem] = field(default_factory=list)
    key_topics: list[str] = field(default_factory=list)
    meeting_sentiment: str = "neutral"
    dominant_emotion: str = "neutral"
    interruption_analysis: dict = field(default_factory=dict)
    code_switch_analysis: dict = field(default_factory=dict)
    conversational_analytics: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "meeting_id": self.meeting_id,
            "total_duration": round(self.total_duration, 2),
            "overall_summary": self.overall_summary,
            "key_topics": self.key_topics,
            "meeting_sentiment": self.meeting_sentiment,
            "dominant_emotion": self.dominant_emotion,
            "all_action_items": [a.to_dict() for a in self.all_action_items],
            "interruption_analysis": self.interruption_analysis,
            "code_switch_analysis": self.code_switch_analysis,
            "conversational_analytics": self.conversational_analytics,
            "speaker_profiles": {
                spk: profile.to_dict()
                for spk, profile in self.speaker_profiles.items()
            },
        }

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
        logger.info(f"Analysis saved: {path}")

class EmotionDetector:

    MODEL_NAME = "j-hartmann/emotion-english-distilroberta-base"

    def __init__(self, device: str = "auto"):
        if device == "auto":
            pipeline_device = 0 if torch.cuda.is_available() else -1
        elif isinstance(device, int):
            pipeline_device = device
        elif isinstance(device, str):
            if device.startswith("cuda"):
                pipeline_device = 0
            elif device == "cpu":
                pipeline_device = -1
            else:
                pipeline_device = -1
        else:
            pipeline_device = 0 if device.type == "cuda" else -1

        logger.info(f"Loading emotion model: {self.MODEL_NAME}")
        self.classifier = pipeline(
            "text-classification",
            model=self.MODEL_NAME,
            top_k=None,
            device=pipeline_device,
            truncation=True,
            max_length=512,
        )

    @staticmethod
    def _to_scores_list(raw) -> list[dict]:

        if isinstance(raw, dict):
            return [raw]
        if raw and isinstance(raw[0], dict):
            return raw          # already flat list of dicts
        if raw and isinstance(raw[0], list):
            return raw[0]       # batched: take first item
        return raw

    def detect(self, text: str) -> EmotionResult:
        if not text.strip():
            return EmotionResult("neutral", 1.0, {"neutral": 1.0})

        raw = self.classifier(text[:512])
        results = self._to_scores_list(raw)
        all_scores = {r["label"].lower(): r["score"] for r in results}
        top = max(results, key=lambda x: x["score"])
        return EmotionResult(
            label=top["label"].lower(),
            score=top["score"],
            all_scores=all_scores,
        )

    def detect_batch(self, texts: list[str], batch_size: int = 32) -> list[EmotionResult]:
        valid = [t[:512] if t.strip() else "neutral" for t in texts]
        batch_raw = self.classifier(valid, batch_size=batch_size)
        output = []

        for item in batch_raw:
            results = self._to_scores_list(item)
            all_scores = {r["label"].lower(): r["score"] for r in results}
            top = max(results, key=lambda x: x["score"])
            output.append(EmotionResult(top["label"].lower(), top["score"], all_scores))
        return output


class SentimentAnalyzer:

    MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"

    def __init__(self, device: str = "auto"):
        if device == "auto":
            pipeline_device = 0 if torch.cuda.is_available() else -1
        elif isinstance(device, int):
            pipeline_device = device
        elif isinstance(device, str):
            if device.startswith("cuda"):
                pipeline_device = 0
            elif device == "cpu":
                pipeline_device = -1
            else:
                pipeline_device = -1
        else:
            pipeline_device = 0 if device.type == "cuda" else -1

        logger.info(f"Loading sentiment model: {self.MODEL_NAME}")
        if os.path.exists("./lora_sentiment_adapter"):
            logger.info("Loading fine-tuned Sentiment LoRA adapter...")
            tokenizer = AutoTokenizer.from_pretrained(self.MODEL_NAME)
            model = AutoModelForSequenceClassification.from_pretrained(self.MODEL_NAME)
            model = PeftModel.from_pretrained(model, "./lora_sentiment_adapter")
            self.classifier = pipeline(
                "text-classification",
                model=model,
                tokenizer=tokenizer,
                top_k=None,
                device=pipeline_device,
            )
        else:
            self.classifier = pipeline(
                "text-classification",
                model=self.MODEL_NAME,
                top_k=None,
                device=pipeline_device,
                truncation=True,
                max_length=512,
            )

    @staticmethod
    def _to_scores_list(raw) -> list[dict]:

        if isinstance(raw, dict):
            return [raw]
        if raw and isinstance(raw[0], dict):
            return raw
        if raw and isinstance(raw[0], list):
            return raw[0]
        return raw

    def analyze(self, text: str) -> float:

        if not text.strip():
            return 0.0

        raw = self.classifier(text[:512])
        results = self._to_scores_list(raw)
        scores = {r["label"].lower(): r["score"] for r in results}

        positive = scores.get("positive", scores.get("label_2", 0))
        negative = scores.get("negative", scores.get("label_0", 0))
        return round(float(positive - negative), 4)

    def analyze_batch(self, texts: list[str], batch_size: int = 32) -> list[float]:
        valid = [t[:512] if t.strip() else "neutral" for t in texts]
        batch_raw = self.classifier(valid, batch_size=batch_size)
        output = []
        for item in batch_raw:
            results = self._to_scores_list(item)
            scores = {r["label"].lower(): r["score"] for r in results}
            pos = scores.get("positive", scores.get("label_2", 0))
            neg = scores.get("negative", scores.get("label_0", 0))
            output.append(round(float(pos - neg), 4))
        return output

class EntityExtractor:

    MODEL_NAME = "dslim/bert-base-NER"

    def __init__(self, device: str = "auto"):
        if device == "auto":
            pipeline_device = 0 if torch.cuda.is_available() else -1
        elif isinstance(device, int):
            pipeline_device = device
        elif isinstance(device, str):
            if device.startswith("cuda"):
                pipeline_device = 0
            elif device == "cpu":
                pipeline_device = -1
            else:
                pipeline_device = -1
        else:
            pipeline_device = 0 if device.type == "cuda" else -1

        logger.info(f"Loading NER model: {self.MODEL_NAME}")
        if os.path.exists("./lora_ner_adapter"):
            logger.info("Loading fine-tuned NER LoRA adapter...")
            tokenizer = AutoTokenizer.from_pretrained(self.MODEL_NAME)
            model = AutoModelForTokenClassification.from_pretrained(self.MODEL_NAME)
            model = PeftModel.from_pretrained(model, "./lora_ner_adapter")
            self.ner = pipeline(
                "ner",
                model=model,
                tokenizer=tokenizer,
                aggregation_strategy="simple",
                device=pipeline_device,
            )
        else:
            self.ner = pipeline(
                "ner",
                model=self.MODEL_NAME,
                aggregation_strategy="simple",
                device=pipeline_device,
            )

    def extract(self, text: str) -> list[dict]:

        if len(text.strip()) < 5:
            return []
        try:
            results = self.ner(text[:512])
            seen = set()
            entities = []
            for r in results:
                key = (r["word"], r["entity_group"])
                if key not in seen and r["score"] > 0.85:
                    seen.add(key)
                    entities.append({
                        "entity": r["word"],
                        "type": r["entity_group"],
                        "score": round(r["score"], 3),
                    })
            return entities
        except Exception as e:
            logger.warning(f"NER extraction failed for text ({len(text)} chars): {e}")
            return []

class MeetingSummarizer:

    MODEL_NAME = "facebook/bart-large-cnn"
    MAX_INPUT_TOKENS = 1024
    MAX_OUTPUT_TOKENS = 256
    MIN_OUTPUT_TOKENS = 40

    def __init__(self, device: str = "auto"):
        if device == "auto":
            self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif device in (0, -1) or isinstance(device, int):
            self._device = torch.device("cuda" if device >= 0 else "cpu")
        else:
            self._device = torch.device(device)

        logger.info(f"Loading summarization model: {self.MODEL_NAME}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.MODEL_NAME)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.MODEL_NAME)
        if os.path.exists("./lora_summarizer_adapter"):
            logger.info("Loading fine-tuned Summarization LoRA adapter...")
            self.model = PeftModel.from_pretrained(self.model, "./lora_summarizer_adapter")
        self.model.to(self._device)
        self.model.eval()

    def _chunk_text(self, text: str, max_tokens: int = 900) -> list[str]:

        words = text.split()
        chunks = []
        current_chunk = []
        current_len = 0

        for word in words:
            tok_len = len(self.tokenizer.encode(word, add_special_tokens=False))
            if current_len + tok_len > max_tokens and current_chunk:
                chunks.append(" ".join(current_chunk))
                current_chunk = [word]
                current_len = tok_len
            else:
                current_chunk.append(word)
                current_len += tok_len

        if current_chunk:
            chunks.append(" ".join(current_chunk))
        return chunks

    def _run_generate(self, text: str, max_length: int, min_length: int) -> str:

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            max_length=self.MAX_INPUT_TOKENS,
            truncation=True,
        ).to(self._device)
        safe_min = min(min_length, max(5, inputs["input_ids"].shape[-1] // 2))
        with torch.no_grad():
            ids = self.model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_length=max_length,
                min_length=safe_min,
                num_beams=4,
                length_penalty=2.0,
                early_stopping=True,
                no_repeat_ngram_size=3,
            )
        return self.tokenizer.decode(ids[0], skip_special_tokens=True)

    def summarize(
        self,
        text: str,
        max_length: int = 200,
        min_length: int = 30,
        prefix: str = "",
    ) -> str:

        if not text.strip():
            return "No content available."

        words = text.split()

        if len(words) < 60:
            import re
            sentences = re.split(r'(?<=[.!?])\s+', text.strip())
            sentences = [s for s in sentences if len(s.split()) >= 4]
            if sentences:
                return " ".join(sentences[:2])
            return text

        token_count = len(self.tokenizer.encode(text))
        input_text = text

        if token_count <= self.MAX_INPUT_TOKENS:
            return self._run_generate(input_text, max_length, min_length)
        else:
            chunks = self._chunk_text(text)
            chunk_summaries = []
            for chunk in chunks:
                if len(chunk.split()) > 20:
                    chunk_summaries.append(self._run_generate(chunk, 100, 20))
            combined = " ".join(chunk_summaries)
            return self.summarize(combined, max_length=max_length, min_length=min_length)

    def summarize_speaker(self, speaker_id: str, text: str) -> str:
        return self.summarize(
            text,
            max_length=self.MAX_OUTPUT_TOKENS,
            min_length=self.MIN_OUTPUT_TOKENS,
        )

    def summarize_meeting(self, full_transcript_text: str) -> str:
        return self.summarize(
            full_transcript_text,
            max_length=350,
            min_length=60,
        )


class ActionItemExtractor:

    MODEL_NAME = "google/flan-t5-base"

    ACTION_PATTERNS = [
        r"\b(will|going to|shall)\s+\w+",
        r"\b(need to|should|must|have to)\s+\w+",
        r"\b(action item|todo|to-do|follow[- ]up)\b",
        r"\b(please|can you|could you)\s+\w+",
        r"\bby\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday|tomorrow|next week|eod|eow)\b",
        r"\bdeadline\b",
        r"\bresponsible\s+for\b",
    ]

    QUESTION_PATTERNS = [
        r"\?\s*$",
        r"\b(what|when|where|who|why|how)\b",
        r"\b(can we|could we|should we)\b",
    ]

    AGREEMENT_PATTERNS = [
        r"\b(agree|agreed|sounds good|perfect|exactly|absolutely|definitely|yes)\b",
    ]

    def __init__(self, device: str = "auto"):
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif device in (0, -1) or isinstance(device, int):
            self.device = torch.device("cuda" if device >= 0 else "cpu")
        else:
            self.device = torch.device(device)

        logger.info(f"Loading action item model: {self.MODEL_NAME}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.MODEL_NAME)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.MODEL_NAME)
        if os.path.exists("./lora_action_items_adapter"):
            logger.info("Loading fine-tuned Action Item LoRA adapter...")
            self.model = PeftModel.from_pretrained(self.model, "./lora_action_items_adapter")
        self.model.to(self.device)
        self.model.eval()

        self._compile_patterns()

    def _compile_patterns(self):
        import re
        self._action_re = [re.compile(p, re.IGNORECASE) for p in self.ACTION_PATTERNS]
        self._question_re = [re.compile(p, re.IGNORECASE) for p in self.QUESTION_PATTERNS]
        self._agreement_re = [re.compile(p, re.IGNORECASE) for p in self.AGREEMENT_PATTERNS]

    def _rule_based_check(self, text: str) -> tuple[bool, float]:

        matches = sum(1 for pattern in self._action_re if pattern.search(text))
        if matches >= 2:
            return True, 0.9
        elif matches == 1:
            return True, 0.6
        return False, 0.1

    def _model_extract(self, text: str, speaker: str) -> str:

        prompt = (
            f"Extract the action item from this meeting statement. "
            f"Speaker: {speaker}. Statement: '{text}'. "
            f"Action item (be specific and concise):"
        )
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            max_length=256,
            truncation=True,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=60,
                num_beams=4,
                early_stopping=True,
                no_repeat_ngram_size=3,
            )

        return self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

    def _extract_deadline(self, text: str) -> Optional[str]:

        deadline_pattern = re.compile(
            r"by\s+("
            r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
            r"|(?:tomorrow|next week|eod|eow|end of day|end of week)"
            r"|(?:\d{1,2}[\/\-]\d{1,2}(?:[\/\-]\d{2,4})?)"
            r")",
            re.IGNORECASE,
        )
        match = deadline_pattern.search(text)
        return match.group(1) if match else None

    def _determine_priority(self, text: str) -> str:

        text_lower = text.lower()
        high_keywords = ["urgent", "asap", "immediately", "critical", "must", "today", "eod"]
        low_keywords = ["when you can", "eventually", "sometime", "optional", "nice to have"]
        if any(k in text_lower for k in high_keywords):
            return "high"
        if any(k in text_lower for k in low_keywords):
            return "low"
        return "medium"

    def is_question(self, text: str) -> bool:
        return any(p.search(text) for p in self._question_re)

    def is_agreement(self, text: str) -> bool:
        return any(p.search(text) for p in self._agreement_re)

    def extract_from_segment(
        self, text: str, speaker: str, segment_index: int
    ) -> Optional[ActionItem]:

        is_action, confidence = self._rule_based_check(text)
        if not is_action:
            return None

        action_text = self._model_extract(text, speaker)
        if not action_text or len(action_text.split()) < 3:
            action_text = text  # fallback to original

        return ActionItem(
            text=action_text,
            assignee=speaker,
            priority=self._determine_priority(text),
            deadline=self._extract_deadline(text),
            confidence=confidence,
            source_segment_index=segment_index,
            source_text=text,
        )

    def extract_from_transcript(
        self, segments: list  # list[SpeakerSegment]
    ) -> list[ActionItem]:

        action_items = []
        for i, segment in enumerate(segments):
            item = self.extract_from_segment(segment.text, segment.speaker_id, i)
            if item:
                action_items.append(item)
        return action_items


class ConversationalAnalytics:

    def __init__(self):
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")

    def compute_talk_time(self, segments: list, total_duration: float) -> dict:

        speaker_time = defaultdict(float)
        for seg in segments:
            speaker_time[seg.speaker_id] += seg.duration

        total_talking = sum(speaker_time.values())
        silence_duration = total_duration - total_talking

        return {
            "per_speaker_seconds": dict(speaker_time),
            "per_speaker_percentage": {
                spk: round(100 * t / total_duration, 1)
                for spk, t in speaker_time.items()
            },
            "silence_seconds": round(silence_duration, 2),
            "silence_percentage": round(100 * silence_duration / total_duration, 1),
            "talking_time_seconds": round(total_talking, 2),
        }

    def compute_turn_taking(self, segments: list) -> dict:

        turns_per_speaker = defaultdict(int)
        turn_lengths = defaultdict(list)
        consecutive_turns = defaultdict(int)
        prev_speaker = None
        consecutive_count = 0

        for seg in segments:
            turns_per_speaker[seg.speaker_id] += 1
            turn_lengths[seg.speaker_id].append(seg.duration)

            if seg.speaker_id == prev_speaker:
                consecutive_count += 1
            else:
                if prev_speaker and consecutive_count > 2:
                    consecutive_turns[prev_speaker] += 1
                consecutive_count = 1
                prev_speaker = seg.speaker_id

        avg_turn_length = {
            spk: round(np.mean(lengths), 2)
            for spk, lengths in turn_lengths.items()
        }

        return {
            "turns_per_speaker": dict(turns_per_speaker),
            "avg_turn_length_seconds": avg_turn_length,
            "monologue_instances": dict(consecutive_turns),
        }

    def compute_interruption_network(self, segments: list) -> dict:

        interruption_pairs = defaultdict(int)
        received = defaultdict(int)
        caused = defaultdict(int)

        for seg in segments:
            if seg.is_interruption and seg.interrupted_speaker:
                pair = (seg.speaker_id, seg.interrupted_speaker)
                interruption_pairs[str(pair)] += 1
                caused[seg.speaker_id] += 1
                received[seg.interrupted_speaker] += 1

        return {
            "interruption_pairs": {str(k): v for k, v in interruption_pairs.items()},
            "interruptions_caused": dict(caused),
            "interruptions_received": dict(received),
            "total_interruptions": sum(caused.values()),
        }

    def compute_topic_drift(self, segments: list, window_size: int = 5) -> list[float]:

        texts = [seg.text for seg in segments if seg.text.strip()]
        if len(texts) < window_size * 2:
            return []

        similarities = []
        for i in range(window_size, len(texts), window_size):
            prev_window = " ".join(texts[max(0, i - window_size):i])
            curr_window = " ".join(texts[i:i + window_size])

            emb_prev = self.embedder.encode(prev_window, convert_to_tensor=True)
            emb_curr = self.embedder.encode(curr_window, convert_to_tensor=True)
            sim = float(util.cos_sim(emb_prev, emb_curr)[0][0])
            similarities.append(round(sim, 4))

        return similarities

    def compute_code_switch_stats(self, segments: list) -> dict:

        total_segs = len(segments)
        code_switch_segs = [s for s in segments if s.is_code_switch]
        all_languages = [s.language for s in segments]
        lang_freq = defaultdict(int)
        for lang in all_languages:
            lang_freq[lang] += 1

        per_speaker_langs = defaultdict(set)
        for seg in segments:
            per_speaker_langs[seg.speaker_id].add(seg.language)

        return {
            "total_segments": total_segs,
            "code_switch_segments": len(code_switch_segs),
            "code_switch_percentage": round(100 * len(code_switch_segs) / max(total_segs, 1), 1),
            "language_frequency": dict(lang_freq),
            "multilingual_speakers": {
                spk: list(langs)
                for spk, langs in per_speaker_langs.items()
                if len(langs) > 1
            },
        }

    def compute_engagement_score(
        self, speaker_id: str, segments: list, total_duration: float
    ) -> float:

        spk_segs = [s for s in segments if s.speaker_id == speaker_id]
        if not spk_segs:
            return 0.0

        talk_time = sum(s.duration for s in spk_segs)
        ideal_time = total_duration / max(1, len({s.speaker_id for s in segments}))
        talk_score = min(1.0, talk_time / ideal_time) * 25

        turn_freq = len(spk_segs) / max(1, len(segments))
        freq_score = min(1.0, turn_freq * 4) * 25

        response_latencies = []
        speaker_indices = [i for i, s in enumerate(segments) if s.speaker_id == speaker_id]
        for idx in speaker_indices:
            if idx > 0 and segments[idx - 1].speaker_id != speaker_id:
                latency = segments[idx].start - segments[idx - 1].end
                if 0 < latency < 10:
                    response_latencies.append(latency)
        avg_latency = np.mean(response_latencies) if response_latencies else 5.0
        latency_score = max(0, (1 - avg_latency / 5)) * 25

        questions = sum(1 for s in spk_segs if s.text.strip().endswith("?"))
        question_ratio = questions / max(1, len(spk_segs))
        question_score = min(1.0, question_ratio * 3) * 25

        total = talk_score + freq_score + latency_score + question_score
        return round(total, 1)

    def run_all(self, segments: list, total_duration: float) -> dict:

        return {
            "talk_time": self.compute_talk_time(segments, total_duration),
            "turn_taking": self.compute_turn_taking(segments),
            "interruption_network": self.compute_interruption_network(segments),
            "topic_drift_scores": self.compute_topic_drift(segments),
            "code_switch_stats": self.compute_code_switch_stats(segments),
            "engagement_scores": {
                spk: self.compute_engagement_score(spk, segments, total_duration)
                for spk in {s.speaker_id for s in segments}
            },
        }

class NLPPipeline:

    def __init__(self, device: str = "auto"):
        logger.info("Initializing NLP Pipeline components...")
        self.emotion_detector = EmotionDetector(device=device)
        self.sentiment_analyzer = SentimentAnalyzer(device=device)
        self.entity_extractor = EntityExtractor(device=device)
        self.summarizer = MeetingSummarizer(device=device)
        self.action_extractor = ActionItemExtractor(device=device)
        self.analytics = ConversationalAnalytics()
        logger.info("NLP Pipeline ready ✓")

    def analyze(self, transcript) -> MeetingAnalysis:

        console.rule("[bold magenta]NLP Analysis")
        segments = transcript.segments

        with console.status("[bold]Detecting emotions & sentiment..."):
            texts = [s.text for s in segments]
            emotions = self.emotion_detector.detect_batch(texts)
            sentiments = self.sentiment_analyzer.analyze_batch(texts)

            for seg, emo, sent in zip(segments, emotions, sentiments):
                seg.emotion = emo.label
                seg.emotion_confidence = emo.score
                seg.sentiment_score = sent

        with console.status("[bold]Building speaker profiles..."):
            profiles: dict[str, SpeakerProfile] = {}
            for spk in transcript.speakers:
                spk_segs = transcript.get_speaker_segments(spk)
                profile = self._build_speaker_profile(spk, spk_segs, transcript.total_duration, len(segments))
                profiles[spk] = profile

        with console.status("[bold]Generating per-speaker summaries..."):
            for spk, profile in profiles.items():
                spk_text = transcript.get_speaker_text(spk)
                profile.summary = self.summarizer.summarize_speaker(spk, spk_text)

        with console.status("[bold]Extracting action items..."):
            action_items = self.action_extractor.extract_from_transcript(segments)
            for item in action_items:
                if item.assignee and item.assignee in profiles:
                    profiles[item.assignee].action_items.append(item)

        with console.status("[bold]Generating meeting summary..."):
            plain_texts = [s.text.strip() for s in segments if s.text.strip()]
            full_text = " ".join(plain_texts)
            overall_summary = self.summarizer.summarize_meeting(full_text)

        with console.status("[bold]Computing conversational analytics..."):
            conv_analytics = self.analytics.run_all(segments, transcript.total_duration)

            for spk, profile in profiles.items():
                tt = conv_analytics["talk_time"]["per_speaker_percentage"].get(spk, 0)
                profile.talk_time_percentage = tt
                profile.interruptions_caused = conv_analytics["interruption_network"]["interruptions_caused"].get(spk, 0)
                profile.interruptions_received = conv_analytics["interruption_network"]["interruptions_received"].get(spk, 0)

        all_sentiments = [s.sentiment_score for s in segments if s.sentiment_score is not None]
        meeting_sentiment_score = np.mean(all_sentiments) if all_sentiments else 0.0
        meeting_sentiment = "positive" if meeting_sentiment_score > 0.1 else ("negative" if meeting_sentiment_score < -0.1 else "neutral")

        emotion_counts = defaultdict(int)
        for seg in segments:
            if seg.emotion:
                emotion_counts[seg.emotion] += 1
        dominant_emotion = max(emotion_counts, key=emotion_counts.get) if emotion_counts else "neutral"

        analysis = MeetingAnalysis(
            meeting_id=transcript.meeting_id,
            total_duration=transcript.total_duration,
            speaker_profiles=profiles,
            overall_summary=overall_summary,
            all_action_items=action_items,
            meeting_sentiment=meeting_sentiment,
            dominant_emotion=dominant_emotion,
            interruption_analysis=conv_analytics["interruption_network"],
            code_switch_analysis=conv_analytics["code_switch_stats"],
            conversational_analytics=conv_analytics,
        )

        self._print_analysis_summary(analysis)
        return analysis

    def _build_speaker_profile(
        self, spk: str, spk_segs: list, total_duration: float, total_segs: int
    ) -> SpeakerProfile:
        profile = SpeakerProfile(speaker_id=spk)
        profile.segment_count = len(spk_segs)
        profile.total_talk_time = sum(s.duration for s in spk_segs)
        profile.word_count = sum(s.word_count for s in spk_segs)
        profile.languages_used = list({s.language for s in spk_segs})

        pitches = [s.audio_features.get("pitch_mean_hz", 0) for s in spk_segs if s.audio_features]
        profile.avg_pitch_hz = float(np.mean([p for p in pitches if p > 0])) if pitches else 0.0

        rates = [s.speaking_rate_wpm for s in spk_segs if s.speaking_rate_wpm > 0]
        profile.avg_speaking_rate_wpm = float(np.mean(rates)) if rates else 0.0

        emotion_counts = defaultdict(int)
        for seg in spk_segs:
            if seg.emotion:
                emotion_counts[seg.emotion] += 1
        profile.emotion_distribution = dict(emotion_counts)
        if emotion_counts:
            profile.dominant_emotion = max(emotion_counts, key=emotion_counts.get)

        profile.sentiment_trend = [
            s.sentiment_score for s in spk_segs if s.sentiment_score is not None
        ]
        profile.avg_sentiment = float(np.mean(profile.sentiment_trend)) if profile.sentiment_trend else 0.0

        full_text = " ".join(s.text for s in spk_segs)
        entities = self.entity_extractor.extract(full_text[:512])
        profile.key_entities = [e["entity"] for e in entities[:10]]

        profile.questions_asked = sum(
            1 for s in spk_segs if self.action_extractor.is_question(s.text)
        )
        profile.agreements_expressed = sum(
            1 for s in spk_segs if self.action_extractor.is_agreement(s.text)
        )

        return profile

    def _print_analysis_summary(self, analysis: MeetingAnalysis):

        console.print(
            Panel(
                f"[bold]Meeting:[/] {analysis.meeting_id}\n"
                f"[bold]Sentiment:[/] {analysis.meeting_sentiment} | "
                f"[bold]Dominant Emotion:[/] {analysis.dominant_emotion}\n"
                f"[bold]Action Items:[/] {len(analysis.all_action_items)}\n\n"
                f"[italic]{analysis.overall_summary}[/]",
                title="[bold green]Meeting Summary",
                border_style="green",
            )
        )

        for spk, profile in analysis.speaker_profiles.items():
            console.print(
                f"\n[bold cyan]{spk}[/] | "
                f"Talk: {profile.talk_time_percentage:.1f}% | "
                f"Words: {profile.word_count} | "
                f"Emotion: {profile.dominant_emotion} | "
                f"Sentiment: {profile.avg_sentiment:+.2f}\n"
                f"  {profile.summary}"
            )
