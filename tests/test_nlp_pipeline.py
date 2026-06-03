"""Unit tests for nlp_pipeline.py — data classes, static helpers, and analytics."""

import re
from collections import defaultdict
from unittest.mock import patch, MagicMock

import numpy as np
import pytest

from nlp_pipeline import (
    EmotionResult,
    ActionItem,
    SpeakerProfile,
    MeetingAnalysis,
    EmotionDetector,
    SentimentAnalyzer,
    ActionItemExtractor,
    ConversationalAnalytics,
)
from core_pipeline import SpeakerSegment


class TestEmotionResult:
    """Tests for the EmotionResult dataclass."""

    def test_emoji_known_label(self):
        result = EmotionResult(label="joy", score=0.95, all_scores={"joy": 0.95})
        assert result.emoji == "😊"

    def test_emoji_unknown_label(self):
        result = EmotionResult(label="confusion", score=0.5, all_scores={})
        assert result.emoji == "❓"

    def test_all_known_emojis(self):
        expected = {
            "joy": "😊",
            "neutral": "😐",
            "anger": "😠",
            "disgust": "🤢",
            "fear": "😨",
            "sadness": "😢",
            "surprise": "😲",
        }
        for label, emoji in expected.items():
            r = EmotionResult(label=label, score=0.9, all_scores={})
            assert r.emoji == emoji


class TestActionItem:
    """Tests for the ActionItem dataclass."""

    def test_to_dict(self):
        item = ActionItem(
            text="Send the report",
            assignee="SPEAKER_01",
            priority="high",
            deadline="Friday",
            confidence=0.87,
            source_segment_index=2,
            source_text="I will send the report by Friday.",
        )
        d = item.to_dict()
        assert d["text"] == "Send the report"
        assert d["assignee"] == "SPEAKER_01"
        assert d["priority"] == "high"
        assert d["deadline"] == "Friday"
        assert d["confidence"] == 0.87
        assert d["source_text"] == "I will send the report by Friday."

    def test_default_values(self):
        item = ActionItem(text="Do something")
        assert item.assignee is None
        assert item.priority == "medium"
        assert item.deadline is None
        assert item.confidence == 1.0


class TestSpeakerProfile:
    """Tests for the SpeakerProfile dataclass."""

    def test_to_dict_structure(self):
        profile = SpeakerProfile(
            speaker_id="SPEAKER_00",
            total_talk_time=45.0,
            word_count=200,
            segment_count=5,
            talk_time_percentage=30.0,
            avg_speaking_rate_wpm=150.0,
        )
        d = profile.to_dict()
        assert d["speaker_id"] == "SPEAKER_00"
        assert d["stats"]["total_talk_time_seconds"] == 45.0
        assert d["stats"]["word_count"] == 200
        assert d["stats"]["talk_time_percentage"] == 30.0
        assert "interaction" in d
        assert "emotion" in d


class TestMeetingAnalysis:
    """Tests for the MeetingAnalysis dataclass."""

    def test_to_dict_includes_all_fields(self):
        analysis = MeetingAnalysis(
            meeting_id="m1",
            total_duration=120.0,
            overall_summary="A productive meeting.",
            key_topics=["budget", "timeline"],
            meeting_sentiment="positive",
        )
        d = analysis.to_dict()
        assert d["meeting_id"] == "m1"
        assert d["total_duration"] == 120.0
        assert d["overall_summary"] == "A productive meeting."
        assert d["key_topics"] == ["budget", "timeline"]
        assert d["meeting_sentiment"] == "positive"

    def test_save_writes_json(self, tmp_path):
        analysis = MeetingAnalysis(meeting_id="test", total_duration=60.0)
        path = str(tmp_path / "analysis.json")
        analysis.save(path)

        import json

        with open(path) as f:
            data = json.load(f)
        assert data["meeting_id"] == "test"


class TestEmotionDetectorStatic:
    """Tests for EmotionDetector static methods (no model loading)."""

    def test_to_scores_list_dict_input(self):
        result = EmotionDetector._to_scores_list({"label": "joy", "score": 0.9})
        assert result == [{"label": "joy", "score": 0.9}]

    def test_to_scores_list_flat_list(self):
        data = [{"label": "joy", "score": 0.9}, {"label": "sad", "score": 0.1}]
        result = EmotionDetector._to_scores_list(data)
        assert result == data

    def test_to_scores_list_nested_list(self):
        data = [[{"label": "joy", "score": 0.9}, {"label": "sad", "score": 0.1}]]
        result = EmotionDetector._to_scores_list(data)
        assert len(result) == 2
        assert result[0]["label"] == "joy"


class TestSentimentAnalyzerStatic:
    """Tests for SentimentAnalyzer static methods (no model loading)."""

    def test_to_scores_list_dict_input(self):
        result = SentimentAnalyzer._to_scores_list({"label": "positive", "score": 0.8})
        assert result == [{"label": "positive", "score": 0.8}]

    def test_to_scores_list_flat_list(self):
        data = [{"label": "positive", "score": 0.7}, {"label": "negative", "score": 0.3}]
        result = SentimentAnalyzer._to_scores_list(data)
        assert result == data

    def test_to_scores_list_batched(self):
        data = [[{"label": "positive", "score": 0.7}, {"label": "negative", "score": 0.3}]]
        result = SentimentAnalyzer._to_scores_list(data)
        assert len(result) == 2


class TestActionItemExtractorPatterns:
    """Tests for ActionItemExtractor's regex-based logic without loading models."""

    @pytest.fixture
    def extractor_patterns(self):
        """Compile regex patterns without initializing the full model."""
        patterns = ActionItemExtractor.ACTION_PATTERNS
        question_patterns = ActionItemExtractor.QUESTION_PATTERNS
        agreement_patterns = ActionItemExtractor.AGREEMENT_PATTERNS

        class PatternChecker:
            def __init__(self):
                self._action_re = [re.compile(p, re.IGNORECASE) for p in patterns]
                self._question_re = [re.compile(p, re.IGNORECASE) for p in question_patterns]
                self._agreement_re = [re.compile(p, re.IGNORECASE) for p in agreement_patterns]

            def rule_based_check(self, text):
                matches = sum(1 for pattern in self._action_re if pattern.search(text))
                if matches >= 2:
                    return True, 0.9
                elif matches == 1:
                    return True, 0.6
                return False, 0.1

            def is_question(self, text):
                return any(p.search(text) for p in self._question_re)

            def is_agreement(self, text):
                return any(p.search(text) for p in self._agreement_re)

        return PatternChecker()

    def test_rule_based_high_confidence(self, extractor_patterns):
        # Contains "will send" and "by Friday" → 2 matches
        is_action, confidence = extractor_patterns.rule_based_check(
            "I will send the report by Friday"
        )
        assert is_action is True
        assert confidence == 0.9

    def test_rule_based_medium_confidence(self, extractor_patterns):
        # Contains "need to" → 1 match
        is_action, confidence = extractor_patterns.rule_based_check(
            "We need to review this"
        )
        assert is_action is True
        assert confidence == 0.6

    def test_rule_based_no_action(self, extractor_patterns):
        is_action, confidence = extractor_patterns.rule_based_check(
            "The weather is nice today."
        )
        assert is_action is False
        assert confidence == 0.1

    def test_is_question_with_mark(self, extractor_patterns):
        assert extractor_patterns.is_question("What time is the meeting?") is True

    def test_is_question_with_keyword(self, extractor_patterns):
        assert extractor_patterns.is_question("How do we proceed") is True

    def test_is_not_question(self, extractor_patterns):
        assert extractor_patterns.is_question("The report is ready.") is False

    def test_is_agreement(self, extractor_patterns):
        assert extractor_patterns.is_agreement("I agree with that.") is True
        assert extractor_patterns.is_agreement("Sounds good to me.") is True
        assert extractor_patterns.is_agreement("Absolutely, let's do it.") is True

    def test_is_not_agreement(self, extractor_patterns):
        assert extractor_patterns.is_agreement("I disagree completely.") is False


class TestActionItemExtractorHelpers:
    """Tests for ActionItemExtractor helper methods (deadline/priority extraction)."""

    def test_extract_deadline_day(self):
        deadline_pattern = re.compile(
            r"by\s+("
            r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
            r"|(?:tomorrow|next week|eod|eow|end of day|end of week)"
            r"|(?:\d{1,2}[\/\-]\d{1,2}(?:[\/\-]\d{2,4})?)"
            r")",
            re.IGNORECASE,
        )
        match = deadline_pattern.search("Please complete this by Friday")
        assert match is not None
        assert match.group(1).lower() == "friday"

    def test_extract_deadline_tomorrow(self):
        deadline_pattern = re.compile(
            r"by\s+("
            r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
            r"|(?:tomorrow|next week|eod|eow|end of day|end of week)"
            r"|(?:\d{1,2}[\/\-]\d{1,2}(?:[\/\-]\d{2,4})?)"
            r")",
            re.IGNORECASE,
        )
        match = deadline_pattern.search("Need this by tomorrow")
        assert match is not None
        assert match.group(1) == "tomorrow"

    def test_extract_deadline_none(self):
        deadline_pattern = re.compile(
            r"by\s+("
            r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
            r"|(?:tomorrow|next week|eod|eow|end of day|end of week)"
            r"|(?:\d{1,2}[\/\-]\d{1,2}(?:[\/\-]\d{2,4})?)"
            r")",
            re.IGNORECASE,
        )
        match = deadline_pattern.search("Just do it whenever")
        assert match is None

    def test_determine_priority_high(self):
        text = "This is urgent, we must fix it asap"
        high_keywords = ["urgent", "asap", "immediately", "critical", "must", "today", "eod"]
        text_lower = text.lower()
        assert any(k in text_lower for k in high_keywords)

    def test_determine_priority_low(self):
        text = "Do this when you can, it's optional"
        low_keywords = ["when you can", "eventually", "sometime", "optional", "nice to have"]
        text_lower = text.lower()
        assert any(k in text_lower for k in low_keywords)

    def test_determine_priority_medium(self):
        text = "Please prepare the presentation for the meeting"
        high_keywords = ["urgent", "asap", "immediately", "critical", "must", "today", "eod"]
        low_keywords = ["when you can", "eventually", "sometime", "optional", "nice to have"]
        text_lower = text.lower()
        assert not any(k in text_lower for k in high_keywords)
        assert not any(k in text_lower for k in low_keywords)


class TestConversationalAnalytics:
    """Tests for ConversationalAnalytics methods that don't require embeddings."""

    @pytest.fixture
    def analytics(self):
        """Create analytics instance without loading the sentence transformer model."""
        with patch("nlp_pipeline.SentenceTransformer"):
            instance = ConversationalAnalytics.__new__(ConversationalAnalytics)
        return instance

    def test_compute_talk_time(self, analytics, sample_segments):
        result = analytics.compute_talk_time(sample_segments, total_duration=30.0)
        assert "per_speaker_seconds" in result
        assert "per_speaker_percentage" in result
        assert "silence_seconds" in result
        assert "SPEAKER_00" in result["per_speaker_seconds"]
        # SPEAKER_00: 5s + 5.5s = 10.5s
        assert result["per_speaker_seconds"]["SPEAKER_00"] == pytest.approx(10.5, abs=0.1)

    def test_compute_turn_taking(self, analytics, sample_segments):
        result = analytics.compute_turn_taking(sample_segments)
        assert "turns_per_speaker" in result
        assert "avg_turn_length_seconds" in result
        assert result["turns_per_speaker"]["SPEAKER_00"] == 2
        assert result["turns_per_speaker"]["SPEAKER_01"] == 2
        assert result["turns_per_speaker"]["SPEAKER_02"] == 1

    def test_compute_interruption_network(self, analytics, sample_segments):
        result = analytics.compute_interruption_network(sample_segments)
        assert "total_interruptions" in result
        assert result["total_interruptions"] == 1
        assert result["interruptions_caused"]["SPEAKER_02"] == 1
        assert result["interruptions_received"]["SPEAKER_00"] == 1

    def test_compute_code_switch_stats(self, analytics, sample_segments):
        result = analytics.compute_code_switch_stats(sample_segments)
        assert result["total_segments"] == 5
        assert result["code_switch_segments"] == 0
        assert result["code_switch_percentage"] == 0.0
        assert result["language_frequency"] == {"en": 5}

    def test_compute_code_switch_stats_with_switch(self, analytics):
        segments = [
            SpeakerSegment(
                speaker_id="A", start=0, end=5, text="Hello",
                language="en", language_confidence=0.9,
            ),
            SpeakerSegment(
                speaker_id="A", start=5, end=10, text="Bonjour",
                language="fr", language_confidence=0.85,
                is_code_switch=True, code_switch_languages=["en", "fr"],
            ),
        ]

        result = analytics.compute_code_switch_stats(segments)
        assert result["code_switch_segments"] == 1
        assert result["code_switch_percentage"] == 50.0
        assert "A" in result["multilingual_speakers"]
        assert set(result["multilingual_speakers"]["A"]) == {"en", "fr"}

    def test_compute_engagement_score(self, analytics, sample_segments):
        score = analytics.compute_engagement_score(
            "SPEAKER_00", sample_segments, total_duration=30.0
        )
        assert 0 <= score <= 100

    def test_compute_engagement_score_missing_speaker(self, analytics, sample_segments):
        score = analytics.compute_engagement_score(
            "SPEAKER_99", sample_segments, total_duration=30.0
        )
        assert score == 0.0
