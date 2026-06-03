"""Unit tests for core_pipeline.py — data classes and AudioPreprocessor."""

import tempfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from core_pipeline import SpeakerSegment, MeetingTranscript, AudioPreprocessor


class TestSpeakerSegment:
    """Tests for the SpeakerSegment dataclass."""

    def test_duration_property(self, sample_segment):
        assert sample_segment.duration == 5.0

    def test_word_count_property(self, sample_segment):
        assert sample_segment.word_count == 6

    def test_speaking_rate_wpm(self, sample_segment):
        # 6 words / 5 seconds * 60 = 72 wpm
        assert sample_segment.speaking_rate_wpm == 72.0

    def test_speaking_rate_zero_duration(self):
        seg = SpeakerSegment(
            speaker_id="X",
            start=1.0,
            end=1.0,
            text="word",
            language="en",
            language_confidence=1.0,
        )
        assert seg.speaking_rate_wpm == 0

    def test_to_dict_keys(self, sample_segment):
        d = sample_segment.to_dict()
        expected_keys = {
            "speaker_id", "start", "end", "duration", "text", "language",
            "language_confidence", "is_code_switch", "code_switch_languages",
            "word_count", "speaking_rate_wpm", "emotion", "emotion_confidence",
            "sentiment_score", "is_interruption", "interrupted_speaker",
        }
        assert set(d.keys()) == expected_keys

    def test_to_dict_values(self, sample_segment):
        d = sample_segment.to_dict()
        assert d["speaker_id"] == "SPEAKER_00"
        assert d["start"] == 0.0
        assert d["end"] == 5.0
        assert d["duration"] == 5.0
        assert d["language"] == "en"
        assert d["is_code_switch"] is False

    def test_optional_fields_default_none(self, sample_segment):
        assert sample_segment.emotion is None
        assert sample_segment.emotion_confidence is None
        assert sample_segment.sentiment_score is None

    def test_interruption_fields(self):
        seg = SpeakerSegment(
            speaker_id="A",
            start=0.0,
            end=2.0,
            text="Let me just say something",
            language="en",
            language_confidence=0.9,
            is_interruption=True,
            interrupted_speaker="B",
        )
        assert seg.is_interruption is True
        assert seg.interrupted_speaker == "B"
        d = seg.to_dict()
        assert d["is_interruption"] is True
        assert d["interrupted_speaker"] == "B"


class TestMeetingTranscript:
    """Tests for the MeetingTranscript dataclass."""

    def test_get_speaker_segments(self, sample_transcript):
        segs = sample_transcript.get_speaker_segments("SPEAKER_00")
        assert len(segs) == 2
        assert all(s.speaker_id == "SPEAKER_00" for s in segs)

    def test_get_speaker_segments_empty(self, sample_transcript):
        segs = sample_transcript.get_speaker_segments("SPEAKER_99")
        assert segs == []

    def test_get_speaker_text(self, sample_transcript):
        text = sample_transcript.get_speaker_text("SPEAKER_01")
        assert "report" in text
        assert "done today" in text

    def test_to_dict_structure(self, sample_transcript):
        d = sample_transcript.to_dict()
        assert d["meeting_id"] == "test-meeting-001"
        assert d["total_duration"] == 30.0
        assert d["speakers"] == ["SPEAKER_00", "SPEAKER_01", "SPEAKER_02"]
        assert len(d["segments"]) == 5

    def test_to_dict_segments_are_dicts(self, sample_transcript):
        d = sample_transcript.to_dict()
        for seg in d["segments"]:
            assert isinstance(seg, dict)
            assert "speaker_id" in seg
            assert "text" in seg


class TestAudioPreprocessor:
    """Tests for the AudioPreprocessor class."""

    def test_load_wav_file(self, synthetic_audio):
        waveform, sr = synthetic_audio
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            sf.write(f.name, waveform, sr)
            path = f.name

        preprocessor = AudioPreprocessor(denoise=False, normalize=False)
        loaded_waveform, loaded_sr = preprocessor.load(path)
        assert loaded_sr == 16000
        assert len(loaded_waveform) > 0
        Path(path).unlink()

    def test_load_unsupported_format(self):
        preprocessor = AudioPreprocessor()
        with pytest.raises(ValueError, match="Unsupported audio format"):
            preprocessor.load("/tmp/fake.xyz")

    def test_preprocess_produces_output(self, synthetic_audio):
        waveform, sr = synthetic_audio
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            sf.write(f.name, waveform, sr)
            input_path = f.name

        preprocessor = AudioPreprocessor(denoise=True, normalize=True)
        output_path = preprocessor.preprocess(input_path)
        assert Path(output_path).exists()
        Path(input_path).unlink()
        Path(output_path).unlink()

    def test_preprocess_custom_output_path(self, synthetic_audio):
        waveform, sr = synthetic_audio
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            sf.write(f.name, waveform, sr)
            input_path = f.name

        output_path = tempfile.mktemp(suffix=".wav")
        preprocessor = AudioPreprocessor(denoise=False, normalize=True)
        result = preprocessor.preprocess(input_path, output_path=output_path)
        assert result == output_path
        assert Path(output_path).exists()
        Path(input_path).unlink()
        Path(output_path).unlink()

    def test_extract_audio_features_valid(self, synthetic_audio):
        waveform, sr = synthetic_audio
        features = AudioPreprocessor.extract_audio_features(waveform, sr, 0.0, 1.0)
        assert "energy_mean" in features
        assert "spectral_centroid_mean" in features
        assert "zcr_mean" in features
        assert features["energy_mean"] > 0

    def test_extract_audio_features_short_segment(self, synthetic_audio):
        waveform, sr = synthetic_audio
        # Very short segment (less than 50ms)
        features = AudioPreprocessor.extract_audio_features(waveform, sr, 0.0, 0.01)
        assert features == {}

    def test_normalize_handles_silence(self):
        preprocessor = AudioPreprocessor(denoise=False, normalize=True)
        waveform = np.zeros(16000, dtype=np.float32)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            sf.write(f.name, waveform, 16000)
            input_path = f.name

        output_path = preprocessor.preprocess(input_path)
        assert Path(output_path).exists()
        Path(input_path).unlink()
        Path(output_path).unlink()
