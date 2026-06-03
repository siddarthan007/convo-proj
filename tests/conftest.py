"""Shared fixtures for the test suite.

Mocks heavy ML dependencies that aren't needed for unit testing logic.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import numpy as np

# Ensure repo root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Mock heavy dependencies that are imported at module level but not needed for testing
_MOCK_MODULES = [
    "whisperx",
    "whisperx.diarize",
    "speechbrain",
    "speechbrain.pretrained",
    "pyannote",
    "pyannote.audio",
    "pyannote.core",
]

for mod_name in _MOCK_MODULES:
    if mod_name not in sys.modules:
        sys.modules[mod_name] = MagicMock()

# Now we can safely import from the project modules
from core_pipeline import SpeakerSegment, MeetingTranscript  # noqa: E402


@pytest.fixture
def sample_segment():
    """A minimal SpeakerSegment for testing."""
    return SpeakerSegment(
        speaker_id="SPEAKER_00",
        start=0.0,
        end=5.0,
        text="Hello everyone, let's start the meeting.",
        language="en",
        language_confidence=0.98,
        is_code_switch=False,
        code_switch_languages=[],
    )


@pytest.fixture
def sample_segments():
    """A list of SpeakerSegments simulating a short meeting."""
    return [
        SpeakerSegment(
            speaker_id="SPEAKER_00",
            start=0.0,
            end=5.0,
            text="Hello everyone, let's start the meeting.",
            language="en",
            language_confidence=0.98,
        ),
        SpeakerSegment(
            speaker_id="SPEAKER_01",
            start=5.5,
            end=12.0,
            text="Sure, I will send the report by Friday.",
            language="en",
            language_confidence=0.95,
        ),
        SpeakerSegment(
            speaker_id="SPEAKER_00",
            start=12.5,
            end=18.0,
            text="Great. Can you also check the budget numbers?",
            language="en",
            language_confidence=0.97,
        ),
        SpeakerSegment(
            speaker_id="SPEAKER_02",
            start=18.5,
            end=25.0,
            text="I agree. We need to finalize the proposal by tomorrow.",
            language="en",
            language_confidence=0.96,
            is_interruption=True,
            interrupted_speaker="SPEAKER_00",
        ),
        SpeakerSegment(
            speaker_id="SPEAKER_01",
            start=25.5,
            end=30.0,
            text="Absolutely, I'll have it done today.",
            language="en",
            language_confidence=0.99,
        ),
    ]


@pytest.fixture
def sample_transcript(sample_segments):
    """A MeetingTranscript populated with sample segments."""
    return MeetingTranscript(
        meeting_id="test-meeting-001",
        audio_path="/tmp/test_meeting.wav",
        total_duration=30.0,
        segments=sample_segments,
        speakers=["SPEAKER_00", "SPEAKER_01", "SPEAKER_02"],
        dominant_language="en",
        languages_detected=["en"],
    )


@pytest.fixture
def synthetic_audio():
    """Generate a short synthetic audio waveform (1 second sine wave at 440Hz)."""
    sr = 16000
    duration = 1.0
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    waveform = 0.5 * np.sin(2 * np.pi * 440 * t).astype(np.float32)
    return waveform, sr
