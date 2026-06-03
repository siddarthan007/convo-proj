import os
import sys
import json
import argparse
import tempfile
import importlib.util
from pathlib import Path
from typing import Optional

import torch
from loguru import logger

try:
    import torchaudio          # noqa: F401  (needed by core_pipeline)
except ImportError:
    logger.warning("torchaudio not installed — core_pipeline features that depend on it may fail.")

import gradio as gr
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import track

console = Console()

try:
    import core_pipeline as _core
    import nlp_pipeline as _nlp

    MeetingPipeline  = _core.MeetingPipeline
    MeetingTranscript = _core.MeetingTranscript
    SpeakerSegment   = _core.SpeakerSegment
    NLPPipeline      = _nlp.NLPPipeline
    MeetingAnalysis  = _nlp.MeetingAnalysis
except ImportError as _e:
    logger.warning(f"Could not import pipeline modules: {_e}. Demo mode will use fallbacks.")
    MeetingPipeline = MeetingTranscript = SpeakerSegment = None
    NLPPipeline = MeetingAnalysis = None



def _print_full_report(transcript, analysis):

    console.rule("[bold green]MEETING REPORT")

    console.print(Panel(
        analysis.overall_summary,
        title="📋 Meeting Summary",
        border_style="blue",
    ))

    if analysis.all_action_items:
        console.print("\n[bold]✅ Action Items:[/]")
        for item in analysis.all_action_items:
            priority_color = {"high": "red", "medium": "yellow", "low": "green"}.get(item.priority, "white")
            console.print(
                f"  [{priority_color}][{item.priority.upper()}][/{priority_color}] "
                f"[cyan]{item.assignee}[/cyan]: {item.text}"
                + (f" → by {item.deadline}" if item.deadline else "")
            )

    console.print("\n[bold]👥 Per-Speaker Summaries:[/]")
    for spk, profile in analysis.speaker_profiles.items():
        emo_emoji = {"joy": "😊", "neutral": "😐", "anger": "😠", "fear": "😨", "sadness": "😢", "surprise": "😲"}.get(profile.dominant_emotion, "❓")
        console.print(f"\n  [bold cyan]{spk}[/] {emo_emoji}")
        console.print(f"  Talk: {profile.talk_time_percentage:.1f}% | Words: {profile.word_count} | Sentiment: {profile.avg_sentiment:+.2f}")
        console.print(f"  {profile.summary}")

    console.print("\n[bold]⚡ Interruption Analysis:[/]")
    for spk, count in analysis.interruption_analysis.get("interruptions_caused", {}).items():
        received = analysis.interruption_analysis.get("interruptions_received", {}).get(spk, 0)
        console.print(f"  {spk}: caused {count}, received {received}")

    console.print("\n[bold]🌍 Multilingual / Code-Switching:[/]")
    cs = analysis.code_switch_analysis
    console.print(f"  Code-switch instances: {cs.get('code_switch_segments', 0)}")
    console.print(f"  Languages detected: {list(cs.get('language_frequency', {}).keys())}")
    console.print(f"  Multilingual speakers: {list(cs.get('multilingual_speakers', {}).keys())}")

    console.print("\n[bold]📊 Engagement Scores:[/]")
    for spk, score in analysis.conversational_analytics.get("engagement_scores", {}).items():
        bar = "█" * int(score / 5) + "░" * (20 - int(score / 5))
        console.print(f"  {spk}: {bar} {score:.1f}/100")

STYLE_BLOCK = """
<style>
.dashboard-container {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
    gap: 20px;
    padding: 10px;
    font-family: system-ui, -apple-system, sans-serif;
}
.dashboard-container-analytics {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
    gap: 20px;
    padding: 10px;
    font-family: system-ui, -apple-system, sans-serif;
}
.dashboard-card {
    background: #ffffff;
    border-radius: 12px;
    box-shadow: 0 4px 10px rgba(0,0,0,0.04);
    border: 1px solid #eef2f3;
    padding: 20px;
    display: flex;
    flex-direction: column;
    transition: all 0.2s ease;
    color: #2c3e50;
}
.dashboard-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 16px rgba(0,0,0,0.08);
}
.dashboard-text-primary {
    color: #2c3e50;
}
.dashboard-text-secondary {
    color: #7f8c8d;
}
.dashboard-stats-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
    margin-bottom: 15px;
    text-align: center;
    background: #fafbfc;
    padding: 8px;
    border-radius: 8px;
    border: 1px solid #f1f2f6;
}
.dashboard-summary-box {
    margin: 4px 0 0 0;
    color: #57606f;
    font-size: 12px;
    line-height: 1.5;
    font-style: italic;
    background: #fdfdfd;
    padding: 8px;
    border-left: 3px solid #1a73e8;
    border-radius: 0 4px 4px 0;
}
.dashboard-progress-track {
    background: #eef2f3;
    border-radius: 8px;
    height: 6px;
    width: 100%;
    overflow: hidden;
}
.dashboard-divider {
    margin-top: 15px;
    border-top: 1px solid #f1f2f6;
    padding-top: 10px;
}
.dashboard-list-item-border {
    border-bottom: 1px solid #f1f2f6;
}

/* Dark mode overrides (Gradio adds class 'dark' to body or parent elements) */
.dark .dashboard-card {
    background: #1e2530 !important;
    border: 1px solid #2d3748 !important;
    box-shadow: 0 4px 10px rgba(0,0,0,0.2) !important;
    color: #f3f4f6 !important;
}
.dark .dashboard-text-primary {
    color: #f3f4f6 !important;
}
.dark .dashboard-text-secondary {
    color: #9ca3af !important;
}
.dark .dashboard-stats-grid {
    background: #111827 !important;
    border: 1px solid #2d3748 !important;
}
.dark .dashboard-summary-box {
    background: #111827 !important;
    color: #d1d5db !important;
}
.dark .dashboard-progress-track {
    background: #374151 !important;
}
.dark .dashboard-divider {
    border-top: 1px solid #2d3748 !important;
}
.dark .dashboard-list-item-border {
    border-bottom: 1px solid #2d3748 !important;
}
</style>
"""

def generate_speaker_profiles_html(speaker_profiles):
    if not speaker_profiles:
        return '<div style="color: var(--body-text-color-subdued, #7f8c8d); font-style: italic; text-align: center; padding: 20px;">No speaker profiles available.</div>'
        
    html = STYLE_BLOCK
    html += '<div class="dashboard-container">'
    for spk, profile in speaker_profiles.items():
        dominant_emotion = getattr(profile, "dominant_emotion", "neutral") or "neutral"
        talk_time_percentage = getattr(profile, "talk_time_percentage", 0.0) or 0.0
        word_count = getattr(profile, "word_count", 0) or 0
        avg_speaking_rate_wpm = getattr(profile, "avg_speaking_rate_wpm", 0.0) or 0.0
        avg_sentiment = getattr(profile, "avg_sentiment", 0.0) or 0.0
        summary = getattr(profile, "summary", "No summary available.") or "No summary available."
        action_items = getattr(profile, "action_items", []) or []

        emo_emoji = {
            "joy": "😊", "neutral": "😐", "anger": "😠", "fear": "😨", 
            "sadness": "😢", "surprise": "😲", "disgust": "🤢",
            "happy": "😊", "angry": "😠", "sad": "😢"
        }.get(dominant_emotion.lower(), "👤")
        
        sent_style = 'color: #2ecc71;' if avg_sentiment > 0.1 else ('color: #e74c3c;' if avg_sentiment < -0.1 else '')
        sent_class = '' if (avg_sentiment > 0.1 or avg_sentiment < -0.1) else 'class="dashboard-text-secondary"'
        
        action_html = ""
        if action_items:
            action_html += '<div class="dashboard-divider">'
            action_html += '<strong style="font-size: 13px;" class="dashboard-text-primary">📝 Tasks Assigned:</strong>'
            action_html += '<ul style="margin: 5px 0 0 0; padding-left: 20px; font-size: 12px; line-height: 1.4;" class="dashboard-text-primary">'
            for item in action_items:
                prio = getattr(item, "priority", "medium") or "medium"
                text = getattr(item, "text", "") or ""
                deadline = getattr(item, "deadline", None)
                prio_color = {"high": "#e74c3c", "medium": "#f39c12", "low": "#2ecc71"}.get(prio.lower(), "#95a5a6")
                action_html += f'<li style="margin-bottom: 5px;">' \
                              f'<span style="background-color: {prio_color}; color: white; padding: 1px 5px; font-size: 9px; border-radius: 3px; font-weight: bold; margin-right: 5px; display: inline-block; vertical-align: middle;">{prio.upper()}</span>' \
                              f'<span style="vertical-align: middle;" class="dashboard-text-primary">{text}</span>'
                if deadline:
                    action_html += f' <span class="dashboard-text-secondary" style="font-size: 10px; vertical-align: middle;">(by {deadline})</span>'
                action_html += '</li>'
            action_html += '</ul></div>'
        else:
            action_html += '<div class="dashboard-divider" style="font-size: 12px; font-style: italic;"><span class="dashboard-text-secondary">No action items assigned.</span></div>'

        html += f"""
        <div class="dashboard-card">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
                <div style="display: flex; align-items: center; gap: 8px;">
                    <span style="font-size: 24px;">{emo_emoji}</span>
                    <span style="font-size: 16px; font-weight: bold;" class="dashboard-text-primary">{spk}</span>
                </div>
                <span style="background: rgba(66, 133, 244, 0.15); color: #4285f4; font-size: 11px; font-weight: 600; padding: 3px 8px; border-radius: 12px;">
                    🗣️ {talk_time_percentage:.1f}% Talk Time
                </span>
            </div>
            
            <div class="dashboard-stats-grid">
                <div>
                    <div style="font-size: 9px; text-transform: uppercase;" class="dashboard-text-secondary">Words</div>
                    <div style="font-size: 13px; font-weight: bold;" class="dashboard-text-primary">{word_count}</div>
                </div>
                <div>
                    <div style="font-size: 9px; text-transform: uppercase;" class="dashboard-text-secondary">Speaking Rate</div>
                    <div style="font-size: 13px; font-weight: bold;" class="dashboard-text-primary">{avg_speaking_rate_wpm:.0f} <span style="font-size: 8px; font-weight: normal;" class="dashboard-text-secondary">wpm</span></div>
                </div>
                <div>
                    <div style="font-size: 9px; text-transform: uppercase;" class="dashboard-text-secondary">Sentiment</div>
                    <div style="font-size: 13px; font-weight: bold; {sent_style}" {sent_class}>{avg_sentiment:+.2f}</div>
                </div>
            </div>
            
            <div style="flex-grow: 1;">
                <strong style="font-size: 13px;" class="dashboard-text-primary">📝 Key Summary:</strong>
                <p class="dashboard-summary-box">
                    "{summary}"
                </p>
            </div>
            
            {action_html}
        </div>
        """
    html += '</div>'
    return html

def generate_analytics_dashboard_html(analytics):
    if not analytics:
        return '<div style="color: var(--body-text-color-subdued, #7f8c8d); font-style: italic; text-align: center; padding: 20px;">No analytics data available.</div>'
        
    talk_time = analytics.get("talk_time", {})
    silence_pct = talk_time.get("silence_percentage", 0.0) or 0.0
    talking_pct = max(0.0, 100.0 - silence_pct)
    talking_sec = talk_time.get("talking_time_seconds", 0.0) or 0.0
    silence_sec = talk_time.get("silence_seconds", 0.0) or 0.0
    
    turn_taking = analytics.get("turn_taking", {})
    turns_by_speaker = turn_taking.get("turns_per_speaker", {}) or {}
    total_turns = sum(turns_by_speaker.values())
    
    interruption_network = analytics.get("interruption_network", {}) or {}
    total_int = interruption_network.get("total_interruptions", 0) or 0
    
    engagement_html = ""
    engagement_scores = analytics.get("engagement_scores", {}) or {}
    for spk, score in engagement_scores.items():
        score = score or 0.0
        engagement_html += f"""
        <div style="margin-bottom: 12px;">
            <div style="display: flex; justify-content: space-between; font-size: 12px; font-weight: bold; margin-bottom: 4px;" class="dashboard-text-primary">
                <span>👤 {spk}</span>
                <span>{score:.1f}/100</span>
            </div>
            <div class="dashboard-progress-track">
                <div style="background: linear-gradient(90deg, #4285f4, #34a853); width: {score}%; height: 100%; border-radius: 8px;"></div>
            </div>
        </div>
        """
    
    html = STYLE_BLOCK
    html += f"""
    <div class="dashboard-container-analytics">
        <div class="dashboard-card">
            <h3 style="margin: 0 0 15px 0; font-size: 14px; font-weight: bold; border-bottom: 2px solid #4285f4; padding-bottom: 5px; display: flex; align-items: center; gap: 8px;" class="dashboard-text-primary">⏱️ Talk vs Silence</h3>
            <div style="display: flex; align-items: center; gap: 15px; margin-bottom: 15px;">
                <div style="font-size: 28px;">🎙️</div>
                <div>
                    <div style="font-size: 20px; font-weight: bold; color: #34a853;">{talking_pct:.1f}%</div>
                    <div style="font-size: 11px;" class="dashboard-text-secondary">Talking Time ({talking_sec:.1f}s)</div>
                </div>
            </div>
            <div style="display: flex; align-items: center; gap: 15px;">
                <div style="font-size: 28px;">🤫</div>
                <div>
                    <div style="font-size: 20px; font-weight: bold;" class="dashboard-text-secondary">{silence_pct:.1f}%</div>
                    <div style="font-size: 11px;" class="dashboard-text-secondary">Silence Time ({silence_sec:.1f}s)</div>
                </div>
            </div>
        </div>
        
        <div class="dashboard-card">
            <h3 style="margin: 0 0 15px 0; font-size: 14px; font-weight: bold; border-bottom: 2px solid #ea4335; padding-bottom: 5px; display: flex; align-items: center; gap: 8px;" class="dashboard-text-primary">💬 Conversational Flow</h3>
            <div class="dashboard-list-item-border" style="display: flex; justify-content: space-between; margin-bottom: 12px; padding-bottom: 8px;">
                <span style="font-size: 12px;" class="dashboard-text-secondary">🔄 Total Conversational Turns</span>
                <span style="font-size: 14px; font-weight: bold;" class="dashboard-text-primary">{total_turns}</span>
            </div>
            <div class="dashboard-list-item-border" style="display: flex; justify-content: space-between; margin-bottom: 12px; padding-bottom: 8px;">
                <span style="font-size: 12px;" class="dashboard-text-secondary">⚡ Interruption Instances</span>
                <span style="font-size: 14px; font-weight: bold; color: #ea4335;">{total_int}</span>
            </div>
            <div style="display: flex; justify-content: space-between;">
                <span style="font-size: 12px;" class="dashboard-text-secondary">📢 Monologue Instances</span>
                <span style="font-size: 14px; font-weight: bold; color: #fbbc04;">{sum(turn_taking.get("monologue_instances", {}).values())}</span>
            </div>
        </div>
        
        <div class="dashboard-card">
            <h3 style="margin: 0 0 15px 0; font-size: 14px; font-weight: bold; border-bottom: 2px solid #34a853; padding-bottom: 5px; display: flex; align-items: center; gap: 8px;" class="dashboard-text-primary">📊 Speaker Engagement</h3>
            <div style="max-height: 120px; overflow-y: auto;">
                {engagement_html or '<div style="font-style: italic;"><span class="dashboard-text-secondary">No scores available.</span></div>'}
            </div>
        </div>
    </div>
    """
    return html

def generate_multilingual_html(cs_analysis):
    if not cs_analysis:
        return '<div style="color: var(--body-text-color-subdued, #7f8c8d); font-style: italic; text-align: center; padding: 20px;">No multilingual analysis available.</div>'
        
    total_segs = cs_analysis.get("total_segments", 0) or 0
    cs_segs = cs_analysis.get("code_switch_segments", 0) or 0
    cs_pct = cs_analysis.get("code_switch_percentage", 0.0) or 0.0
    
    lang_freq = cs_analysis.get("language_frequency", {}) or {}
    lang_badges = ""
    for lang, count in lang_freq.items():
        lang_name = {
            "en": "English", "zh": "Chinese", "fr": "French", "de": "German",
            "es": "Spanish", "ja": "Japanese", "ar": "Arabic", "hi": "Hindi",
            "pt": "Portuguese", "ru": "Russian", "pl": "Polish"
        }.get(lang.lower(), lang.upper())
        lang_badges += f"""
        <div style="background: rgba(66, 133, 244, 0.1); color: #4285f4; font-weight: bold; border-radius: 8px; padding: 8px 12px; display: inline-flex; flex-direction: column; align-items: center; min-width: 80px; text-align: center; border: 1px solid rgba(66, 133, 244, 0.2);">
            <span style="font-size: 9px; text-transform: uppercase; font-weight: normal;" class="dashboard-text-secondary">{lang_name}</span>
            <span style="font-size: 14px; margin-top: 4px; color: #4285f4;">{count} segs</span>
        </div>
        """
    
    speakers = cs_analysis.get("multilingual_speakers", {}) or {}
    speakers_html = ""
    for spk, langs in speakers.items():
        lang_names = [{
            "en": "English", "zh": "Chinese", "fr": "French", "de": "German",
            "es": "Spanish", "ja": "Japanese", "ar": "Arabic", "hi": "Hindi",
            "pt": "Portuguese", "ru": "Russian", "pl": "Polish"
        }.get(l.lower(), l.upper()) for l in langs]
        speakers_html += f"""
        <div class="dashboard-list-item-border" style="display: flex; justify-content: space-between; align-items: center; padding: 8px 0;">
            <strong style="font-size: 13px;" class="dashboard-text-primary">👤 {spk}</strong>
            <span style="font-size: 12px; color: #2ecc71; font-weight: 600;">{", ".join(lang_names)}</span>
        </div>
        """
    if not speakers_html:
        speakers_html = '<div style="font-style: italic; font-size: 12px; padding: 5px 0;"><span class="dashboard-text-secondary">No multilingual speakers detected.</span></div>'

    html = STYLE_BLOCK
    html += f"""
    <div class="dashboard-container-analytics">
        <div class="dashboard-card">
            <h3 style="margin: 0 0 15px 0; font-size: 14px; font-weight: bold; border-bottom: 2px solid #8e44ad; padding-bottom: 5px; display: flex; align-items: center; gap: 8px;" class="dashboard-text-primary">🌍 Code-Switching</h3>
            <div style="display: flex; align-items: center; gap: 15px; margin-bottom: 15px;">
                <div style="font-size: 28px;">🔀</div>
                <div>
                    <div style="font-size: 20px; font-weight: bold; color: #8e44ad;">{cs_pct:.1f}%</div>
                    <div style="font-size: 11px;" class="dashboard-text-secondary">Segments with language shift ({cs_segs} / {total_segs})</div>
                </div>
            </div>
            <p style="font-size: 11px; margin: 0; line-height: 1.4;" class="dashboard-text-secondary">
                Language shift tracks turn boundaries where a speaker switched languages relative to the previous turn.
            </p>
        </div>
        
        <div class="dashboard-card">
            <h3 style="margin: 0 0 15px 0; font-size: 14px; font-weight: bold; border-bottom: 2px solid #2980b9; padding-bottom: 5px; display: flex; align-items: center; gap: 8px;" class="dashboard-text-primary">🗣️ Languages Detected</h3>
            <div style="display: flex; flex-wrap: wrap; gap: 10px; margin-top: 10px;">
                {lang_badges or '<div style="font-style: italic;"><span class="dashboard-text-secondary">No language metrics available.</span></div>'}
            </div>
        </div>
        
        <div class="dashboard-card">
            <h3 style="margin: 0 0 15px 0; font-size: 14px; font-weight: bold; border-bottom: 2px solid #27ae60; padding-bottom: 5px; display: flex; align-items: center; gap: 8px;" class="dashboard-text-primary">👥 Multilingual Speakers</h3>
            <div style="max-height: 120px; overflow-y: auto; margin-top: 10px;">
                {speakers_html}
            </div>
        </div>
    </div>
    """
    return html

def build_gradio_ui(hf_token: str) -> gr.Blocks:


    with gr.Blocks(title="🎙️ Multilingual Meeting Assistant") as demo:

        gr.Markdown()

        pipeline_state = gr.State(value=None)
        transcript_state = gr.State(value=None)
        analysis_state = gr.State(value=None)

        with gr.Row():
            with gr.Column(scale=1):
                audio_input = gr.Audio(
                    label="📁 Upload Meeting Audio",
                    type="filepath",
                    sources=["upload", "microphone"],
                )
                num_speakers = gr.Slider(
                    label="Expected Number of Speakers (0 = auto-detect)",
                    minimum=0,
                    maximum=10,
                    step=1,
                    value=0,
                )
                primary_lang = gr.Dropdown(
                    label="Primary Meeting Language (optional hint)",
                    choices=["auto", "en", "zh", "fr", "de", "es", "ja", "ar", "hi", "pt", "ru"],
                    value="auto",
                )
                with gr.Row():
                    process_btn = gr.Button("🚀 Process Audio", variant="primary")

                status_box = gr.Textbox(
                    label="Status",
                    value="Ready. Upload audio.",
                    interactive=False,
                    lines=2,
                )

            with gr.Column(scale=2):
                gr.Markdown("### 📋 Meeting Summary")
                summary_box = gr.Textbox(
                    label="Overall Summary",
                    lines=4,
                    interactive=False,
                )
                with gr.Row():
                    sentiment_badge = gr.Label(label="Meeting Sentiment")
                    emotion_badge = gr.Label(label="Dominant Emotion")

        with gr.Tabs():
            with gr.Tab("📜 Transcript"):
                transcript_display = gr.Dataframe(
                    headers=["Speaker", "Time", "Text", "Language", "Emotion", "Sentiment", "Interrupted?"],
                    datatype=["str", "str", "str", "str", "str", "number", "bool"],
                    label="Speaker-Labeled Transcript",
                    wrap=True,
                )

            with gr.Tab("✅ Action Items"):
                action_items_display = gr.Dataframe(
                    headers=["Assignee", "Action Item", "Priority", "Deadline", "Confidence"],
                    datatype=["str", "str", "str", "str", "number"],
                    label="Extracted Action Items",
                )

            with gr.Tab("👥 Speaker Profiles & Summaries"):
                speaker_profiles_display = gr.HTML(label="Speaker Profiles")
 
            with gr.Tab("📊 Analytics"):
                with gr.Row():
                    analytics_json = gr.HTML(label="Conversational Analytics Dashboard")
                talk_time_plot = gr.Plot(label="Talk Time Distribution")
                emotion_plot = gr.Plot(label="Emotion Timeline")
                interruptions_plot = gr.Plot(label="Interruptions by Speaker")
 
            with gr.Tab("🌍 Multilingual Analysis"):
                multilingual_display = gr.HTML(label="Language & Code-Switch Dashboard")

            with gr.Tab("📄 Raw JSON"):
                raw_json_display = gr.JSON(label="Full Analysis JSON")
                download_btn = gr.Button("⬇️ Download Report")
                download_file = gr.File(label="Download", visible=False)

        def initialize_pipeline():
            try:
                pipe = MeetingPipeline(
                    hf_token=hf_token,
                    asr_model="large-v3",
                    device="auto",
                )
                return pipe, "Pipeline initialized ✓"
            except Exception as e:
                logger.exception(f"Pipeline initialization failed: {e}")
                return None, f"Error initializing pipeline: {type(e).__name__}: {e}"

        def process_audio_fn(audio_path, num_spk, lang, pipe):
            _N = 12
            if audio_path is None:
                return [None] * _N + ["Please upload an audio file."]

            nlp = None
            try:
                if MeetingPipeline is None:
                    return [None] * _N + ["❌ Pipeline modules failed to load. Check the terminal for the import error."]

                if pipe is None:
                    pipe, msg = initialize_pipeline()
                    if pipe is None:
                        return [None] * _N + [msg]

                num_spk = int(num_spk) if num_spk > 0 else None
                hint_lang = lang if lang != "auto" else None

                transcript = pipe.process(audio_path, primary_language=hint_lang)
                
                import gc
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                
                nlp = NLPPipeline(device="auto")
                analysis = nlp.analyze(transcript)

                return _format_outputs(transcript, analysis) + ["✅ Processing complete!"]
            except Exception as e:
                logger.exception(e)
                return [None] * _N + [f"Error: {str(e)}"]
            finally:
                if nlp is not None:
                    del nlp
                import gc
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()



        def _format_outputs(transcript, analysis):

            import plotly.graph_objects as go
            import plotly.express as px
            import pandas as pd

            rows = []
            for seg in transcript.segments:
                rows.append([
                    seg.speaker_id,
                    f"{seg.start:.1f}s - {seg.end:.1f}s",
                    seg.text,
                    seg.language,
                    seg.emotion or "neutral",
                    round(seg.sentiment_score or 0, 2),
                    seg.is_interruption,
                ])

            action_rows = [
                [
                    item.assignee, item.text, item.priority,
                    item.deadline or "-", round(item.confidence, 2)
                ]
                for item in analysis.all_action_items
            ]

            tt_data = analysis.conversational_analytics["talk_time"]["per_speaker_seconds"]
            silence = analysis.conversational_analytics["talk_time"]["silence_seconds"]
            labels = list(tt_data.keys()) + ["Silence"]
            values = list(tt_data.values()) + [silence]

            talk_fig = go.Figure(data=[go.Pie(
                labels=labels,
                values=values,
                hole=0.4,
                marker_colors=["#4285f4", "#ea4335", "#fbbc04", "#34a853", "#8e8e8e"],
            )])
            talk_fig.update_layout(title="Talk Time Distribution", height=350)

            emotion_data = []
            emotion_colors = {
                "joy": "#ffd700", "neutral": "#8e8e8e", "anger": "#ff4444",
                "fear": "#9b59b6", "sadness": "#3498db", "surprise": "#e67e22",
                "disgust": "#27ae60",
            }
            for seg in transcript.segments:
                emotion_data.append({
                    "Start": seg.start,
                    "Speaker": seg.speaker_id,
                    "Emotion": seg.emotion or "neutral",
                    "Duration": seg.duration,
                    "Text": seg.text[:40] + "..." if len(seg.text) > 40 else seg.text,
                })

            emo_df = pd.DataFrame(emotion_data)
            emo_fig = px.scatter(
                emo_df,
                x="Start",
                y="Speaker",
                color="Emotion",
                size="Duration",
                hover_data=["Text"],
                color_discrete_map=emotion_colors,
                title="Emotion Timeline per Speaker",
            )
            emo_fig.update_layout(height=300)

            interruptions_caused = analysis.interruption_analysis.get("interruptions_caused", {})
            spk_labels = list(interruptions_caused.keys())
            spk_vals = list(interruptions_caused.values())
            if not spk_labels:
                spk_labels = ["No Interruptions"]
                spk_vals = [0]
            
            int_df = pd.DataFrame({"Speaker": spk_labels, "Interruptions": spk_vals})
            int_fig = px.bar(int_df, x="Speaker", y="Interruptions", title="Interruptions by Speaker", color_discrete_sequence=["#e74c3c"])
            int_fig.update_layout(height=300)

            sentiment_counts = {"positive": 0, "neutral": 0, "negative": 0}
            for seg in transcript.segments:
                score = seg.sentiment_score or 0
                if score > 0.2:
                    sentiment_counts["positive"] += 1
                elif score < -0.2:
                    sentiment_counts["negative"] += 1
                else:
                    sentiment_counts["neutral"] += 1
            total_sent = sum(sentiment_counts.values()) or 1
            sentiment_scores = {k: v / total_sent for k, v in sentiment_counts.items() if v > 0}

            emotion_counts = {}
            for seg in transcript.segments:
                emo = seg.emotion or "neutral"
                emotion_counts[emo] = emotion_counts.get(emo, 0) + 1
            total_emo = sum(emotion_counts.values()) or 1
            emotion_scores = {k: v / total_emo for k, v in emotion_counts.items() if v > 0}

            return [
                analysis.overall_summary,
                sentiment_scores,
                emotion_scores,
                rows,
                action_rows,
                generate_speaker_profiles_html(analysis.speaker_profiles),
                generate_analytics_dashboard_html(analysis.conversational_analytics),
                talk_fig,
                emo_fig,
                int_fig,
                generate_multilingual_html(analysis.code_switch_analysis),
                analysis.to_dict(),
            ]

        output_components = [
            summary_box, sentiment_badge, emotion_badge,
            transcript_display, action_items_display,
            speaker_profiles_display, analytics_json,
            talk_time_plot, emotion_plot, interruptions_plot,
            multilingual_display, raw_json_display,
        ]

        process_btn.click(
            fn=process_audio_fn,
            inputs=[audio_input, num_speakers, primary_lang, pipeline_state],
            outputs=output_components + [status_box],
        )



    return demo


def main():
    parser = argparse.ArgumentParser(description="Multilingual Speaker-Aware Meeting Assistant")
    parser.add_argument("--audio", type=str, help="Path to audio file")
    parser.add_argument("--output", type=str, default="./meeting_analysis.json", help="Output JSON path")
    parser.add_argument("--hf_token", type=str, default=os.getenv("HF_TOKEN"), help="HuggingFace token")
    parser.add_argument("--num_speakers", type=int, default=None, help="Number of speakers (None=auto)")
    parser.add_argument("--asr_model", type=str, default="large-v3", help="Whisper model size")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto/cpu/cuda")

    parser.add_argument("--ui", action="store_true", help="Launch Gradio web UI")

    args = parser.parse_args()

    if args.ui:
        if not args.hf_token:
            console.print("[red]Error: --hf_token required for web UI.[/]")
            sys.exit(1)
        ui = build_gradio_ui(args.hf_token)
        launch_kwargs = dict(
            server_name="0.0.0.0",
            server_port=7860,
            share=False,
            show_error=True,
        )
        try:
            ui.launch(
                **launch_kwargs,
                theme=gr.themes.Soft(primary_hue="blue"),
            )
        except TypeError:
            logger.debug("Gradio theme kwarg not supported in this version, launching without theme.")
            ui.launch(**launch_kwargs)
        return

    if args.audio:
        if not args.hf_token:
            console.print("[red]Error: --hf_token required for audio processing.[/]")
            sys.exit(1)

        pipe = MeetingPipeline(
            hf_token=args.hf_token,
            asr_model=args.asr_model,
            num_speakers=args.num_speakers,
            device=args.device,
        )

        transcript = pipe.process(args.audio)
        pipe.save_transcript(transcript, args.output.replace(".json", "_transcript.json"))

        nlp = NLPPipeline(device=args.device)
        analysis = nlp.analyze(transcript)
        analysis.save(args.output)

        _print_full_report(transcript, analysis)
        console.print(f"\n[bold green]✅ Report saved to: {args.output}[/]")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
