import os
os.environ["PATH"] += os.pathsep + r"C:\athena\ffmpeg-2025-12-04-git-d6458f6a8b-full_build\bin"

import argparse
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple, Any

import numpy as np
import librosa
import moviepy.editor as mp
import whisper
import textwrap


# ==========================
# DATA CLASSES
# ==========================

@dataclass
class AudioFeatures:
    duration_sec: float
    avg_volume: float
    volume_std: float
    pitch_mean: float
    pitch_std: float
    num_pauses: int
    pause_ratio: float  # total_pause_time / duration
    hesitation_index: float  # pauses per minute


@dataclass
class DeliveryScores:
    clarity: float
    energy: float
    confidence: float
    overall: float
    negatives: Dict[str, Any]


@dataclass
class ContentScores:
    problem_clarity: float
    product_differentiation: float
    business_model_strength: float
    market_opportunity: float
    revenue_logic: float
    competition_awareness: float
    overall: float
    structure: Dict[str, Any]


@dataclass
class SharkPersona:
    name: str
    role: str
    focus_fields: List[str]


# ==========================
# AUDIO / VIDEO PROCESSING
# ==========================

def extract_audio_from_video(video_path: str, output_wav: str) -> str:
    """Extracts mono WAV audio from a video file."""
    clip = mp.VideoFileClip(video_path)
    clip.audio.write_audiofile(output_wav, fps=16000, nbytes=2, codec="pcm_s16le")
    clip.close()
    return output_wav


def extract_audio_features(audio_path: str, sr: int = 16000) -> AudioFeatures:
    """Extract low-level audio features: volume, pauses, pitch, etc."""
    y, sr = librosa.load(audio_path, sr=sr, mono=True)
    duration = librosa.get_duration(y=y, sr=sr)

    # Volume (RMS)
    hop_length = 512
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop_length)[0]
    avg_volume = float(np.mean(rms))
    volume_std = float(np.std(rms))

    # Pauses: frames where RMS below a percentile threshold
    threshold = np.percentile(rms, 20)  # bottom 20% energy treated as "silence"
    is_silent = rms < threshold
    frame_times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_length)

    num_pauses = 0
    total_silence = 0.0
    in_silence = False
    silence_start = 0.0

    for t, silent in zip(frame_times, is_silent):
        if silent and not in_silence:
            in_silence = True
            silence_start = t
        elif not silent and in_silence:
            in_silence = False
            silence_dur = t - silence_start
            if silence_dur >= 0.25:  # consider pauses longer than 250 ms
                num_pauses += 1
                total_silence += silence_dur

    # Handle case where file ends in silence
    if in_silence:
        silence_dur = duration - silence_start
        if silence_dur >= 0.25:
            num_pauses += 1
            total_silence += silence_dur

    pause_ratio = total_silence / duration if duration > 0 else 0.0
    hesitation_index = num_pauses / (duration / 60.0) if duration > 0 else 0.0

    # Pitch (F0) using librosa.yin
    try:
        f0 = librosa.yin(
            y,
            fmin=librosa.note_to_hz('C2'),
            fmax=librosa.note_to_hz('C7'),
            sr=sr
        )
        f0 = np.array(f0)
        voiced = f0[f0 > 0]
        if len(voiced) > 0:
            pitch_mean = float(np.mean(voiced))
            pitch_std = float(np.std(voiced))
        else:
            pitch_mean = 0.0
            pitch_std = 0.0
    except Exception:
        pitch_mean = 0.0
        pitch_std = 0.0

    return AudioFeatures(
        duration_sec=duration,
        avg_volume=avg_volume,
        volume_std=volume_std,
        pitch_mean=pitch_mean,
        pitch_std=pitch_std,
        num_pauses=num_pauses,
        pause_ratio=pause_ratio,
        hesitation_index=hesitation_index,
    )


# ==========================
# SPEECH-TO-TEXT (ASR)
# ==========================

def transcribe_audio(audio_path: str, model_name: str = "small") -> str:
    """Use Whisper to transcribe speech to text."""
    model = whisper.load_model(model_name)
    result = model.transcribe(audio_path, language="en")
    return result["text"]


# ==========================
# DELIVERY ANALYSIS
# ==========================

def detect_filler_words(transcript: str) -> Dict[str, Any]:
    filler_list = ["um", "uh", "like", "you know", "actually", "basically", "right?", "sort of", "kind of"]
    t = transcript.lower()
    counts = {}
    for f in filler_list:
        counts[f] = len(re.findall(r"\b" + re.escape(f) + r"\b", t))
    total = sum(counts.values())
    total_words = max(len(t.split()), 1)
    filler_per_100 = total / total_words * 100
    return {"counts": counts, "total": total, "per_100_words": filler_per_100}


def compute_delivery_scores(
    audio_feats: AudioFeatures,
    transcript: str,
    filler_stats: Dict[str, Any],
) -> DeliveryScores:
    """
    Simple heuristic scoring model:
    - Start from 80 for each dimension
    - Subtract penalties for issues
    """
    clarity = 80.0
    energy = 80.0
    confidence = 80.0

    negatives = {}

    # Hesitation penalty
    if audio_feats.hesitation_index > 20:  # pauses per minute
        penalty = min(30, (audio_feats.hesitation_index - 20) * 0.5)
        clarity -= penalty
        confidence -= penalty * 0.7
        negatives["high_hesitation"] = audio_feats.hesitation_index

    # Pause ratio penalty (too many pauses)
    if audio_feats.pause_ratio > 0.4:
        penalty = (audio_feats.pause_ratio - 0.4) * 80
        clarity -= penalty * 0.7
        confidence -= penalty * 0.5
        negatives["too_many_pauses"] = audio_feats.pause_ratio

    # Monotone pitch penalty
    if 0 < audio_feats.pitch_std < 15:
        penalty = (15 - audio_feats.pitch_std) * 1.5
        energy -= penalty
        negatives["monotone_pitch"] = audio_feats.pitch_std

    # Volume variation penalty
    if audio_feats.volume_std < 0.01:
        energy -= 15
        negatives["flat_volume"] = audio_feats.volume_std

    # Filler words penalty
    if filler_stats["per_100_words"] > 3:
        penalty = min(25, (filler_stats["per_100_words"] - 3) * 1.5)
        clarity -= penalty
        confidence -= penalty * 0.5
        negatives["filler_words_density"] = filler_stats["per_100_words"]

    # Clip to [0, 100]
    clarity = float(np.clip(clarity, 0, 100))
    energy = float(np.clip(energy, 0, 100))
    confidence = float(np.clip(confidence, 0, 100))

    overall = float(np.clip((clarity + energy + confidence) / 3.0, 0, 100))

    return DeliveryScores(
        clarity=clarity,
        energy=energy,
        confidence=confidence,
        overall=overall,
        negatives=negatives,
    )


# ==========================
# CONTENT & BUSINESS LOGIC
# ==========================

def keyword_based_score(text: str, keywords: List[str], base: float = 40.0, weight: float = 8.0) -> float:
    """Very simple keyword frequency-based scoring heuristic."""
    t = text.lower()
    count = 0
    for kw in keywords:
        count += t.count(kw.lower())
    score = base + weight * count
    score = float(np.clip(score, 0, 100))
    # Very short pitches cannot score extremely high
    if len(t.split()) < 60:
        score *= 0.8
    return float(score)


def detect_pitch_structure(transcript: str) -> Dict[str, Any]:
    """
    Naive detection of:
      - Hook (first 1–2 sentences)
      - Problem
      - Solution
      - Ask
    """
    t = transcript.lower()
    structure = {
        "hook": None,
        "problem": None,
        "solution": None,
        "ask": None,
    }

    sentences = re.split(r"(?<=[.!?])\s+", transcript.strip())
    lower_sentences = [s.lower() for s in sentences]

    # Hook → first 1–2 sentences
    structure["hook"] = " ".join(sentences[:2]) if sentences else ""

    # Problem
    for s, ls in zip(sentences, lower_sentences):
        if any(w in ls for w in ["problem", "pain", "struggle", "issue", "challenge"]):
            structure["problem"] = s
            break

    # Solution
    for s, ls in zip(sentences, lower_sentences):
        if any(w in ls for w in ["solution", "we built", "we are building", "we offer", "our product"]):
            structure["solution"] = s
            break

    # Ask
    for s, ls in zip(sentences, lower_sentences):
        if any(w in ls for w in ["we are asking", "we are raising", "we seek", "we are looking for", "investment"]):
            structure["ask"] = s
            break

    return structure


def compute_content_scores(transcript: str) -> ContentScores:
    """Score the business content based on simple keyword heuristics + structure."""

    # Keyword sets for each dimension
    problem_kw = ["problem", "pain", "struggle", "challenge", "friction", "frustration"]
    diff_kw = ["unique", "different", "differentiated", "unlike", "competitive edge", "moat", "better than"]
    bm_kw = ["subscription", "license", "commission", "transaction fee", "b2b", "b2c", "saas", "pricing", "cost"]
    market_kw = ["market", "customers", "users", "segments", "TAM", "opportunity", "industry"]
    revenue_kw = ["revenue", "profit", "margin", "unit economics", "lifetime value", "LTV", "CAC"]
    comp_kw = ["competitor", "competition", "alternatives", "incumbents", "other companies", "similar products"]

    problem_clarity = keyword_based_score(transcript, problem_kw)
    product_diff = keyword_based_score(transcript, diff_kw)
    bm_strength = keyword_based_score(transcript, bm_kw)
    market_opportunity = keyword_based_score(transcript, market_kw)
    revenue_logic = keyword_based_score(transcript, revenue_kw)
    competition_awareness = keyword_based_score(transcript, comp_kw)

    # Structure detection
    structure = detect_pitch_structure(transcript)

    # Structure bonus if all key pieces exist
    structure_bonus = 0
    if all(structure.values()):
        structure_bonus = 10

    raw_scores = np.array(
        [problem_clarity, product_diff, bm_strength, market_opportunity, revenue_logic, competition_awareness]
    )
    overall = float(np.clip(float(raw_scores.mean() + structure_bonus), 0, 100))

    return ContentScores(
        problem_clarity=problem_clarity,
        product_differentiation=product_diff,
        business_model_strength=bm_strength,
        market_opportunity=market_opportunity,
        revenue_logic=revenue_logic,
        competition_awareness=competition_awareness,
        overall=overall,
        structure=structure,
    )


# ==========================
# SHARK PERSONAS & FEEDBACK
# ==========================

def build_default_sharks() -> List[SharkPersona]:
    return [
        SharkPersona(
            name="Aarav",
            role="Visionary Shark",
            focus_fields=["market_opportunity", "product_differentiation", "energy"],
        ),
        SharkPersona(
            name="Meera",
            role="Finance Shark",
            focus_fields=["business_model_strength", "revenue_logic", "competition_awareness"],
        ),
        SharkPersona(
            name="Kabir",
            role="Customer Advocate",
            focus_fields=["problem_clarity", "delivery"],
        ),
        SharkPersona(
            name="Rhea",
            role="Skeptic",
            focus_fields=["competition_awareness", "delivery", "business_model_strength"],
        ),
    ]


def shark_feedback(
    shark: SharkPersona,
    transcript: str,
    delivery: DeliveryScores,
    content: ContentScores,
    filler_stats: Dict[str, Any],
) -> str:
    """Generate simple narrative-style feedback for a shark persona."""
    comments = [f"I'm {shark.name}, the {shark.role}. Here's my take:"]

    if "problem_clarity" in shark.focus_fields:
        if content.problem_clarity > 70:
            comments.append("You explained the problem clearly; I quickly understood the pain point.")
        else:
            comments.append("I'm still not crystal clear on the problem — tighten that story so anyone gets it in 10 seconds.")

    if "market_opportunity" in shark.focus_fields:
        if content.market_opportunity > 70:
            comments.append("You painted a solid picture of the market and why now is the right time.")
        else:
            comments.append("I didn't fully feel the size or urgency of the market. Give me numbers or a sharper sense of scale.")

    if "product_differentiation" in shark.focus_fields:
        if content.product_differentiation > 70:
            comments.append("You did a nice job explaining how you're different from existing solutions.")
        else:
            comments.append("Right now, I worry this sounds like many other products. Sharpen what makes you truly unique.")

    if "business_model_strength" in shark.focus_fields or "revenue_logic" in shark.focus_fields:
        if content.business_model_strength > 70 and content.revenue_logic > 70:
            comments.append("Your revenue model feels thought-through and realistic for an early pitch.")
        else:
            comments.append("I'm not yet convinced by the business model. Spell out who pays, how much, and how often — in plain numbers.")

    if "competition_awareness" in shark.focus_fields:
        if content.competition_awareness > 65:
            comments.append("Good that you acknowledged competition — it shows maturity.")
        else:
            comments.append("You barely talked about competition. Investors worry when founders act like they have no competitors.")

    # Voice & delivery
    if "delivery" in shark.focus_fields:
        if delivery.overall > 75:
            comments.append("Your overall delivery was confident and engaging. Nice job.")
        else:
            comments.append("Your idea might be strong, but the delivery holds it back. Practice to make the pacing and tone more compelling.")

    if "energy" in shark.focus_fields:
        if delivery.energy > 75:
            comments.append("You brought good energy, which helps sell the vision.")
        else:
            comments.append("I wanted to feel a bit more energy and excitement from you — especially on the vision moments.")

    if filler_stats["total"] > 5 and "delivery" in shark.focus_fields:
        comments.append("Reduce filler words like 'um' and 'like'; they chip away at perceived confidence.")

    # Close with a succinct verdict from this shark
    if content.overall > 75 and delivery.overall > 75:
        comments.append("From my side, you're close to investable with some polishing.")
    elif content.overall > 60:
        comments.append("I see potential, but I'd need clearer numbers and a tighter story before I commit.")
    else:
        comments.append("Right now, I see this as early-stage and not yet ready for a serious cheque.")

    wrapped = "\n".join(textwrap.fill(c, width=100) for c in comments)
    return wrapped


# ==========================
# FINAL PANEL DECISION
# ==========================

def final_recommendation(delivery: DeliveryScores, content: ContentScores) -> str:
    if delivery.overall >= 75 and content.overall >= 75:
        return "Invest"
    elif delivery.overall >= 60 and content.overall >= 60:
        return "Need More Info"
    else:
        return "Not Invest"


# ==========================
# MAIN PIPELINE
# ==========================

def run_pipeline(input_path: str, model_name: str = "small") -> None:
    # Decide if input is video or audio
    ext = os.path.splitext(input_path)[1].lower()
    temp_audio = None
    audio_path = input_path

    if ext in [".mp4", ".mov", ".mkv", ".avi"]:
        temp_audio = "temp_pitch_audio.wav"
        print("[INFO] Extracting audio from video...")
        audio_path = extract_audio_from_video(input_path, temp_audio)

    print("[INFO] Extracting audio features...")
    audio_feats = extract_audio_features(audio_path)

    print("[INFO] Transcribing speech with Whisper...")
    transcript = transcribe_audio(audio_path, model_name=model_name)

    print("[INFO] Analyzing filler words...")
    filler_stats = detect_filler_words(transcript)

    print("[INFO] Scoring delivery...")
    delivery = compute_delivery_scores(audio_feats, transcript, filler_stats)

    print("[INFO] Scoring content & business logic...")
    content = compute_content_scores(transcript)

    sharks = build_default_sharks()

    # ==========================
    # OUTPUT
    # ==========================

    print("\n" + "=" * 80)
    print("          SHARK TANK PITCH ANALYZER — PANEL FEEDBACK")
    print("=" * 80 + "\n")

    print("[TRANSCRIPT]")
    print(textwrap.fill(transcript, width=100))
    print("\n" + "-" * 80)

    print("[DELIVERY SCORES]")
    print(f"  Clarity        : {delivery.clarity:.1f}/100")
    print(f"  Energy         : {delivery.energy:.1f}/100")
    print(f"  Confidence     : {delivery.confidence:.1f}/100")
    print(f"  Overall        : {delivery.overall:.1f}/100")
    print(f"  Negatives      : {delivery.negatives}")
    print(f"  Filler words   : {filler_stats['total']} (per 100 words: {filler_stats['per_100_words']:.2f})")

    print("\n[CONTENT SCORES]")
    print(f"  Problem clarity          : {content.problem_clarity:.1f}/100")
    print(f"  Product differentiation  : {content.product_differentiation:.1f}/100")
    print(f"  Business model strength  : {content.business_model_strength:.1f}/100")
    print(f"  Market opportunity       : {content.market_opportunity:.1f}/100")
    print(f"  Revenue logic            : {content.revenue_logic:.1f}/100")
    print(f"  Competition awareness    : {content.competition_awareness:.1f}/100")
    print(f"  Overall business score   : {content.overall:.1f}/100")
    print(f"  Detected structure       : {content.structure}")

    print("\n" + "-" * 80)
    print("VIRTUAL SHARK PANEL FEEDBACK")
    print("-" * 80 + "\n")

    for shark in sharks:
        print(f"### {shark.name} — {shark.role}")
        print(shark_feedback(shark, transcript, delivery, content, filler_stats))
        print("\n" + "-" * 80 + "\n")

    recommendation = final_recommendation(delivery, content)
    print(f"FINAL PANEL RECOMMENDATION: {recommendation}")

    if temp_audio and os.path.exists(temp_audio):
        os.remove(temp_audio)


def main():
    parser = argparse.ArgumentParser(description="Shark Tank Pitch Analyzer")
    parser.add_argument(
        "--input",
        "-i",
        required=True,
        help="Path to pitch audio/video file (wav, mp3, mp4, mov, etc.)",
    )
    parser.add_argument(
        "--model",
        "-m",
        default="small",
        help="Whisper model size to use (tiny, base, small, medium, large)",
    )
    args = parser.parse_args()

    run_pipeline(args.input, model_name=args.model)


if __name__ == "__main__":
    main()





