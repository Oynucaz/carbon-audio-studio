from typing import Dict, Any, List

DEFAULT_CONFIG: Dict[str, Any] = {
    "preset_id": "podcast_pro",
    # Layer 1-3: Studio V5 AI Speech Isolation, De-Smack, De-Thump, De-Reverb & Breath Control
    "ai_isolation": 95.0,        # 0-100%: MossFormer2_SE_48K non-causal studio Transformer
    "ai_post_filter": False,     # Hybrid Ultra mode: adds Bidirectional DPDFNet8 48kHz HR second AI pass
    "declick_strength": 72.0,    # 0-100%: Lip-smack (18ms), mouth-click, mic-thump & electrical crackle remover
    "dereverb_strength": 22.0,   # 0-100%: Bedroom / room echo & boxy reflection dryer
    "dehum_mode": "50hz",        # Smart tonal-detection 50/60 Hz hum removal
    "vad_gate_strength": 76.0,   # 0-100%: Hangover-free non-speech pause/click/handling floor gate
    "breath_reduction": 75.0,    # 0-100%: Independent inhale breath attenuator (0=keep breaths, 100=erase breaths)
    "spectral_denoise": 0.0,     # 0-100%: Optional VAD-guided stationary noise-print subtraction
    "deesser": 40.0,             # 0-100%: Smooth broadcast sidechain sibilance controller
    # Layer 4A: Vocal Rider, Transparent Studio EQ & Speech-Adaptive Dynamics
    "vocal_rider": 50.0,         # 0-100%: Phrase-by-phrase intelligent speech loudness rider
    "low_cut_hz": 75.0,          # 20-180 Hz sub-rumble & plosive cut
    "eq_warmth_db": 1.3,         # -12 to +12 dB @ 155 Hz
    "eq_mud_cut_db": -1.4,       # -12 to +6 dB @ 360 Hz
    "eq_presence_db": 1.0,       # -12 to +12 dB @ 3.3 kHz
    "eq_air_db": 0.6,            # -12 to +12 dB @ 10.5 kHz
    "compressor_amount": 36.0,   # 0-100% speech-adaptive gentle broadcast leveling
    # Layer 4B: Creative Effects (FX Rack)
    "reverb_mix": 0.0,
    "reverb_room": 40.0,
    "reverb_damping": 60.0,
    "echo_mix": 0.0,
    "echo_ms": 240.0,
    "echo_feedback": 28.0,
    "chorus_mix": 0.0,
    "pitch_semitones": 0.0,
    # Layer 4C: Broadcast Mastering
    "target_lufs": -16.0,
    "limiter_enabled": True,
}

PRESETS: List[Dict[str, Any]] = [
    {
        "id": "podcast_pro",
        "name": "Podcast Stüdyo Pro",
        "badge": "ÖNERİLEN",
        "icon": "mic",
        "description": "Dip sesini ve oda yankısını azaltır. Konuşma düzeyini dengeler ve −16 LUFS hedefler.",
        "config": {
            **DEFAULT_CONFIG,
            "preset_id": "podcast_pro",
            "ai_isolation": 95.0,
            "ai_post_filter": False,
            "declick_strength": 72.0,
            "dereverb_strength": 24.0,
            "vad_gate_strength": 76.0,
            "breath_reduction": 72.0,
            "deesser": 40.0,
            "vocal_rider": 52.0,
            "low_cut_hz": 75.0,
            "eq_warmth_db": 1.3,
            "eq_mud_cut_db": -1.4,
            "eq_presence_db": 1.0,
            "eq_air_db": 0.6,
            "compressor_amount": 36.0,
            "target_lufs": -16.0,
        },
    },
    {
        "id": "youtube_voiceover",
        "name": "YouTube Net Seslendirme",
        "badge": "YOUTUBE",
        "icon": "video",
        "description": "Sürekli arka plan gürültüsünü, nefes ve mikrofon darbelerini azaltır. Seslendirmeler için hedef −14 LUFS.",
        "config": {
            **DEFAULT_CONFIG,
            "preset_id": "youtube_voiceover",
            "ai_isolation": 96.0,
            "ai_post_filter": False,
            "declick_strength": 78.0,
            "dereverb_strength": 28.0,
            "vad_gate_strength": 82.0,
            "breath_reduction": 85.0,
            "deesser": 44.0,
            "vocal_rider": 58.0,
            "low_cut_hz": 78.0,
            "eq_warmth_db": 1.0,
            "eq_mud_cut_db": -1.5,
            "eq_presence_db": 1.3,
            "eq_air_db": 0.8,
            "compressor_amount": 38.0,
            "target_lufs": -14.0,
        },
    },
    {
        "id": "ultra_isolation",
        "name": "Ultra Gürültü & Cızırtı Silici",
        "badge": "ÇİFT AI MOTORU",
        "icon": "shield",
        "description": "Fan, klavye ve cızırtı için ikinci bir izolasyon geçişi uygular. Konuşmada bozulma duyarsanız gücü azaltın.",
        "config": {
            **DEFAULT_CONFIG,
            "preset_id": "ultra_isolation",
            "ai_isolation": 100.0,
            "ai_post_filter": True,
            "declick_strength": 90.0,
            "dereverb_strength": 42.0,
            "vad_gate_strength": 92.0,
            "breath_reduction": 95.0,
            "spectral_denoise": 20.0,
            "deesser": 42.0,
            "vocal_rider": 50.0,
            "low_cut_hz": 85.0,
            "eq_warmth_db": 1.0,
            "eq_mud_cut_db": -1.5,
            "eq_presence_db": 1.0,
            "eq_air_db": 0.5,
            "compressor_amount": 34.0,
            "target_lufs": -15.0,
        },
    },
    {
        "id": "pure_denoise",
        "name": "Doğal Dip Ses & Cızırtı Temizle",
        "badge": "SAF SES",
        "icon": "sparkles",
        "description": "Sesin tonunu korumaya öncelik vererek dip sesini ve küçük tıklamaları azaltır.",
        "config": {
            **DEFAULT_CONFIG,
            "preset_id": "pure_denoise",
            "ai_isolation": 95.0,
            "ai_post_filter": False,
            "declick_strength": 76.0,
            "dereverb_strength": 15.0,
            "vad_gate_strength": 75.0,
            "breath_reduction": 65.0,
            "spectral_denoise": 0.0,
            "deesser": 15.0,
            "vocal_rider": 0.0,
            "low_cut_hz": 65.0,
            "eq_warmth_db": 0.0,
            "eq_mud_cut_db": 0.0,
            "eq_presence_db": 0.0,
            "eq_air_db": 0.0,
            "compressor_amount": 0.0,
            "target_lufs": 0.0,
        },
    },
    {
        "id": "radio_deep",
        "name": "Radyo & Belgesel Tok Ses",
        "badge": "BELGESEL",
        "icon": "radio",
        "description": "Anlatımlarda alt frekansları güçlendirir ve ses düzeyini dengeler. Hedef −15 LUFS.",
        "config": {
            **DEFAULT_CONFIG,
            "preset_id": "radio_deep",
            "ai_isolation": 95.0,
            "ai_post_filter": False,
            "declick_strength": 76.0,
            "dereverb_strength": 30.0,
            "vad_gate_strength": 80.0,
            "breath_reduction": 80.0,
            "deesser": 46.0,
            "vocal_rider": 62.0,
            "low_cut_hz": 62.0,
            "eq_warmth_db": 2.8,
            "eq_mud_cut_db": -2.0,
            "eq_presence_db": 1.3,
            "eq_air_db": 0.7,
            "compressor_amount": 48.0,
            "target_lufs": -15.0,
        },
    },
    {
        "id": "studio_reverb",
        "name": "Yankılı Atmosferik Stüdyo",
        "badge": "EFEKT",
        "icon": "waves",
        "description": "Gürültüyü azalttıktan sonra konuşmaya hafif bir stüdyo yankısı ekler.",
        "config": {
            **DEFAULT_CONFIG,
            "preset_id": "studio_reverb",
            "ai_isolation": 95.0,
            "ai_post_filter": False,
            "declick_strength": 72.0,
            "dereverb_strength": 0.0,
            "vad_gate_strength": 75.0,
            "breath_reduction": 78.0,
            "vocal_rider": 45.0,
            "reverb_mix": 20.0,
            "reverb_room": 55.0,
            "reverb_damping": 55.0,
            "echo_mix": 6.0,
            "echo_ms": 280.0,
            "echo_feedback": 20.0,
            "target_lufs": -15.0,
        },
    },
    {
        "id": "echo_announcer",
        "name": "Sinematik Eko / Fragman",
        "badge": "EFEKT",
        "icon": "megaphone",
        "description": "Tanıtım ve fragman seslerine eko ve salon yankısı ekler.",
        "config": {
            **DEFAULT_CONFIG,
            "preset_id": "echo_announcer",
            "ai_isolation": 95.0,
            "ai_post_filter": False,
            "declick_strength": 75.0,
            "dereverb_strength": 0.0,
            "vad_gate_strength": 78.0,
            "breath_reduction": 82.0,
            "vocal_rider": 55.0,
            "eq_warmth_db": 2.2,
            "eq_presence_db": 1.6,
            "compressor_amount": 46.0,
            "reverb_mix": 24.0,
            "reverb_room": 68.0,
            "reverb_damping": 48.0,
            "echo_mix": 22.0,
            "echo_ms": 330.0,
            "echo_feedback": 35.0,
            "target_lufs": -14.0,
        },
    },
]


def get_neural_stem_key(cfg: Dict[str, Any]) -> tuple:
    """Hashable key of heavy neural & pre-neural parameters for instant 2-tier stem caching."""
    return (
        round(float(cfg.get("declick_strength", 72.0)), 1),
        str(cfg.get("dehum_mode", "50hz")),
        round(float(cfg.get("ai_isolation", 95.0)), 1),
        bool(cfg.get("ai_post_filter", False)),
    )


def merge_config(user_cfg: Dict[str, Any] | None) -> Dict[str, Any]:
    merged = dict(DEFAULT_CONFIG)
    if user_cfg:
        for k, v in user_cfg.items():
            if k in merged and v is not None:
                merged[k] = v
    return merged
