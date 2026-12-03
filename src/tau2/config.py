# ======================================================================
# SIMULATION DEFAULTS (overridable via CLI)
# ======================================================================
DEFAULT_MAX_STEPS = 200
DEFAULT_MAX_ERRORS = 10
DEFAULT_SEED = 300
DEFAULT_MAX_CONCURRENCY = 3
DEFAULT_NUM_TRIALS = 1
DEFAULT_SAVE_TO = None
DEFAULT_LOG_LEVEL = "ERROR"

# ======================================================================
# LLM DEFAULTS (overridable via CLI)
# ======================================================================
DEFAULT_AGENT_IMPLEMENTATION = "llm_agent"
DEFAULT_USER_IMPLEMENTATION = "user_simulator"
DEFAULT_LLM_AGENT = "gpt-4.1-2025-04-14"
DEFAULT_LLM_USER = "gpt-4.1-2025-04-14"
DEFAULT_LLM_TEMPERATURE_AGENT = 0.0
DEFAULT_LLM_TEMPERATURE_USER = 0.0
DEFAULT_LLM_ARGS_AGENT = {"temperature": DEFAULT_LLM_TEMPERATURE_AGENT}
DEFAULT_LLM_ARGS_USER = {"temperature": DEFAULT_LLM_TEMPERATURE_USER}

DEFAULT_LLM_NL_ASSERTIONS = "gpt-4.1-2025-04-14"
DEFAULT_LLM_NL_ASSERTIONS_TEMPERATURE = 0.0
DEFAULT_LLM_NL_ASSERTIONS_ARGS = {"temperature": DEFAULT_LLM_NL_ASSERTIONS_TEMPERATURE}

DEFAULT_LLM_ENV_INTERFACE = "gpt-4.1-2025-04-14"
DEFAULT_LLM_ENV_INTERFACE_TEMPERATURE = 0.0
DEFAULT_LLM_ENV_INTERFACE_ARGS = {"temperature": DEFAULT_LLM_ENV_INTERFACE_TEMPERATURE}

DEFAULT_LLM_EVAL_USER_SIMULATOR = "claude-opus-4-5"

# LLM debug logging
DEFAULT_LLM_LOG_MODE = "latest"  # Options: "all", "latest"

# ======================================================================
# LLM INFRASTRUCTURE (fixed operational constants)
# ======================================================================
DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_ATTEMPTS = 3
DEFAULT_RETRY_MIN_WAIT = 1.0  # seconds
DEFAULT_RETRY_MAX_WAIT = 10.0  # seconds
DEFAULT_RETRY_MULTIPLIER = 1.0  # exponential backoff multiplier

# LiteLLM cache
LLM_CACHE_ENABLED = False
DEFAULT_LLM_CACHE_TYPE = "redis"

# Redis (fixed infrastructure config)
REDIS_HOST = "localhost"
REDIS_PORT = 6379
REDIS_PASSWORD = ""
REDIS_PREFIX = "tau2"
REDIS_CACHE_VERSION = "v1"
REDIS_CACHE_TTL = 60 * 60 * 24 * 30

# Langfuse
USE_LANGFUSE = False

# ======================================================================
# API SERVICE (fixed)
# ======================================================================
API_PORT = 8000

# ======================================================================
# AUDIO CONSTANTS (fixed, protocol-defined)
# ======================================================================
DEFAULT_PCM_SAMPLE_RATE = 16000  # User simulator synthesis rate
DEFAULT_LOCAL_USER_MODEL = "Qwen/Qwen3.5-9B"
DEFAULT_LOCAL_USER_LLM_URL = "http://127.0.0.1:8778/v1"
DEFAULT_LOCAL_USER_TTS_URL = "http://127.0.0.1:8793/synthesize"
DEFAULT_LOCAL_USER_TTS_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
DEFAULT_LOCAL_USER_SPEAKER = "emilia-zh-3"
DEFAULT_LOCAL_USER_FRAME_MS = 20
DEFAULT_LOCAL_USER_TARGET_MODEL = "gpt-realtime-1.5"
DEFAULT_LOCAL_USER_TARGET_OUTPUT_TOKENS = 2048
DEFAULT_LOCAL_USER_TARGET_VOICE = "marin"
DEFAULT_LOCAL_USER_ASR_MODEL = "GilgameshWind/X-ASR-zh-en/160ms"
DEFAULT_LOCAL_USER_REFERENCE_SHA256 = (
    "7df4da8fc59d89e6f9a60f2b87218d02ff996d81d463a95e9d492d4a401889f8"
)
DEFAULT_TELEPHONY_RATE = 8000  # API/agent rate (8kHz μ-law, 1 byte/sample)
TELEPHONY_ULAW_SILENCE = b"\x7f"  # μ-law silence byte

# ======================================================================
# VOICE DEFAULTS (overridable via CLI, legacy half-duplex mode)
# ======================================================================
DEFAULT_VOICE_ENABLED = False
DEFAULT_VOICE_SYNTHESIS_PROVIDER = "elevenlabs"
DEFAULT_VOICE_TRANSCRIPTION_MODEL = "nova-3"
DEFAULT_VOICE_MODEL = "eleven_v3"

# Text streaming (legacy)
DEFAULT_TEXT_STREAMING_CHUNK_BY = "words"
DEFAULT_TEXT_STREAMING_CHUNK_SIZE = 1
DEFAULT_TEXT_STREAMING_CONFIG = {
    "chunk_by": DEFAULT_TEXT_STREAMING_CHUNK_BY,
    "chunk_size": DEFAULT_TEXT_STREAMING_CHUNK_SIZE,
}

# ======================================================================
# VOICE USER SIMULATOR (fixed versioning + overridable model)
# ======================================================================
VOICE_USER_SIMULATOR_VERSION = "v1.0"  # fixed, bump on changes
VOICE_USER_SIMULATOR_DECISION_MODEL = "gpt-4.1"  # overridable
DEFAULT_DUPLEX_USER_MODEL = "gpt-6.1-terra"
DEFAULT_DUPLEX_TRANSCRIPTION_MODEL = "gpt-4o-mini-transcribe"
# Protect recall answers from later test stimuli; these are simulation seconds.
DEFAULT_DUPLEX_MEMORY_RESPONSE_TIMEOUT_SECONDS = 120.0
DEFAULT_DUPLEX_RESPONSE_QUIET_SECONDS = 1.0
DEFAULT_DUPLEX_INTERRUPTION_RETRY_LIMIT = 3
DEFAULT_DUPLEX_BACKCHANNEL_MIN_SPEECH_SECONDS = 8.0
# Deliberate within-turn pauses are kept identical across duplex trials.
DEFAULT_DUPLEX_PAUSE_SECONDS = 0.75
DEFAULT_DUPLEX_BACKGROUND_VOICE = "zh_male_dayi_saturn_bigtts"
DEFAULT_SPEECH_COMPLEXITY = "regular"  # overridable: "control", "regular"

# ======================================================================
# FULL-DUPLEX VOICE DEFAULTS (overridable via CLI)
# ======================================================================
DEFAULT_AUDIO_NATIVE_AGENT_IMPLEMENTATION = "discrete_time_audio_native_agent"
DEFAULT_AUDIO_NATIVE_USER_IMPLEMENTATION = "voice_streaming_user_simulator"
DEFAULT_AUDIO_NATIVE_PROVIDER = (
    "openai"  # overridable: openai, gemini, xai, nova, qwen, livekit
)
DEFAULT_TICK_DURATION_SECONDS = 0.10  # overridable
DEFAULT_MAX_STEPS_SECONDS = 1200  # overridable
DEFAULT_SEND_AUDIO_INSTANT = False  # overridable

# Turn-taking thresholds (overridable, in seconds, converted to ticks at runtime)
DEFAULT_WAIT_TO_RESPOND_THRESHOLD_OTHER_SECONDS = 1.0
DEFAULT_WAIT_TO_RESPOND_THRESHOLD_SELF_SECONDS = 5.0
DEFAULT_YIELD_THRESHOLD_WHEN_INTERRUPTED_SECONDS = 1.0
DEFAULT_YIELD_THRESHOLD_WHEN_INTERRUPTING_SECONDS = 5.0
DEFAULT_INTERRUPTION_CHECK_INTERVAL_SECONDS = 2.0
DEFAULT_INTEGRATION_DURATION_SECONDS = 0.5
DEFAULT_SILENCE_ANNOTATION_THRESHOLD_SECONDS = 4.0
DEFAULT_BACKCHANNEL_MIN_THRESHOLD_SECONDS = 3.0
DEFAULT_BACKCHANNEL_MAX_THRESHOLD_SECONDS = 12.0
DEFAULT_BACKCHANNEL_POISSON_RATE = 1.0 / 10.0
DEFAULT_USE_LLM_BACKCHANNEL = True

# Retry (overridable)
DEFAULT_AUDIO_NATIVE_MAX_RETRIES = 3
DEFAULT_AUDIO_NATIVE_RETRY_DELAY_SECONDS = 5.0

# ======================================================================
# ADAPTER TIMING (fixed operational constants)
# ======================================================================
DEFAULT_AUDIO_NATIVE_VOIP_PACKET_INTERVAL_MS = 20  # fixed, standard RTP pacing
DEFAULT_AUDIO_NATIVE_CONNECT_TIMEOUT = 30.0  # fixed
DEFAULT_AUDIO_NATIVE_DISCONNECT_TIMEOUT = 5.0  # fixed
DEFAULT_AUDIO_NATIVE_THREAD_JOIN_TIMEOUT = 2.0  # fixed
DEFAULT_AUDIO_NATIVE_TICK_TIMEOUT_BUFFER = 30.0  # fixed
DEFAULT_AUDIO_NATIVE_MAX_INACTIVE_SECONDS = 40.0  # fixed, stall detection

# ======================================================================
# OPENAI PROVIDER (overridable model/voice, fixed API constants)
# ======================================================================
DEFAULT_OPENAI_REALTIME_MODEL = "gpt-realtime-1.5"  # overridable
_LEGACY_OPENAI_REALTIME_MODEL = "gpt-realtime-2025-08-28"
DEFAULT_OPENAI_REALTIME_BASE_URL = "wss://api.openai.com/v1/realtime"  # fixed
DEFAULT_OPENAI_LIVE_BASE_URL = "wss://api.openai.com/v1/live/sessions"
DEFAULT_OPENAI_LIVE_MODEL = "gpt-live-1"
DEFAULT_OPENAI_LIVE_VOICE = "marin"
DEFAULT_OPENAI_LIVE_CLOSE_TIMEOUT = 15.0
DEFAULT_VOICE_STREAM_IDLE_SECONDS = 0.5
DEFAULT_DOUBAO_REALTIME_BASE_URL = (
    "wss://openspeech.bytedance.com/api/v3/duplex/realtime/dialogue"
)
DEFAULT_DOUBAO_REALTIME_MODEL = "1.2.6.1"
DEFAULT_DOUBAO_REALTIME_VOICE = "zh_female_vv_jupiter_bigtts"
DEFAULT_DOUBAO_INPUT_SAMPLE_RATE = 16000
DEFAULT_DOUBAO_OUTPUT_SAMPLE_RATE = 24000
DEFAULT_DOUBAO_APP_KEY = "PlgvMymc7f3tQnJ6"  # Public protocol constant.
DEFAULT_OPENAI_VOICE = "alloy"  # overridable
DEFAULT_OPENAI_NOISE_REDUCTION = "near_field"  # fixed: "near_field", "far_field", None
DEFAULT_OPENAI_VAD_THRESHOLD_LOW = 0.2  # fixed
DEFAULT_OPENAI_VAD_THRESHOLD_DEFAULT = 0.5  # fixed
DEFAULT_OPENAI_VAD_THRESHOLD = DEFAULT_OPENAI_VAD_THRESHOLD_DEFAULT
DEFAULT_OPENAI_OUTPUT_SAMPLE_RATE = 24000  # fixed, API-defined
DEFAULT_OPENAI_TRANSCRIPTION_MODEL = "gpt-4o-transcribe"  # overridable
DEFAULT_WHISPER_MODEL = "whisper-1"  # fixed

# ======================================================================
# GEMINI PROVIDER (overridable model/voice, fixed API constants)
# ======================================================================
# Auth mode selected from environment:
#   GEMINI_API_KEY -> AI Studio
#   GOOGLE_SERVICE_ACCOUNT_KEY or GOOGLE_APPLICATION_CREDENTIALS -> Vertex AI
DEFAULT_GEMINI_MODEL = "gemini-3.1-flash-live-preview"  # overridable
_LEGACY_GEMINI_MODEL = "gemini-live-2.5-flash-native-audio"
DEFAULT_GEMINI_VOICE = "Zephyr"  # overridable
DEFAULT_GEMINI_PROACTIVE_AUDIO = True  # fixed
DEFAULT_GEMINI_LOCATION = "us-central1"  # fixed
DEFAULT_GEMINI_INPUT_SAMPLE_RATE = 16000  # fixed, API-defined
DEFAULT_GEMINI_OUTPUT_SAMPLE_RATE = 24000  # fixed, API-defined

# ======================================================================
# XAI PROVIDER (overridable voice, fixed API constants)
# ======================================================================
DEFAULT_XAI_REALTIME_BASE_URL = "wss://api.x.ai/v1/realtime"  # fixed
DEFAULT_XAI_VOICE = "Ara"  # overridable: Ara, Rex, Sal, Eve, Leo
DEFAULT_XAI_MODEL = "xai-realtime"  # fixed, determined by endpoint

# ======================================================================
# NOVA PROVIDER (overridable model/voice, fixed API constants)
# ======================================================================
DEFAULT_NOVA_MODEL = "amazon.nova-2-sonic-v1:0"  # overridable
DEFAULT_NOVA_VOICE = "tiffany"  # overridable: matthew, tiffany, amy
DEFAULT_NOVA_REGION = "us-east-1"  # fixed
DEFAULT_NOVA_INPUT_SAMPLE_RATE = 16000  # fixed, API-defined
DEFAULT_NOVA_OUTPUT_SAMPLE_RATE = 24000  # fixed, API-defined

# ======================================================================
# QWEN PROVIDER (overridable model/voice, fixed API constants)
# ======================================================================
DEFAULT_QWEN_REALTIME_URL = (
    "wss://dashscope-intl.aliyuncs.com/api-ws/v1/realtime"  # fixed
)
# Qwen3.5-Omni realtime models support tool calling over WebSocket
# (the older qwen3-omni-flash-realtime accepted tool configs but never
# invoked them). Flash variant: qwen3.5-omni-flash-realtime.
DEFAULT_QWEN_MODEL = "qwen3.5-omni-plus-realtime"  # overridable
DEFAULT_QWEN_VOICE = "Tina"  # overridable; Qwen3.5-Omni-Realtime default voice
DEFAULT_QWEN_INPUT_SAMPLE_RATE = 16000  # fixed, API-defined
DEFAULT_QWEN_OUTPUT_SAMPLE_RATE = 24000  # fixed, API-defined

# ======================================================================
# PROVIDER REGISTRY (derived from above)
# ======================================================================
DEFAULT_AUDIO_NATIVE_MODELS = {
    "doubao": DEFAULT_DOUBAO_REALTIME_MODEL,
    "openai": DEFAULT_OPENAI_REALTIME_MODEL,
    "gemini": DEFAULT_GEMINI_MODEL,
    "xai": DEFAULT_XAI_MODEL,
    "nova": DEFAULT_NOVA_MODEL,
    "qwen": DEFAULT_QWEN_MODEL,
    "livekit": "dummy",
}

DEFAULT_AUDIO_NATIVE_REASONING_EFFORT: dict[str, str | None] = {
    "openai": None,
    "gemini": "high",
    "xai": None,
    "nova": None,
    "qwen": None,
    "livekit": None,
}

AUDIO_NATIVE_PROVIDER_TYPES = {
    "doubao": "audio_native",
    "openai": "audio_native",
    "gemini": "audio_native",
    "xai": "audio_native",
    "nova": "audio_native",
    "qwen": "audio_native",
    "livekit": "cascaded",
}

# ======================================================================
# DISPLAY
# ======================================================================
TERM_DARK_MODE = True

# Native open-model identities and simulation granularity.
OPEN_MODEL_SCHEDULER_TICK_MS = 100
OPEN_MODEL_TICK_DURATION_MS = {"salmonn": 80, "minicpm": 1000}
OPEN_MODEL_IDENTITIES = {
    "salmonn": "SALMONN-Omni-0519-fc180-aes-er0-chunk30-llama31-checkpoint-44000",
    "minicpm": "MiniCPM-o-4.5",
}

# Open-model demo controller defaults. Credentials are read only from the environment.
OPEN_MODEL_DEMO_SECONDS = 30.0
OPEN_MODEL_DEMO_TRIGGER_SECONDS = 1.0
OPEN_MODEL_DEMO_ACTIVITY_FRAME_MS = 20
OPEN_MODEL_DEMO_ACTIVITY_RMS = 128
OPEN_MODEL_DEMO_LISTENER_CHECK_SECONDS = 4.0
OPEN_MODEL_ORDERED_BOUNDARY_CHECK_SECONDS = 2.0
OPEN_MODEL_DEMO_ASR_REFRESH_SECONDS = 1.0
OPEN_MODEL_DEMO_ASR_WINDOW_SECONDS = 20.0
OPEN_MODEL_DEMO_USER_LLM = "codex/gpt-5.6-luna"
DOUBAO_ASR_URL = "https://openspeech.bytedance.com/api/v3/auc/bigmodel/recognize/flash"
DOUBAO_ASR_RESOURCE_ID = "volc.bigasr.auc_turbo"

# Explicit native runtimes run in separate Python environments.
OPEN_MODEL_RUNTIME_MANIFESTS = {
    "minicpm": "/mnt/bn/audio-visual-llm-data6/terumi/pi-bench/inference/minicpm_o/runtime.json",
    "salmonn": "/mnt/bn/audio-visual-llm-data6/terumi/pi-bench/inference/salmonn-omni/runtime.json",
}
SALMONN_DEFAULT_CHECKPOINT = "/mnt/bn/audio-visual-llm-data2/yuwenyi/playground/exp_results/cu12_stage2-0519_fc-180_aes_er0_chunk30_llama31/checkpoint-44000"

# Whole-utterance acoustic clarification alignment.
DEFAULT_ACOUSTIC_ALIGNMENT_TIMEOUT_SECONDS = 30.0
DEFAULT_ACOUSTIC_ALIGNMENT_ATTEMPTS = 3
DEFAULT_ACOUSTIC_KEYWORD_LIMIT = 4
DEFAULT_ACOUSTIC_ALIGNMENT_URL = "https://api.elevenlabs.io/v1/forced-alignment"
DEFAULT_ACOUSTIC_ALIGNMENT_GATEWAY_URL = "https://aidp.bytedance.net/api/modelhub/online/multimodal/crawl/11labs/v1/forced-alignment"

DEFAULT_ACOUSTIC_DNS_NOISE_PATH = (
    "/mnt/bn/audio-visual-llm-data3/datasets/DNS/datasets_fullband/noise_fullband"
)

# Explicit ByteDance ModelHub routes; credentials are resolved inside clients.
BYTED_CHAT_ENDPOINT = "https://aidp.bytedance.net/api/modelhub/online/v2/crawl"
BYTED_CHAT_API_VERSION = "2024-02-01"
BYTED_ELEVENLABS_BASE_URL = (
    "https://aidp.bytedance.net/api/modelhub/online/multimodal/crawl/11labs/v1"
)
BYTED_REALTIME_BASE_URL = "wss://aidp.bytedance.net/openai/realtime"

BYTED_DEFAULT_TEXT_MODEL = "byted/gpt-5.6-luna"
BYTED_DEFAULT_REALTIME_MODEL = "byted/gpt-realtime-2.1"
BYTED_DEFAULT_TTS_MODEL = "eleven_multilingual_v2"
BYTED_DEFAULT_VOICE = "EXAVITQu4vr4xnSDxMaL"
