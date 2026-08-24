# AI Meeting Summarization System

An end-to-end, locally hosted machine learning pipeline that converts raw, multi-speaker meeting audio into structured, speaker-attributed transcripts and actionable JSON summaries. 

This system is designed specifically to run massive models (Whisper Large-v3-Turbo + Qwen 2.5 7B) on a single 16GB VRAM GPU by enforcing strict sequential memory management and 4-bit quantization.

## Architecture Flow

1. **Audio Ingestion:** Converts any input to 16kHz mono.
2. **Voice Activity Detection (VAD):** Isolates human speech using Silero VAD.
3. **Speaker Diarization:** Extracts 192-d embeddings via SpeechBrain ECAPA-TDNN and groups them using Cosine Agglomerative Clustering.
4. **ASR:** Transcribes audio and extracts word-level timestamps using Whisper Large-v3-Turbo.
5. **Temporal Alignment:** Mathematically aligns Whisper's asynchronous text chunks with the diarization timestamps to attribute specific sentences to specific speakers.
6. **LLM Extraction:** Passes the speaker-attributed transcript to Qwen 2.5 7B (NF4 quantized) to extract an executive summary, key decisions, and action items in strict JSON format.

---

## Directory & File Structure

```text
meeting-summarizer/
├── data/
│   ├── reports/           # Final generated JSON and Markdown reports
│   └── uploads/           # Temporary storage for audio via API
├── src/
│   ├── audio/
│   │   ├── asr.py         # Whisper transcription logic
│   │   └── diarization.py # Silero VAD & ECAPA embedding logic
│   ├── nlp/
│   │   ├── alignment.py   # Mathematical timestamp intersection
│   │   └── llm.py         # Qwen 2.5 prompting and generation
│   └── pipeline.py        # The core orchestrator
├── main.py                # FastAPI server entry point
├── requirements.txt       # Python dependencies
└── README.md