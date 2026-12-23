# AI Meeting Summarizer & Speaker Intelligence Engine

A locally executed AI pipeline that transforms meeting recordings into speaker-aware transcripts, executive summaries, decisions and actionable tasks.

## Key Features

- Local speech recognition using Whisper Large-v3 Turbo
- Voice activity detection using Silero VAD
- Speaker embeddings using SpeechBrain ECAPA-TDNN
- Adaptive speaker clustering with silhouette scoring
- Transcript preservation during speaker identification failures
- Quantized Qwen2.5-7B-Instruct inference
- Structured JSON validation using Pydantic
- FastAPI REST endpoints
- Automated unit and API integration testing

## System Architecture

```mermaid
flowchart TD
    A[Meeting Audio] --> B[Audio Preprocessing]
    B --> C[Silero Voice Activity Detection]
    C --> D[ECAPA-TDNN Speaker Embeddings]
    D --> E[Adaptive Speaker Clustering]
    A --> F[Whisper Speech Recognition]
    E --> G[Temporal Speaker Alignment]
    F --> G
    G --> H[Qwen2.5-7B Instruct]
    H --> I[Pydantic Schema Validation]
    I --> J[Structured Meeting Summary]
```

## Technology Stack

| Component | Technology |
|---|---|
| Backend | Python, FastAPI |
| Speech Recognition | Whisper Large-v3 Turbo |
| Speaker Recognition | SpeechBrain ECAPA-TDNN |
| Voice Activity Detection | Silero VAD |
| Clustering | Scikit-learn |
| Language Model | Qwen2.5-7B-Instruct |
| Quantization | BitsAndBytes NF4 |
| Data Validation | Pydantic |
| Testing | Pytest, FastAPI TestClient |

## Adaptive Speaker Detection

The clustering module estimates speaker groups using normalized voice embeddings, cosine distance and hierarchical agglomerative clustering.

Candidate cluster configurations are evaluated using silhouette scores. Similarity thresholds provide a fallback for potential single-speaker recordings.

Automatic detection supports up to eight speaker clusters by default.

## Installation

Python 3.11 is recommended.

```bash
git clone https://github.com/nanki-kaur/AI-local-meetingSummarizer.git
cd AI-local-meetingSummarizer

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

Full model inference requires compatible hardware, FFmpeg and the necessary model weights. The current quantized inference configuration targets CUDA environments.

## Running the API

```bash
python main.py
```

Interactive API documentation:

http://localhost:8000/docs

### Available Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Service health check |
| POST | `/summarize` | Process meeting audio |

### Example Request

```bash
curl -X POST http://localhost:8000/summarize \
  -F "file=@meeting.wav"
```

## Example Output

Illustrative response:

```json
{
  "executive_summary": "The team approved the upcoming release.",
  "key_points": [
    "Backend development completed",
    "Testing requirements reviewed"
  ],
  "decisions": [
    "Release approved"
  ],
  "action_items": [
    {
      "task": "Deploy the application",
      "owner": "Nanki",
      "deadline": "Friday",
      "priority": "High"
    }
  ]
}
```

## Automated Testing

```bash
pip install -r requirements-dev.txt
python -m pytest tests/ -v
```

| Test Category | Tests | Status |
|---|---:|---|
| Schema Validation | 10 | Passed |
| API Integration | 5 | Passed |
| Speaker Clustering | 7 | Passed |
| Total | 22 | Passed |

API tests use mocked model inference. Clustering tests use synthetic speaker embeddings.

## Reliability and Validation

- Strict structured output validation
- Explicit handling of missing action item information
- Transcript-grounded prompt instructions
- Non-sampling language model generation
- Controlled API error responses
- Preservation of unidentified speech

## Project Structure

```text
src/
  audio/
    asr.py
    clustering.py
    diarization.py
  nlp/
    alignment.py
    llm.py
    schemas.py
  pipeline.py
tests/
  test_api.py
  test_clustering.py
  test_schemas.py
main.py
requirements.txt
requirements-dev.txt
```

## Engineering Contributions

### Nanki Kaur Arora

- Adaptive speaker clustering and speaker count estimation
- Transcript alignment improvements
- LLM prompt engineering and grounding
- Pydantic output validation
- FastAPI response validation
- Automated unit and integration testing

### Saartak Allena

- Initial meeting summarization architecture
- Audio processing and speaker embedding pipeline
- Whisper transcription integration
- Quantized LLM inference and initial API implementation

## Limitations and Future Work

- Evaluate diarization accuracy on real meeting recordings
- Benchmark word error rate and diarization error rate
- Improve overlapping speech handling
- Evaluate summary factual consistency
- Extend hardware compatibility
- Add processing latency and memory profiling
