AI Meeting Summarizer
Overview
AI Meeting Summarizer is an end to end automated speech processing and natural language intelligence pipeline engineered to ingest raw enterprise audio streams, execute acoustic diarization, perform local automatic speech recognition, and extract structured meeting telemetry. The system operates entirely locally utilizing consumer hardware acceleration, eliminating third party API dependencies for audio transcription while leveraging quantized large language models for high density information extraction.

Architecture and Technical Pipeline
The processing pipeline executes across four sequential, resource isolated stages optimized for video random access memory management and throughput:

Ingestion and Voice Activity Detection
Audio decoding handled via direct FFmpeg bindings, forcing uniform 16 kilohertz mono linear pulse code modulation specifications. Silence elimination and boundary extraction executed through the Silero voice activity detection neural network, optimizing processing windows by discarding non speech frames.

Speaker Diarization
Speaker embedding extraction utilizing the SpeechBrain ECAPA time delay neural network architecture, generating dense 192 dimensional structural voice representations via sliding temporal windows. Unsupervised speaker clustering performed via Agglomerative Clustering utilizing cosine distance metrics and average linkage criteria to segregate distinct conversational participants.

Automatic Speech Recognition
Transcription executed via OpenAI Whisper Large v3 Turbo through Hugging Face transformers. Word level and segment level timestamps generated via encoder decoder cross attention mechanisms. Mathematical temporal intersection algorithms mapping acoustic word boundaries to speaker identification intervals.

Natural Language Understanding and Intelligence Extraction
Intelligence extraction governed by Qwen 2.5 7B Instruct. Memory efficiency enforced through 4 bit NormalFloat quantization via bitsandbytes, compressing model memory footprint to approximately 5 gigabytes. Structured JavaScript Object Notation output schema enforcement guaranteeing strict typing for executive summaries, core thematic points, explicit decisions, and tracked action items.

Technology Stack
Core Language: Python 3.10 and above

API Framework: FastAPI, Uvicorn

Deep Learning Frameworks: PyTorch, Torchaudio

Audio Processing: FFmpeg, Silero voice activity detection

Speaker Diarization: SpeechBrain, Scikit Learn

Speech Recognition: Hugging Face Transformers, OpenAI Whisper

Language Model and Quantization: Qwen 2.5 7B Instruct, BitsAndBytes 4 bit quantization

Environment and Infrastructure: Windows NT, D Drive Storage Redirection, Git Version Control

Execution Performance and Outputs
The system processes multi speaker audio recordings locally and delivers structured JavaScript Object Notation payloads conforming to enterprise schema requirements. Representative output structures capture granular operational metrics:

Executive Summary Generation: Synthesizes overarching meeting context and high level agenda trajectories.

Key Points Extraction: Identifies primary domain updates and schedule constraints.

Decision Tracking: Logs verified agreements and organizational resolutions.

Action Item Matrix: Attributes discrete operational tasks to named owners accompanied by deadlines and assigned priority tiers.

Project Timeline and Delivery
The engineering lifecycle was completed within an accelerated development window, achieving end to end local hardware optimization, dependency resolution for restricted system environments, and automated version control deployment.
