import time
import json
import torch
from pathlib import Path

# CRITICAL IMPORT ORDER FIX: 
# Transformers must be imported before SpeechBrain to avoid PyTorch 2.6 lazy-loading crashes.
import transformers
from src.audio.asr import ASREngine
from src.nlp.alignment import TranscriptAligner
from src.nlp.llm import LLMSummarizer
from src.audio.diarization import DiarizationEngine

class MeetingSummarizerPipeline:
    def __init__(self, audio_path: str):
        self.audio_path = Path(audio_path)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Setup output dirs
        self.out_dir = Path("data/reports")
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def process(self):
        t0 = time.time()
        print(f"\n[START] Processing meeting: {self.audio_path.name}")

        # Step 1: Diarization
        diar_engine = DiarizationEngine(self.device)
        diar_segs = diar_engine.process(str(self.audio_path))
        diar_engine.cleanup()
        del diar_engine

        # Step 2: ASR
        asr_engine = ASREngine(self.device)
        asr_chunks = asr_engine.process(str(self.audio_path))
        asr_engine.cleanup()
        del asr_engine

        # Step 3: Alignment
        speaker_turns = TranscriptAligner.align(diar_segs, asr_chunks)

        # Step 4: LLM
        llm_engine = LLMSummarizer(self.device)
        final_report_str = llm_engine.process(speaker_turns)
        llm_engine.cleanup()
        del llm_engine

        # Save intermediate transcript for records
        transcript_path = self.out_dir / f"{self.audio_path.stem}_transcript.json"
        with open(transcript_path, "w", encoding="utf-8") as f:
            json.dump({"segments": speaker_turns}, f, indent=2)

        print(f"\n[DONE] Pipeline completed in {time.time() - t0:.2f}s")
        return final_report_str