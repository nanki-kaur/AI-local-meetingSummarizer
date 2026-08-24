import gc
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

class ASREngine:
    def __init__(self, device: str):
        self.device = device
        self.whisper_id = "openai/whisper-large-v3-turbo"
        self.dtype = torch.float16 if device == "cuda" else torch.float32

    def process(self, audio_path: str):
        print("\n[2/4] ASR: Transcribing audio with Whisper...")
        
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self.whisper_id, 
            torch_dtype=self.dtype,
            low_cpu_mem_usage=True
        ).to(self.device)
        
        processor = AutoProcessor.from_pretrained(self.whisper_id)
        
        asr_pipe = pipeline(
            "automatic-speech-recognition", 
            model=model, 
            tokenizer=processor.tokenizer, 
            feature_extractor=processor.feature_extractor, 
            torch_dtype=self.dtype, 
            device=self.device, 
            chunk_length_s=30, 
            batch_size=2,          # <--- LOWER THIS FOR LOCAL WINDOWS GPUs
            return_timestamps=True
        )
        result = asr_pipe(audio_path, generate_kwargs={"language": "english"})
        
        # Release objects
        del model, processor, asr_pipe
        return result.get("chunks", [])

    def cleanup(self):
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()