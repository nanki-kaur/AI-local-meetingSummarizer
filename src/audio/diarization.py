import os
import sys
from types import ModuleType

# === BULLETPROOF SPEECHBRAIN LAZY-LOAD PATCH ===
# Mock out all potential missing integrations so SpeechBrain never crashes on Windows
for mod_name in ['k2', 'speechbrain.integrations.k2_fsa', 'speechbrain.integrations.nlp']:
    if mod_name not in sys.modules:
        sys.modules[mod_name] = ModuleType(mod_name)

import torch
import torchaudio
import numpy as np
from sklearn.cluster import AgglomerativeClustering

class DiarizationEngine:
    def __init__(self, device: str):
        self.device = device

    def process(self, audio_path: str) -> list:
        print("\n[1/4] DIARIZATION: Loading audio & VAD...")
        
        # 1. Load audio using torchaudio (requires ffmpeg backend installed on D:)
        waveform, sample_rate = torchaudio.load(audio_path)
        if sample_rate != 16000:
            resampler = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=16000)
            waveform = resampler(waveform)
            sample_rate = 16000

        # Convert to mono if stereo
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)

        # 2. Run Silero VAD to find speech timestamps
        vad_model, utils = torch.hub.load(
            repo_or_dir='snakers4/silero-vad',
            model='silero_vad',
            force_reload=False,
            trust_repo=True
        )
        (get_speech_timestamps, _, read_audio, _, _) = utils

        # Get speech intervals
        speech_timestamps = get_speech_timestamps(
            waveform[0], 
            vad_model, 
            sampling_rate=sample_rate,
            threshold=0.5
        )

        if not speech_timestamps:
            print("Warning: No speech detected by VAD. Treating whole file as speech.")
            speech_timestamps = [{"start": 0, "end": waveform.shape[1]}]

        # 3. Extract speaker embeddings using SpeechBrain ECAPA-TDNN
        print("     Extracting speaker embeddings...")
        from speechbrain.inference.speaker import EncoderClassifier
        
        sb_device = torch.device(self.device if isinstance(self.device, str) else "cuda")
        
        classifier = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir="D:/ai_caches/huggingface/hub/models--speechbrain--spkrec-ecapa-voxceleb",
            run_opts={"device": str(sb_device)}
        )

        embeddings = []
        segments_meta = []

        # Slide a window over speech chunks to extract embeddings
        window_sample_rate = 16000
        window_duration = 1.5  # seconds
        step_duration = 0.75   # seconds
        
        window_size = int(window_duration * window_sample_rate)
        step_size = int(step_duration * window_sample_rate)

        for ts in speech_timestamps:
            start_sample = ts['start']
            end_sample = ts['end']
            
            for curr_start in range(start_sample, end_sample - window_size + 1, step_size):
                curr_end = curr_start + window_size
                chunk = waveform[:, curr_start:curr_end]
                
                if chunk.shape[1] < window_size:
                    continue

                # Compute embedding
                with torch.no_grad():
                    embedding = classifier.encode_batch(chunk)
                    embedding = torch.nn.functional.normalize(embedding, dim=2)
                    embedding = embedding.squeeze(0).squeeze(0).cpu().numpy()

                embeddings.append(embedding)
                segments_meta.append({
                    "start": curr_start / window_sample_rate,
                    "end": curr_end / window_sample_rate
                })

        if not embeddings:
            return [{"start": 0.0, "end": waveform.shape[1] / sample_rate, "speaker": "SPEAKER_00"}]

        # 4. Cluster speakers using Agglomerative Clustering
        print("     Clustering speakers...")
        X = np.array(embeddings)
        
        n_clust = min(2, len(X))
        clustering = AgglomerativeClustering(n_clusters=n_clust, metric='cosine', linkage='average')
        labels = clustering.fit_predict(X)

        diar_segments = []
        current_speaker = f"SPEAKER_{labels[0]:02d}"
        seg_start = segments_meta[0]["start"]
        seg_end = segments_meta[0]["end"]

        for i in range(1, len(labels)):
            spk = f"SPEAKER_{labels[i]:02d}"
            if spk == current_speaker:
                seg_end = segments_meta[i]["end"]
            else:
                diar_segments.append({"start": seg_start, "end": seg_end, "speaker": current_speaker})
                current_speaker = spk
                seg_start = segments_meta[i]["start"]
                seg_end = segments_meta[i]["end"]

        diar_segments.append({"start": seg_start, "end": seg_end, "speaker": current_speaker})

        del classifier
        return diar_segments

    def cleanup(self):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()