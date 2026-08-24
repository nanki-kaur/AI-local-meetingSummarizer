class TranscriptAligner:
    @staticmethod
    def align(diar_segments: list, asr_chunks: list) -> list:
        print("\n[3/4] ALIGNMENT: Matching timestamps to speakers...")
        words = []
        
        # 1. Break chunks into words with approximated midpoints
        for chunk in asr_chunks:
            start, end = chunk["timestamp"]
            end = end if end is not None else start + 5.0
            tokens = chunk["text"].strip().split()
            if not tokens:
                continue
                
            dur_per_token = (end - start) / len(tokens)
            for i, token in enumerate(tokens):
                w_start = start + (i * dur_per_token)
                words.append({
                    "text": token,
                    "mid": w_start + (dur_per_token / 2)
                })

        # 2. Lookup speaker per word
        def get_speaker(t):
            for seg in diar_segments:
                if seg["start"] <= t <= seg["end"]:
                    return seg["speaker"]
            return "UNKNOWN"

        turns = []
        current_turn = None

        for w in words:
            spk = get_speaker(w["mid"])
            if spk == "UNKNOWN":
                continue

            if current_turn is None or current_turn["speaker"] != spk:
                if current_turn:
                    turns.append(current_turn)
                current_turn = {"speaker": spk, "text": [w["text"]]}
            else:
                current_turn["text"].append(w["text"])

        if current_turn:
            turns.append(current_turn)

        for turn in turns:
            turn["text"] = " ".join(turn["text"])

        return turns