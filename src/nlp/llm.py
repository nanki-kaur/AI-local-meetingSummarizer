import gc
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

class LLMSummarizer:
    def __init__(self, device: str):
        self.device = device
        self.model_id = "Qwen/Qwen2.5-7B-Instruct"

    def process(self, speaker_turns: list) -> str:
        print("\n[4/4] LLM: Generating meeting summary (4-bit)...")
        
        transcript_text = "\n".join([f"{t['speaker']}: {t['text']}" for t in speaker_turns])
        
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16
        )

        tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            quantization_config=bnb_config,
            device_map="auto"
        )

        system_prompt = (
            "You are a professional AI meeting assistant. "
            "Analyze the transcript and output ONLY valid JSON with keys: "
            "'executive_summary', 'key_points', 'decisions', 'action_items'. "
            "Each action item must be an object: {'task': string, 'owner': string, 'deadline': string, 'priority': string}."
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Meeting Transcript:\n\n{transcript_text}"}
        ]

        text_input = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        model_inputs = tokenizer([text_input], return_tensors="pt").to(self.device)

        with torch.no_grad():
            output_ids = model.generate(
                **model_inputs,
                max_new_tokens=1500,
                temperature=0.3,
                do_sample=True
            )

        response = tokenizer.batch_decode(
            [output_ids[0][len(model_inputs.input_ids[0]):]], 
            skip_special_tokens=True
        )[0].strip()

        # Sanitize code fences if present
        if response.startswith("```json"):
            response = response[7:]
        if response.startswith("```"):
            response = response[3:]
        if response.endswith("```"):
            response = response[:-3]

        del model, tokenizer, model_inputs
        return response.strip()

    def cleanup(self):
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()