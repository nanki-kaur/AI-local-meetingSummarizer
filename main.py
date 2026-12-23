# CRITICAL IMPORT ORDER FIX
import transformers 

import os
from pydantic import ValidationError
from src.nlp.schemas import MeetingSummary, validate_meeting_summary
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
import aiofiles

from src.pipeline import MeetingSummarizerPipeline

app = FastAPI(title="AI Meeting Summarizer API", version="1.0")

UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

@app.get("/")
def health_check():
    return {"status": "System Online. Ready for audio uploads."}

@app.post("/summarize", response_model=MeetingSummary)
async def summarize_meeting(file: UploadFile = File(...)):
    try:
        temp_audio_path = UPLOAD_DIR / file.filename
        
        # Save uploaded file
        async with aiofiles.open(temp_audio_path, 'wb') as out_file:
            content = await file.read()
            await out_file.write(content)
            
        print(f"\n[API] Received file: {file.filename}. Starting pipeline...")
        
        # Run pipeline
        engine = MeetingSummarizerPipeline(str(temp_audio_path))
        report_str = engine.process()
        
        # Clean up temporary audio file
        os.remove(temp_audio_path)
        
            # Validate structured LLM output
        return validate_meeting_summary(report_str)

    except ValidationError:
        raise HTTPException(
            status_code=500,
            detail="Generated meeting summary failed schema validation."
        )

    except HTTPException:
        raise

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Meeting processing failed."
        )

if __name__ == "__main__":
    import uvicorn
    # Start the server on port 8000
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)