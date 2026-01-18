import os
import torch
import json
import re
from fastapi import FastAPI
from pydantic import BaseModel
from detoxify import Detoxify
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from groq import Groq

import os
from dotenv import load_dotenv
load_dotenv()
# Now you can access it like this
api_key = os.getenv("MY_API_KEY")
app = FastAPI(title="Reliable Hinglish Moderation API")

# ------------------ Device & Client ------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
client = Groq(api_key=api_key)

# ------------------ Legacy Models (Disconnected but Loaded) ------------------
try:
    with open("slurs.json", "r") as f:
        slur_dict = json.load(f)
except FileNotFoundError:
    slur_dict = {}

tox_model = Detoxify("original", device=device)

# Legacy rephraser kept loaded as per your request
rephrase_model_name = "google/flan-t5-base"
tokenizer = AutoTokenizer.from_pretrained(rephrase_model_name)
legacy_rephrase_model = AutoModelForSeq2SeqLM.from_pretrained(rephrase_model_name).to(device)

# ------------------ Schema ------------------
class MessageRequest(BaseModel):
    text: str

# ------------------ Primary Groq Logic ------------------
def get_groq_moderation(text: str):
    system_prompt = (
        "### Role\n"
        "You are an Advanced Content Transformation & Moderation Engine. Identify high-level toxicity "
        "in English, Hindi, and Hinglish. Rewrite the message to be polite and casual while preserving intent.\n\n"
        "### Task\n"
        "Detect: bewakoof, gadha, batameez, kamine, ullu ke patthe, haramkhor, saala, neech, namard, kamzarf, "
        "makkar, ganwar, jungli, nalayak, beghairat, ullu, suar, kutta, chamcha, ghatiya, tharki, saale, chutiya, "
        "gaandu, bhosdika, randi, madarchod, behenchod, lauda, loda, lund.\n\n"
        "### Guidelines:\n"
        "- rephrased: Casual, cool, but non-offensive. Use 'Bhai' or 'Yaar'. No [censored].\n"
        "### Output JSON Format (Strictly follow this):\n"
        "{\"status\": \"blocked\" | \"rephrased\" | \"approved\", \"reason\": \"string\", \"original\": \"string\", "
        "\"rephrased\": \"string\", \"score\": float, \"language\": \"string\"}"
    )

    try:
        completion = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": text}
            ],
            temperature=0, # Changed to 0 for strict JSON adherence
            max_tokens=512,
            stream=False
        )
        return json.loads(completion.choices[0].message.content)
    except:
        return None

# ------------------ API Endpoint ------------------
@app.post("/moderate")
async def moderate_message(request: MessageRequest):
    text = request.text
    
    # 1. Run Local Detoxify (Secondary check / Score reference)
    scores = tox_model.predict(text)
    local_score = round(max(float(v) for v in scores.values()), 4)

    # 2. Run Groq Analysis (Primary for Hinglish & Rephrasing)
    llm_result = get_groq_moderation(text)

    # Use LLM score if available, otherwise use local score
    final_score = llm_result["score"] if llm_result and "score" in llm_result else local_score
    
    # Ensure all variables are ready for consistent JSON
    status = "approved"
    reason = "none"
    rephrased_text = text
    language = llm_result.get("language", "unknown") if llm_result else "unknown"

    # --- THE LOGIC THRESHOLDS ---
    
    if final_score >= 0.95:
        status = "blocked"
        reason = "High level toxicity detected"
        rephrased_text = llm_result.get("rephrased", text) if llm_result else text
    
    elif final_score >= 0.4:
        status = "rephrased"
        reason = "Moderate toxicity detected"
        # Prioritize Groq's smart rephrase, then fallback to original
        rephrased_text = llm_result.get("rephrased", text) if llm_result else text

    else:
        status = "approved"
        reason = "none"
        rephrased_text = text

    # Final Standardized JSON for Frontend
    return {
        "status": status,
        "original": text,
        "rephrased": rephrased_text,
        "score": final_score,
        "reason": reason,
        "language": language
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)