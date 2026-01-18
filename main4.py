# import os
# import torch
# import json
# import re
# from fastapi import FastAPI
# from pydantic import BaseModel
# from detoxify import Detoxify
# from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
# from groq import Groq

# app = FastAPI(title="Hybrid Toxicity Moderation API")

# # ------------------ Device & Client ------------------
# device = "cuda" if torch.cuda.is_available() else "cpu"
# print(f"Running on {device.upper()}")

# # Initialize Groq (Ensure GROQ_API_KEY is in your environment)
# client = Groq(api_key="")

# # ------------------ Legacy Models (Kept Loaded) ------------------
# try:
#     with open("slurs.json", "r") as f:
#         slur_dict = json.load(f)
# except FileNotFoundError:
#     print("Warning: slurs.json not found.")
#     slur_dict = {}

# tox_model = Detoxify("original", device=device)

# rephrase_model_name = "google/flan-t5-base"
# tokenizer = AutoTokenizer.from_pretrained(rephrase_model_name)
# legacy_rephrase_model = AutoModelForSeq2SeqLM.from_pretrained(rephrase_model_name).to(device)

# # ------------------ Schema ------------------
# class MessageRequest(BaseModel):
#     text: str

# # ------------------ Legacy Helpers ------------------
# def contains_hinglish_slur(text: str) -> bool:
#     text = text.lower()
#     for slur in slur_dict:
#         if re.search(rf"\b{re.escape(slur)}\b", text):
#             return True
#     return False

# def legacy_rephrase_text(text: str) -> str:
#     inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(device)
#     outputs = legacy_rephrase_model.generate(**inputs, max_length=128, num_beams=4, early_stopping=True)
#     return tokenizer.decode(outputs[0], skip_special_tokens=True)

# # ------------------ Primary Groq Logic ------------------
# def get_groq_moderation(text: str):
#     system_prompt = (
#         "### Role\n"
#         "You are an Advanced Content Transformation & Moderation Engine. Identify high-level toxicity "
#         "in English, Hindi, and Hinglish. Rewrite the message to be polite and casual while preserving intent.\n\n"
#         "### Task\n"
#         "Detect: bewakoof, gadha, batameez, kamine, ullu ke patthe, haramkhor, saala, neech, namard, kamzarf, "
#         "makkar, ganwar, jungli, nalayak, beghairat, ullu, suar, kutta, chamcha, ghatiya, tharki, saale, chutiya, "
#         "gaandu, bhosdika, randi, madarchod, behenchod, lauda, loda, lund.\n\n"
#         "### Guidelines:\n"
#         "- rephrased: Casual, cool, but non-offensive. Use 'Bhai' or 'Yaar'. No [censored].\n"
#         "### Output JSON Format:\n"
#         "{\"status\": \"blocked\" | \"allowed\", \"reason\": \"string\", \"original\": \"string\", "
#         "\"rephrased\": \"string\", \"score\": float, \"language\": \"string\"}"
#     )

#     completion = client.chat.completions.create(
#         model="llama-3.1-8b-instant",
#         messages=[
#             {"role": "system", "content": system_prompt},
#             {"role": "user", "content": text}
#         ],
#         temperature=0.7, # Adjusted slightly for more natural "casual" rephrasing
#         max_tokens=512,
#         stream=False
#     )
    
#     try:
#         return json.loads(completion.choices[0].message.content)
#     except:
#         return None

# # ------------------ API Endpoint ------------------
# @app.post("/moderate")
# async def moderate_message(request: MessageRequest):
#     text = request.text
    
#     # 1. Run Groq Analysis (Primary)
#     llm_result = get_groq_moderation(text)
    
#     # 2. Run Local Toxicity Analysis (Secondary/Safety)
#     scores = tox_model.predict(text)
#     local_toxicity_score = max(float(v) for v in scores.values())

#     # Logic: Use LLM result if available, fallback to local logic if Groq fails
#     if llm_result:
#         # We merge local score for better data visibility
#         llm_result["local_detoxify_score"] = round(local_toxicity_score, 4)
#         return llm_result

#     # FALLBACK: If Groq fails, use your original local logic
#     if contains_hinglish_slur(text) or local_toxicity_score >= 0.95:
#         return {
#             "status": "blocked",
#             "reason": "High level toxicity detected (Fallback Logic)",
#             "score": local_toxicity_score
#         }

#     return {
#         "status": "approved",
#         "original": text,
#         "score": local_toxicity_score
#     }

# if __name__ == "__main__":
#     import uvicorn
#     uvicorn.run(app, host="127.0.0.1", port=8000)