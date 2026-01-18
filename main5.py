# import os
# import torch
# import json
# import re
# from fastapi import FastAPI
# from pydantic import BaseModel
# from detoxify import Detoxify
# from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
# from groq import Groq

# app = FastAPI(title="Unified Toxicity Moderation API")

# # ------------------ Device & Client ------------------
# device = "cuda" if torch.cuda.is_available() else "cpu"
# client = Groq(api_key="")

# # ------------------ Legacy Models ------------------
# tox_model = Detoxify("original", device=device)

# # ------------------ Schema ------------------
# class MessageRequest(BaseModel):
#     text: str

# # ------------------ Primary Groq Logic ------------------
# def get_groq_moderation(text: str):
#     system_prompt = (
#         "### Role\n"
#         "You are an Advanced Content Transformation & Moderation Engine. Identify toxicity "
#         "in English, Hindi, and Hinglish. Rewrite the message to be polite and casual while preserving intent.\n\n"
#         "### Task\n"
#         "Detect: bewakoof, gadha, batameez, kamine, ullu ke patthe, haramkhor, saala, neech, namard, kamzarf, "
#         "makkar, ganwar, jungli, nalayak, beghairat, ullu, suar, kutta, chamcha, ghatiya, tharki, saale, chutiya, "
#         "gaandu, bhosdika, randi, madarchod, behenchod, lauda, loda, lund.\n\n"
#         "### Guidelines:\n"
#         "- rephrased: Casual, cool, but non-offensive. Use 'Bhai' or 'Yaar'. No [censored].\n"
#         "### Output JSON Format:\n"
#         "{\"status\": \"blocked\" | \"rephrased\" | \"approved\", \"reason\": \"string\", \"original\": \"string\", "
#         "\"rephrased\": \"string\", \"score\": float, \"language\": \"string\"}"
#     )

#     try:
#         completion = client.chat.completions.create(
#             model="llama-3.1-8b-instant",
#             messages=[
#                 {"role": "system", "content": system_prompt},
#                 {"role": "user", "content": text}
#             ],
#             temperature=0, # Low temperature for consistent JSON
#             max_tokens=512,
#             response_format={"type": "json_object"} # Force JSON mode
#         )
#         return json.loads(completion.choices[0].message.content)
#     except Exception as e:
#         print(f"Groq Error: {e}")
#         return None

# # ------------------ API Endpoint ------------------
# @app.post("/moderate")
# async def moderate_message(request: MessageRequest):
#     text = request.text
    
#     # 1. Get initial score from Local Detoxify (very fast)
#     local_scores = tox_model.predict(text)
#     score = round(max(float(v) for v in local_scores.values()), 4)

#     # 2. Get detailed analysis and rephrasing from Groq
#     llm_result = get_groq_moderation(text)
    
#     # Extract language from LLM if available, otherwise default
#     language = llm_result.get("language", "unknown") if llm_result else "unknown"
    
#     # Use LLM score if local score is low but LLM detected a Hinglish slur
#     final_score = max(score, llm_result.get("score", 0)) if llm_result else score

#     # ------------------ Unified Logic Thresholds ------------------
    
#     # CASE 1: HIGH TOXICITY
#     if final_score >= 0.95:
#         return {
#             "status": "blocked",
#             "original": text,
#             "rephrased": llm_result.get("rephrased", text) if llm_result else text,
#             "score": final_score,
#             "reason": "High level toxicity detected",
#             "language": language
#         }

#     # CASE 2: MEDIUM TOXICITY (Rephrase)
#     elif final_score >= 0.4:
#         return {
#             "status": "rephrased",
#             "original": text,
#             "rephrased": llm_result.get("rephrased", "Be polite, friend.") if llm_result else "Please use better language.",
#             "score": final_score,
#             "reason": "Mild toxicity detected",
#             "language": language
#         }

#     # CASE 3: CLEAN
#     else:
#         return {
#             "status": "approved",
#             "original": text,
#             "rephrased": text,
#             "score": final_score,
#             "reason": "none",
#             "language": language
#         }

# if __name__ == "__main__":
#     import uvicorn
#     uvicorn.run(app, host="127.0.0.1", port=8000)