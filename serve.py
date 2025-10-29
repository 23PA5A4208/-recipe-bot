import json
import os
import re
from pathlib import Path
from typing import List, Optional, Dict, Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from peft import PeftModel

APP_DIR = Path(__file__).parent
MODEL_MERGED_DIR = APP_DIR / "models" / "recipe-model"
MODEL_LORA_DIR = APP_DIR / "models" / "recipe-lora"
BASE_MODEL_NAME = os.environ.get("BASE_MODEL", "google/flan-t5-small")

app = FastAPI(title="RecipeBot API")
app.mount("/ui", StaticFiles(directory=str(APP_DIR / "ui"), html=True), name="ui")


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)

    if MODEL_MERGED_DIR.exists():
        model = AutoModelForSeq2SeqLM.from_pretrained(str(MODEL_MERGED_DIR))
        tok = AutoTokenizer.from_pretrained(str(MODEL_MERGED_DIR))
        return model, tok

    model = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL_NAME)
    if MODEL_LORA_DIR.exists():
        model = PeftModel.from_pretrained(model, str(MODEL_LORA_DIR))
        # when serving peft, keep base tokenizer
    return model, tokenizer


MODEL, TOKENIZER = load_model()


class SuggestRequest(BaseModel):
    ingredients: List[str] | str
    system_prompt: Optional[str] = None


class ChatRequest(BaseModel):
    message: str
    history: Optional[List[Dict[str, str]]] = None


def to_list_or_str(ingredients: List[str] | str) -> str:
    if isinstance(ingredients, list):
        return ", ".join([s.strip() for s in ingredients if s.strip()])
    return ingredients


def build_prompt(ingredients_csv: str, system_prompt: Optional[str]) -> str:
    sys = system_prompt or (
        "You are a helpful recipe assistant. Use only provided ingredients plus common pantry items (salt, pepper, oil, water)."
    )
    instruction = (
        "Generate a single coherent recipe using the given ingredients. Return strictly valid JSON with keys: "
        "title (string), ingredients (string array), steps (string array), time (string), servings (integer)."
    )
    prompt = (
        f"Instruction: {instruction}\n"
        f"System: {sys}\n"
        f"Ingredients: {ingredients_csv}\n"
        f"Response:"
    )
    return prompt


JSON_BLOCK_RE = re.compile(r"\{[\s\S]*\}")


def extract_json(text: str) -> Dict[str, Any]:
    # Try direct parse first
    try:
        return json.loads(text)
    except Exception:
        pass
    # Fallback: extract first JSON-looking block
    m = JSON_BLOCK_RE.search(text)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    raise ValueError("Model did not return valid JSON")


@app.get("/")
async def root():
    return RedirectResponse(url="/ui/")


@app.post("/api/suggest")
async def suggest(req: SuggestRequest):
    ings_csv = to_list_or_str(req.ingredients)
    prompt = build_prompt(ings_csv, req.system_prompt)
    inputs = TOKENIZER(prompt, return_tensors="pt")
    outputs = MODEL.generate(
        **inputs,
        max_new_tokens=320,
        temperature=0.7,
        top_p=0.95,
        do_sample=True,
        num_beams=1,
    )
    text = TOKENIZER.decode(outputs[0], skip_special_tokens=True)
    try:
        data = extract_json(text)
    except Exception:
        # Fallback minimal schema
        data = {
            "title": f"Recipe with {ings_csv}",
            "ingredients": [s.strip() for s in ings_csv.split(",") if s.strip()],
            "steps": [text.strip()[:2000] or "Combine ingredients and cook to taste."],
            "time": "20-30 min",
            "servings": 2,
        }
    return data


@app.post("/api/chat")
async def chat(req: ChatRequest):
    history = req.history or []
    history_text = "\n".join([f"{m['role'].capitalize()}: {m['content']}" for m in history])
    prompt = (
        "Instruction: You are a helpful cooking assistant. Answer succinctly.\n"
        + (history_text + "\n" if history_text else "")
        + f"User: {req.message}\nAssistant:"
    )
    inputs = TOKENIZER(prompt, return_tensors="pt")
    outputs = MODEL.generate(
        **inputs,
        max_new_tokens=256,
        temperature=0.7,
        top_p=0.95,
        do_sample=True,
        num_beams=1,
    )
    text = TOKENIZER.decode(outputs[0], skip_special_tokens=True)
    return {"reply": text.strip()}
