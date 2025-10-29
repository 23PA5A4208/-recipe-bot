import json
import os
from pathlib import Path
from typing import List, Optional, Dict, Any

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

APP_DIR = Path(__file__).parent
app = FastAPI(title="RecipeBot API")
app.mount("/ui", StaticFiles(directory=str(APP_DIR / "ui"), html=True), name="ui")

# Simple recipe templates without ML model
RECIPE_TEMPLATES = {
    ("egg", "onion"): {
        "title": "Spanish-Style Egg and Onion Scramble",
        "ingredients": ["2 eggs", "1 onion", "2 tbsp olive oil", "salt", "black pepper"],
        "steps": [
            "Slice the onion thinly.",
            "Heat olive oil in a pan over medium heat.",
            "Sauté onion until soft and lightly golden, about 5 minutes.",
            "Beat eggs with a pinch of salt and pepper.",
            "Pour eggs into the pan and scramble gently until just set.",
            "Serve warm."
        ],
        "time": "15 min",
        "servings": 2
    },
    ("pasta", "onion", "garlic"): {
        "title": "Garlic and Onion Pasta",
        "ingredients": ["200g pasta", "1 onion", "3 cloves garlic", "3 tbsp olive oil", "salt", "pepper"],
        "steps": [
            "Boil pasta in salted water until al dente.",
            "Slice onion and mince garlic.",
            "Heat olive oil in a large pan.",
            "Sauté onion and garlic until fragrant.",
            "Drain pasta and toss with the aromatics.",
            "Season with salt and pepper, serve immediately."
        ],
        "time": "25 min",
        "servings": 2
    },
    ("rice", "egg", "onion"): {
        "title": "Simple Egg Fried Rice",
        "ingredients": ["2 cups cooked rice", "2 eggs", "1 onion", "2 tbsp oil", "soy sauce", "salt"],
        "steps": [
            "Beat eggs and scramble in hot oil, set aside.",
            "Dice onion and stir-fry until translucent.",
            "Add cold rice and break up clumps.",
            "Return scrambled eggs to pan.",
            "Season with soy sauce and salt to taste.",
            "Serve hot."
        ],
        "time": "15 min",
        "servings": 2
    }
}

class SuggestRequest(BaseModel):
    ingredients: List[str] | str
    system_prompt: Optional[str] = None

def normalize_ingredients(ingredients: List[str] | str) -> tuple:
    if isinstance(ingredients, str):
        ings = [s.strip().lower() for s in ingredients.split(",") if s.strip()]
    else:
        ings = [s.strip().lower() for s in ingredients if s.strip()]
    return tuple(sorted(ings))

def find_matching_recipe(ingredients: tuple) -> Dict[str, Any]:
    # Try exact match first
    if ingredients in RECIPE_TEMPLATES:
        return RECIPE_TEMPLATES[ingredients]
    
    # Try partial matches (recipe contains all user ingredients)
    for recipe_ings, recipe in RECIPE_TEMPLATES.items():
        if all(ing in recipe_ings for ing in ingredients):
            return recipe
    
    # Fallback: generic recipe
    ing_list = list(ingredients)
    return {
        "title": f"Recipe with {', '.join(ing_list).title()}",
        "ingredients": ing_list + ["salt", "pepper", "oil"],
        "steps": [
            f"Prepare your {', '.join(ing_list)}.",
            "Heat oil in a pan over medium heat.",
            "Add ingredients and cook until done.",
            "Season with salt and pepper to taste.",
            "Serve warm."
        ],
        "time": "20-30 min",
        "servings": 2
    }

@app.get("/")
async def root():
    return RedirectResponse(url="/ui/")

@app.post("/api/suggest")
async def suggest(req: SuggestRequest):
    ingredients = normalize_ingredients(req.ingredients)
    recipe = find_matching_recipe(ingredients)
    return recipe

@app.post("/api/chat")
async def chat(req: dict):
    message = req.get("message", "")
    return {
        "reply": f"I'm a recipe assistant! For best results, ask me to suggest recipes with specific ingredients. You said: {message}"
    }