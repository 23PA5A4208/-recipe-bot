# RecipeBot: Local LLM + Chatbot

RecipeBot is a fully local recipe-suggestion chatbot. It fine-tunes a small open-source LLM on a custom recipes dataset, exposes a JSON API via FastAPI, and includes a minimal web UI and CLI.

## Features
- Local model: flan-t5-small (runs on CPU)
- Fine-tuning with LoRA (PEFT) on your recipes dataset
- FastAPI JSON API endpoints
- Simple web UI and CLI client
- Runs on Windows/Linux without external services

## Requirements
- Python 3.10+
- Internet (one-time) to download base model weights from Hugging Face

## Quickstart

### 1) Create and activate a virtual environment
- Windows (PowerShell):
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\Activate.ps1
  ```
- Linux/macOS (bash):
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  ```

### 2) Install dependencies
- Windows CPU-only PyTorch:
  ```powershell
  pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
  ```
- Linux/macOS CPU-only PyTorch:
  ```bash
  pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu
  ```

If you have a CUDA GPU and want to accelerate training/inference, install the appropriate torch wheel for your CUDA version instead of the CPU index above (see https://pytorch.org/get-started/locally/), then do `pip install -r requirements.txt`.

### 3) Inspect or add training data
A small sample dataset is included at `data/recipes_sample.jsonl`. Each line is a JSON object:
```json
{"instruction": "...", "input": "comma separated ingredients", "output": "<JSON recipe string>"}
```
You can convert your CSV to the required JSONL format using:
```bash
python data/prepare_from_csv.py --csv data/your_recipes.csv --out data/custom_recipes.jsonl
```

### 4) Fine-tune (LoRA)
CPU-friendly defaults (slow but works on a laptop):
```bash
python train.py --data_path data/recipes_sample.jsonl --epochs 2 --output_dir models/recipe-lora
```
Optional: merge LoRA into a full model for simpler serving (larger on disk):
```bash
python train.py --data_path data/recipes_sample.jsonl --epochs 2 --output_dir models/recipe-lora --merge_to models/recipe-model
```

### 5) Serve the API and Web UI
Start the FastAPI server:
```bash
uvicorn serve:app --host 0.0.0.0 --port 8000
```
Open the UI at http://localhost:8000/ui

### 6) Try it (examples)
- API (ingredients to recipe):
  ```bash
  curl -X POST http://localhost:8000/api/suggest -H "Content-Type: application/json" -d '{"ingredients": ["egg", "onion"]}'
  ```
  Expected JSON (shape):
  ```json
  {
    "title": "...",
    "ingredients": ["..."],
    "steps": ["..."],
    "time": "...",
    "servings": 2
  }
  ```
- CLI:
  ```bash
  python cli_chat.py
  ```

## Project Structure
```
recipe-bot/
  data/
    recipes_sample.jsonl
    prepare_from_csv.py
  models/
    (generated: recipe-lora/ and/or recipe-model/)
  ui/
    index.html
    app.js
    styles.css
  train.py
  serve.py
  cli_chat.py
  requirements.txt
  README.md
```

## Notes
- Default base model: `google/flan-t5-small` (~80M params). It’s CPU-friendly and suitable for quick demos.
- For better quality (slower), you can switch the base model via `--base_model` in `train.py` and `serve.py`.
- If you see JSON parsing errors from the model, the server will attempt to recover. Improve reliability by training with more JSON-format targets.

## Troubleshooting
- Slow training on CPU is expected. Reduce `--epochs`, `--max_samples`, or use a GPU.
- If Windows blocks script execution, run PowerShell as Administrator and set: `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`.
- If torch install fails, use the correct wheel from PyTorch website.
