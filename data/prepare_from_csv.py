import argparse
import csv
import json
from pathlib import Path

TEMPLATE_INSTRUCTION = (
    "Generate a recipe from these ingredients. Return strict JSON with keys: title, ingredients, steps, time, servings."
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Input CSV with columns: ingredients,title,ingredients_out,steps,time,servings (flexible)")
    ap.add_argument("--out", required=True, help="Output JSONL path")
    args = ap.parse_args()

    in_path = Path(args.csv)
    out_path = Path(args.out)

    rows = []
    with in_path.open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for r in reader:
            ingredients_in = r.get("ingredients") or r.get("input") or r.get("ings") or ""
            # If you have ground truth recipes, map them; otherwise leave output empty to let the model generalize
            output_obj = {
                "title": r.get("title", "Recipe"),
                "ingredients": json.loads(r.get("ingredients_out", "[]")) if r.get("ingredients_out") else [s.strip() for s in ingredients_in.split(",") if s.strip()],
                "steps": json.loads(r.get("steps", "[]")) if r.get("steps") else ["Mix ingredients and cook to taste."],
                "time": r.get("time", "20-30 min"),
                "servings": int(r.get("servings", "2")),
            }
            rows.append({
                "instruction": TEMPLATE_INSTRUCTION,
                "input": ingredients_in,
                "output": json.dumps(output_obj, ensure_ascii=False),
            })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as w:
        for r in rows:
            w.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Wrote {len(rows)} examples to {out_path}")


if __name__ == "__main__":
    main()
