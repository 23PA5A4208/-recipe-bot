import requests

def main():
    print("RecipeBot CLI - enter ingredients (comma separated) or 'quit' to exit")
    while True:
        line = input("Ingredients> ").strip()
        if not line:
            continue
        if line.lower() in {"q", "quit", "exit"}:
            break
        try:
            resp = requests.post(
                "http://localhost:8000/api/suggest",
                json={"ingredients": line},
                timeout=120,
            )
            resp.raise_for_status()
            data = resp.json()
            print("\nTitle:", data.get("title"))
            print("Ingredients:")
            for it in data.get("ingredients", []):
                print(" -", it)
            print("Steps:")
            for i, st in enumerate(data.get("steps", []), 1):
                print(f" {i}. {st}")
            print("Time:", data.get("time"))
            print("Servings:", data.get("servings"))
            print()
        except Exception as e:
            print("Error:", e)

if __name__ == "__main__":
    main()
