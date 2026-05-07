"""Quick MAUVE computation from results CSV."""
import sys
import json
import pandas as pd
import mauve

def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "results_with_text.csv"
    df = pd.read_csv(csv_path)
    df = df[df["generated_text"].notna() & (df["generated_text"].str.len() > 10)]

    results = []
    for model_id in df["model_id"].unique():
        mdf = df[df["model_id"] == model_id]
        ref = mdf[mdf["method_id"] == "none"]["generated_text"].tolist()[:80]

        for mid in ["dry", "repetition_penalty", "no_repeat_ngram", "presence_penalty", "frequency_penalty"]:
            texts = mdf[mdf["method_id"] == mid]["generated_text"].tolist()[:80]
            n = min(len(ref), len(texts))
            if n < 10:
                continue

            print(f"{model_id}/{mid} (n={n})...", flush=True)
            try:
                out = mauve.compute_mauve(
                    p_text=ref[:n], q_text=texts[:n],
                    device_id=-1, max_text_length=256,
                    verbose=False, featurize_model_name="gpt2",
                )
                print(f"  MAUVE = {out.mauve:.4f}", flush=True)
                results.append({
                    "model_id": model_id,
                    "method_id": mid,
                    "mauve": round(out.mauve, 4),
                })
            except Exception as e:
                print(f"  Error: {e}", flush=True)

    with open("mauve_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"DONE: {len(results)} scores computed")
    for r in results:
        print(f"  {r['model_id']}/{r['method_id']}: {r['mauve']}")

if __name__ == "__main__":
    main()
