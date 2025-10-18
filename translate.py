import argparse, json, pathlib
from typing import List, Dict
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

# NLLB language codes
LANGMAP = {
    "en": "eng_Latn",
    "hi": "hin_Deva",
}

def load_jsonl(path: str) -> List[Dict]:
    return [json.loads(l) for l in open(path, "r", encoding="utf-8").read().splitlines()]

def get_pipeline(model_name: str, src_lang: str, tgt_lang: str):
    # For NLLB we need forced_bos_token_id; for OPUS we can use pipeline directly
    if "nllb" in model_name:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        forced_bos = tokenizer.convert_tokens_to_ids(LANGMAP[tgt_lang])
        def translate_batch(texts: List[str]) -> List[str]:
            inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True)
            with torch.no_grad():
                outputs = model.generate(**inputs, max_new_tokens=256, forced_bos_token_id=forced_bos)
            return tokenizer.batch_decode(outputs, skip_special_tokens=True)
        return translate_batch
    else:
        # OPUS MT
        nlp = pipeline("translation", model=model_name)
        def translate_batch(texts: List[str]) -> List[str]:
            outs = nlp(texts)
            return [o["translation_text"] for o in outs]
        return translate_batch

def pick_model(src_lang: str, tgt_lang: str, family: str) -> str:
    if family == "opus":
        if src_lang == "en" and tgt_lang == "hi":
            return "Helsinki-NLP/opus-mt-en-hi"
        if src_lang == "hi" and tgt_lang == "en":
            return "Helsinki-NLP/opus-mt-hi-en"
    if family == "nllb":
        return "facebook/nllb-200-distilled-600M"
    raise ValueError("Unsupported pair/family")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/en_hi_test.jsonl")
    ap.add_argument("--out", default="translations.jsonl")
    ap.add_argument("--family", choices=["opus","nllb"], default="nllb")
    ap.add_argument("--batch_size", type=int, default=8)
    args = ap.parse_args()

    items = load_jsonl(args.data)
    preds = []
    for direction in [("en","hi"), ("hi","en")]:
        src_lang, tgt_lang = direction
        subset = [it for it in items if it["src_lang"] == src_lang and it["tgt_lang"] == tgt_lang]
        if not subset:
            continue
        model_name = pick_model(src_lang, tgt_lang, args.family)
        translate = get_pipeline(model_name, src_lang, tgt_lang)
        texts = [it["src"] for it in subset]
        # batching
        out_texts = []
        for i in range(0, len(texts), args.batch_size):
            out_texts.extend(translate(texts[i:i+args.batch_size]))
        for it, hyp in zip(subset, out_texts):
            preds.append({
                "src_lang": src_lang,
                "tgt_lang": tgt_lang,
                "src": it["src"],
                "ref": it["ref"],
                "hyp": hyp,
                "model": model_name,
                "family": args.family
            })

    pathlib.Path(args.out).write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in preds), encoding="utf-8")
    print(f"Wrote {len(preds)} lines to {args.out}")

if __name__ == "__main__":
    main()
