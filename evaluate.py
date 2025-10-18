import argparse, json
from sacrebleu.metrics import BLEU, CHRF

def read_jsonl(path):
    return [json.loads(l) for l in open(path, "r", encoding="utf-8").read().splitlines()]

def group(entries, src_lang, tgt_lang):
    return [e for e in entries if e["src_lang"]==src_lang and e["tgt_lang"]==tgt_lang]

def score(split):
    refs = [[e["ref"] for e in split]]  # sacrebleu expects list-of-lists
    hyps = [e["hyp"] for e in split]
    bleu = BLEU().corpus_score(hyps, refs)
    chrf = CHRF(word_order=2).corpus_score(hyps, refs)
    return bleu, chrf

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="translations.jsonl")
    args = ap.parse_args()
    entries = read_jsonl(args.preds)

    for (src, tgt) in [("en","hi"), ("hi","en")]:
        part = group(entries, src, tgt)
        if not part:
            continue
        model = part[0]["model"]
        bleu, chrf = score(part)
        print(f"{src}->{tgt} | model: {model}")
        print(f"  BLEU : {bleu.score:.2f}")
        print(f"  chrF : {chrf.score:.2f}")

if __name__ == "__main__":
    main()
