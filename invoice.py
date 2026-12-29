"""Inspect the evidence for an invoice answer using one SIE endpoint."""

import argparse
import json
import math
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

from sie_sdk import SIEClient
from sie_sdk.client.errors import SIEError
from sie_sdk.types import Item

ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
EXTRACTOR = "urchade/gliner_multi-v2.1"
GENERATOR = "Qwen/Qwen3-0.6B"
LABELS = ("organization", "date", "amount")
EXAMPLE = Path(__file__).with_name("invoice.json")


def check_ready(url: str) -> None:
    """Fail promptly if the server isn't up before starting any model loads."""
    endpoint = urlsplit(url)
    if (endpoint.scheme not in {"http", "https"} or not endpoint.hostname
            or endpoint.username is not None or endpoint.query or endpoint.fragment):
        raise ValueError("Supply an HTTP(S) base URL without credentials, query or fragment")
    with urlopen(url.rstrip("/") + "/readyz", timeout=5) as response:
        if response.status != 200:
            raise ValueError("SIE is not ready")


def read_case(path: Path) -> tuple[str, list[str]]:
    case = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(case, dict):
        raise ValueError("Expected a JSON object with question and passages")
    question, passages = case.get("question"), case.get("passages")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Supply a nonempty question")
    if not isinstance(passages, list) or not passages or any(
        not isinstance(p, str) or not p.strip() for p in passages
    ):
        raise ValueError("Supply at least one nonempty passage")
    return question, passages


def rank_texts(scores: list[dict], texts: dict[str, str]) -> list[dict]:
    """Keep identity separate from rank, even for shuffled or repeated text."""
    if len(scores) != len(texts) or {s["item_id"] for s in scores} != texts.keys():
        raise ValueError("Expected exactly one score per passage ID")
    ordered = sorted(scores, key=lambda s: s["rank"])
    ranking = []
    for rank, row in enumerate(ordered):
        if row["rank"] != rank or not math.isfinite(row["score"]):
            raise ValueError("Expected consecutive ranks from zero and finite scores")
        key = row["item_id"]
        ranking.append(dict(rank=rank, item_id=key, score=row["score"], text=texts[key]))
    return ranking


def prompt_for(question: str, context: str) -> str:
    # The native generate API continues raw text. Format a non-thinking Qwen3 turn.
    return (
        "<|im_start|>user\nAnswer in one sentence using only the context. "
        "If a fact is missing, say it is unknown.\n\n"
        f"Context: {context}\n\nQuestion: {question}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def run(client: SIEClient, question: str, passages: list[str], *, generate: bool) -> dict:
    texts = {str(i): passage for i, passage in enumerate(passages)}
    items = [Item(id=key, text=text) for key, text in texts.items()]
    docs = client.encode(ENCODER, items)
    if len(docs) != len(items) or any(d["dense"].shape != (384,) for d in docs):
        raise ValueError("Expected one 384-dimensional MiniLM vector per passage")

    # The cross-encoder reads each original text together with the question.
    scores = client.score(RERANKER, Item(text=question), items)
    ranking = rank_texts(scores["scores"], texts)
    best = ranking[0]
    spans = client.extract(EXTRACTOR, Item(text=best["text"]), labels=list(LABELS))
    entities = spans["entities"]
    for span in entities:
        start, end = span["start"], span["end"]
        if (not isinstance(start, int) or not isinstance(end, int)
                or not 0 <= start < end <= len(best["text"])
                or best["text"][start:end] != span["text"]):
            raise ValueError("Entity offsets do not match the top passage")
    result = {
        "question": question,
        "embedding_shape": [len(docs), len(docs[0]["dense"])],
        "ranking": ranking,
        "extraction": {"item_id": best["item_id"], "entities": entities},
        "generation": None,
    }
    if generate:
        evidence = ranking[:2]
        context = " ".join(r["text"] for r in evidence)
        answer = client.generate(
            GENERATOR, prompt_for(question, context), max_new_tokens=64, temperature=0.0
        )
        if answer["finish_reason"] != "stop" or not answer["text"].strip():
            raise ValueError(f"Incomplete generation ({answer['finish_reason']})")
        result["generation"] = {
            "item_ids": [r["item_id"] for r in evidence],
            "text": answer["text"].strip(),
            "usage": answer["usage"],
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080", help="SIE base URL")
    parser.add_argument("--input", type=Path, default=EXAMPLE, help="Case JSON file")
    parser.add_argument("--generate", action="store_true", help="Also call the Qwen worker")
    args = parser.parse_args()
    try:
        question, passages = read_case(args.input)
        check_ready(args.url)
        with SIEClient(args.url, connect_timeout_s=5, read_timeout_s=300) as client:
            result = run(client, question, passages, generate=args.generate)
        print(json.dumps(result, indent=2, allow_nan=False))
    except SIEError as error:
        parser.exit(1, f"{type(error).__name__}: check /readyz and the serving models.\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
