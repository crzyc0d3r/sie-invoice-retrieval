"""Offline checks of the four SDK calls."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import create_autospec, patch

import numpy as np
from sie_sdk import SIEClient

import invoice


def score(key, rank, logit):
    return {"item_id": key, "rank": rank, "score": logit}


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.question, (self.issuer, self.terms, self.noise) = invoice.read_case(invoice.EXAMPLE)
        self.passages = [self.noise, self.issuer, self.terms]
        self.client = create_autospec(SIEClient, instance=True)
        self.client.encode.return_value = [{"dense": np.zeros(384)} for _ in self.passages]
        # Row positions, input IDs and ranks all differ.
        self.client.score.return_value = {"scores": [
            score("2", 1, -1.1), score("0", 2, -11.4), score("1", 0, 3.0),
        ]}
        self.entity = dict(text="Northwind Logistics", label="organization",
                           start=31, end=50, score=0.98)
        self.client.extract.return_value = {"entities": [self.entity]}
        self.client.generate.return_value = {
            "text": " Northwind Logistics issued the invoice for $18,240.\n",
            "finish_reason": "stop",
            "usage": dict(prompt_tokens=85, completion_tokens=16, total_tokens=101),
        }

    def execute(self, generate=True):
        return invoice.run(self.client, self.question, self.passages, generate=generate)

    def test_reject_bad_base_urls(self):
        for url in ("file:///tmp", "http://user@localhost", "https://localhost/?q=1", ""):
            with self.subTest(url=url), self.assertRaises(ValueError):
                invoice.check_ready(url)

    @patch("invoice.urlopen")
    def test_readiness_requires_http_200(self, get):
        get.return_value.__enter__.return_value.status = 204
        with self.assertRaisesRegex(ValueError, "not ready"):
            invoice.check_ready("http://localhost:8080/")
        get.assert_called_once_with("http://localhost:8080/readyz", timeout=5)

    def test_cpu_stops_after_extraction(self):
        report = self.execute(False)
        self.assertEqual(report["embedding_shape"], [3, 384])
        self.assertIsNone(report["generation"])
        self.client.generate.assert_not_called()
        self.assertEqual([c[0] for c in self.client.method_calls], ["encode", "score", "extract"])

    def test_items_keep_original_identity(self):
        self.execute()
        docs = [dict(id=str(i), text=p) for i, p in enumerate(self.passages)]
        self.client.encode.assert_called_once_with(invoice.ENCODER, docs)
        self.client.score.assert_called_once_with(invoice.RERANKER, {"text": self.question}, docs)

    def test_top_one_for_extraction(self):
        out = self.execute()
        self.assertEqual(out["extraction"], {"item_id": "1", "entities": [self.entity]})
        self.client.extract.assert_called_once_with(
            invoice.EXTRACTOR, {"text": self.issuer}, labels=["organization", "date", "amount"]
        )

    def test_top_two_for_generation(self):
        out = self.execute()["generation"]
        self.assertEqual(out["item_ids"], ["1", "2"])
        model, prompt = self.client.generate.call_args.args
        self.assertEqual(model, invoice.GENERATOR)
        self.assertEqual(self.client.generate.call_args.kwargs["max_new_tokens"], 64)
        self.assertIn(self.issuer + " " + self.terms, prompt)
        self.assertNotIn(self.noise, prompt)
        self.assertIn(self.question, prompt)
        self.assertEqual(out["text"], "Northwind Logistics issued the invoice for $18,240.")
        self.assertEqual(out["usage"], self.client.generate.return_value["usage"])

    def test_single_passage_and_empty_extraction(self):
        self.passages = [self.terms]
        self.client.encode.return_value = [{"dense": np.zeros(384)}]
        self.client.score.return_value = {"scores": [score("0", 0, 1)]}
        self.client.extract.return_value = {"entities": []}
        report = self.execute()
        self.assertEqual(report["generation"]["item_ids"], ["0"])
        self.assertEqual(report["extraction"]["entities"], [])

    def test_wrong_size_or_count(self):
        for arr in ([], [{"dense": np.zeros(383)}] * 3):
            self.client.encode.return_value = arr
            with self.assertRaisesRegex(ValueError, "384"):
                self.execute()
        self.client.score.assert_not_called()

    def test_invalid_ranking_stops_before_extraction(self):
        good = self.client.score.return_value["scores"]
        for bad in ([], good[:2], good[:2] + [good[0]], good[:2] + [score("-1", 0, 3)],
                    good[:2] + [score("1", 2, 3)], good[:2] + [score("1", 0, float("nan"))]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.client.score.return_value = {"scores": bad}
                self.execute()
        self.client.extract.assert_not_called()

    def test_repeated_text_preserves_ids(self):
        rows = invoice.rank_texts([score("1", 0, 2), score("0", 1, 2)], {"0": "A", "1": "A"})
        self.assertEqual([row["item_id"] for row in rows], ["1", "0"])

    def test_wrong_offsets_stop_generation(self):
        self.entity["end"] += 1
        with self.assertRaisesRegex(ValueError, "offsets"):
            self.execute()
        self.client.generate.assert_not_called()

    def test_partial_answer_is_not_a_completed_result(self):
        for reason, text in [("length", "Invoice"), ("error", "bad"), ("stop", "  ")]:
            self.client.generate.return_value.update(finish_reason=reason, text=text)
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                self.execute()

    def test_invalid_cases(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "case.json"
            for question, passages in (("", ["a"]), (42, ["a"]), ("?", []),
                                       ("?", "doc"), ("?", [None]), ("?", [" "])):
                path.write_text(json.dumps(dict(question=question, passages=passages)), encoding="utf-8")
                with self.subTest(question=question, passages=passages), self.assertRaises(ValueError):
                    invoice.read_case(path)


if __name__ == "__main__":
    unittest.main()
