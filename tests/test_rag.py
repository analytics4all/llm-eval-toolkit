import contextlib
import io
import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from llm_eval_toolkit.cli import main
from llm_eval_toolkit.rag import evaluate_rag


def trace(**changes):
    row = {'id': 'q1', 'query': 'Which code?', 'retrieved': [
        {'id': 'irrelevant', 'text': 'Unrelated'},
        {'id': 'weak', 'text': 'Partial hint'},
        {'id': 'gold', 'text': 'Code is A'}],
        'context_ids': ['gold'], 'relevance': {'irrelevant': 0, 'weak': 1, 'gold': 3, 'missed': 1},
        'answer': 'Code is A', 'claims': [{'text': 'Code is A', 'citations': ['gold']}],
        'reference': 'Code is A', 'expected_abstain': False, 'abstained': False}
    row.update(changes)
    return row


class ExactNLI:
    def predict(self, pairs):
        return [dict(entailment=.98, contradiction=.01, neutral=.01)
                if premise == claim else dict(entailment=.01, contradiction=.01, neutral=.98)
                for premise, claim in pairs]


class Embedder:
    def encode(self, texts):
        return [[1, 0] if s == 'Code is A' else [0, 1] for s in texts]


class RagTests(unittest.TestCase):
    def test_rank_metrics(self):
        result = evaluate_rag([trace()], ks=[1, 2, 3, 5])['records'][0]['ranking']
        self.assertEqual(result['1']['mrr'], 0)
        self.assertAlmostEqual(result['2']['mrr'], .5)
        self.assertAlmostEqual(result['3']['precision'], 2/3)
        self.assertAlmostEqual(result['5']['precision'], 2/5)
        self.assertAlmostEqual(result['3']['recall'], 2/3)
        self.assertAlmostEqual(result['3']['ndcg'],
                               (1/math.log2(3)+7/math.log2(4))/(7+1/math.log2(3)+1/math.log2(4)))
        self.assertEqual(result['3']['hit_rate'], 1)
        self.assertEqual(result['5']['judged_coverage'], 1)

    def test_missing_and_unjudged(self):
        rows = [trace(relevance=None), trace(id='q2', relevance={'gold':3}),
                trace(id='q3', relevance={'gold':0}, retrieved=[], context_ids=[])]
        result = evaluate_rag(rows, ks=[3])
        self.assertIsNone(result['records'][0]['ranking']['3']['precision'])
        self.assertEqual(result['records'][1]['ranking']['3']['judged_coverage'], 1/3)
        self.assertIsNone(result['records'][2]['ranking']['3']['recall'])
        self.assertEqual(result['records'][2]['ranking']['3']['precision'], 0)
        self.assertEqual(result['summary']['ranking']['3']['recall'], {'value': 1, 'n':1})

    def test_context_not_entire_retrieval(self):
        row = trace(context_ids=['weak'],
                    claims=[{'text':'Code is A','citations':['gold','weak','fabricated']}])
        r = evaluate_rag([row], scorer=ExactNLI())['records'][0]
        self.assertEqual(r['metrics']['groundedness_rate'], 0)
        self.assertEqual(r['metrics']['citation_validity'], 1/3)
        self.assertEqual(r['metrics']['citation_support_rate'], 0)
        self.assertEqual(r['metrics']['claim_with_supported_citation_rate'], 0)
        self.assertEqual(r['citation_details'][0]['citations'][0]['status'], 'invalid_context_id')

    def test_grounding_and_embedding(self):
        r = evaluate_rag([trace()], scorer=ExactNLI(), embedder=Embedder())['records'][0]
        self.assertEqual(r['metrics']['groundedness_rate'], 1)
        self.assertEqual(r['metrics']['citation_support_rate'], 1)
        self.assertEqual(r['metrics']['reference_cosine'], 1)
        self.assertEqual(r['grounding']['claims'][0]['best_entailment']['evidence'], 'Code is A')

    def test_missing_citation_annotation_vs_empty(self):
        claims = [{'text':'Code is A'}, {'text':'Other claim','citations':[]}]
        r = evaluate_rag([trace(claims=claims)], scorer=ExactNLI())['records'][0]
        self.assertIsNone(r['metrics']['citation_validity'])
        self.assertEqual(r['metrics']['citation_coverage'], 0)
        self.assertEqual(r['metrics']['claim_with_supported_citation_rate'], 0)
        r = evaluate_rag([trace(claims=None)])['records'][0]
        self.assertIsNone(r['metrics']['citation_coverage'])
        self.assertEqual(r['claim_source'], 'heuristic_sentences')

    def test_no_context(self):
        r = evaluate_rag([trace(context_ids=[])], scorer=ExactNLI())['records'][0]
        self.assertIsNone(r['metrics']['groundedness_rate'])
        self.assertEqual(r['grounding']['claims'][0]['status'], 'no_evidence')
        self.assertEqual(r['metrics']['citation_validity'], 0)
        self.assertEqual(r['metrics']['citation_support_rate'], 0)

    def test_abstention(self):
        result = evaluate_rag([trace(expected_abstain=True),
                               trace(id='q2', abstained=True, claims=[]),
                               trace(id='q3', expected_abstain=True, abstained=True, claims=[]),
                               trace(id='q4', expected_abstain=None, abstained=True)])
        self.assertEqual(result['summary']['answer']['abstention_correct'], {'value': 1/3, 'n':3})
        self.assertEqual(result['summary']['abstention']['missed_abstention'], 1)
        self.assertEqual(result['summary']['abstention']['excess_abstention'], 1)

    def test_validation(self):
        bad = [trace(context_ids=['fabricated']), trace(relevance={'gold': True}),
               trace(context_ids=['gold','gold']), trace(retrieved=[{'id':'a','text':'t'}]*2),
               trace(claims=[{'text':'A','citations':['gold','gold']}]),
               trace(abstained='false'), trace(answer=None), trace(claims='nonsense')]
        for r in bad:
            with self.subTest(r=r), self.assertRaises(ValueError):
                evaluate_rag([r])
        with self.assertRaises(ValueError):
            evaluate_rag([trace(), trace()])
        with self.assertRaises(ValueError):
            evaluate_rag([trace()], ks=[1, 1])
        with self.assertRaises(ValueError):
            evaluate_rag([trace()], scorer=ExactNLI(), max_pairs=1)

    def test_cli_offline(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/'trace.jsonl'
            p.write_text(json.dumps(trace()), encoding='utf-8')
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(main(['rag-evaluate', str(p), '--k','1','3']), 0)
            report = json.loads(out.getvalue())
            self.assertEqual(report['format'], 'rag-v1')
            self.assertEqual(report['summary']['queries'], 1)
            self.assertEqual(report['summary']['answer']['groundedness_rate'], {'value': None, 'n':0})


if __name__ == '__main__':
    unittest.main()
