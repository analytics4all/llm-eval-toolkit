"""Offline RAG evaluation of ranked retrieval and actual generation context.

Relevance judgments, context IDs, citations and abstention labels come from the
caller. Unjudged documents and missing annotations are explicitly distinguished.
"""
from collections.abc import Mapping
from math import fsum, log2
from .groundedness import evaluate_groundedness
from .semantic import evaluate_similarity, split_units


RANK_METRICS = ('precision', 'recall', 'mrr', 'ndcg', 'hit_rate', 'judged_coverage')
ANSWER_METRICS = ('context_relevant_rate', 'context_judged_coverage',
                  'citation_validity', 'citation_coverage', 'citation_support_rate',
                  'claim_with_supported_citation_rate', 'groundedness_rate',
                  'contradiction_rate', 'reference_cosine', 'abstention_correct')


def _string(value, field, *, empty=False):
    if not isinstance(value, str) or (not empty and not value.strip()):
        raise ValueError(f'{field} must be a {"" if empty else "nonempty "}string')
    return value


def _ids(value, field):
    if not isinstance(value, list):
        raise ValueError(f'{field} must be a list of IDs')
    ids = [_string(v, field) for v in value]
    if len(set(ids)) != len(ids):
        raise ValueError(f'{field} contains duplicate IDs')
    return ids


def _mean(values):
    values = [x for x in values if x is not None]
    return {'value': fsum(values)/len(values) if values else None, 'n': len(values)}


def _validated_ks(ks):
    ks = list(ks)
    if not ks or any(type(k) is not int or not 1 <= k <= 10000 for k in ks):
        raise ValueError('k values must be integers from 1 to 10000')
    if len(set(ks)) != len(ks):
        raise ValueError('Duplicate k values')
    return sorted(ks)


def _qrels(raw):
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError('relevance must map document IDs to integer grades 0–3')
    for ident, grade in raw.items():
        _string(ident, 'relevance ID')
        if type(grade) is not int or not 0 <= grade <= 3:
            raise ValueError('Relevance grades must be integers from 0 to 3')
    return dict(raw)


def _rank(ids, qrels, k):
    out = dict.fromkeys(RANK_METRICS)
    if qrels is None or not qrels:
        return out
    retrieved = ids[:k]
    grades = [qrels.get(i, 0) for i in retrieved]
    positives = sum(g > 0 for g in qrels.values())
    hits = sum(g > 0 for g in grades)
    def dcg(values):
        return fsum((2**g-1)/log2(i+2) for i, g in enumerate(values))
    ideal = dcg(sorted(qrels.values(), reverse=True)[:k])
    out.update(precision=hits/k,
               recall=hits/positives if positives else None,
               mrr=next((1/i for i, g in enumerate(grades, 1) if g > 0), 0.0) if positives else None,
               ndcg=dcg(grades)/ideal if ideal else None,
               hit_rate=float(hits > 0) if positives else None,
               judged_coverage=sum(i in qrels for i in retrieved)/len(retrieved) if retrieved else None)
    return out


def evaluate_rag(records, *, ks=(1, 3, 5), scorer=None, embedder=None,
                 nli_threshold=.8, similarity_threshold=.75, max_pairs=10_000):
    """Return per-query and macro scores, with metric-specific sample sizes.

    IDs are exact, and all context IDs must refer to the retrieved chunks.
    Retrieval uses 0–3 graded qrels, with absent judgments treated as grade 0
    for ranking only. Missing or empty qrels are unscored. Precision divides by
    k, not returned count. Answer scoring is independent of retrieval cutoffs.
    """
    ks = _validated_ks(ks)
    if type(max_pairs) is not int or max_pairs < 1:
        raise ValueError('max_pairs must be a positive integer')
    if not .5 < nli_threshold <= 1 or not -1 <= similarity_threshold <= 1:
        raise ValueError('Invalid NLI or similarity threshold')
    seen, rows = set(), []
    for record in records:
        if not isinstance(record, Mapping):
            raise ValueError('Each trace must be a JSON object')
        ident = _string(record.get('id'), 'id')
        if ident in seen:
            raise ValueError(f'Duplicate trace ID: {ident}')
        seen.add(ident)
        query = _string(record.get('query'), 'query')
        retrieved = record.get('retrieved')
        if not isinstance(retrieved, list):
            raise ValueError('retrieved must be an ordered list of chunks')
        chunks = {}
        for chunk in retrieved:
            if not isinstance(chunk, Mapping):
                raise ValueError('Each retrieved chunk must be an object')
            key = _string(chunk.get('id'), 'chunk ID')
            if key in chunks:
                raise ValueError(f'Duplicate retrieved chunk ID: {key}')
            chunks[key] = _string(chunk.get('text'), 'chunk text')
        context = _ids(record.get('context_ids'), 'context_ids')
        if any(i not in chunks for i in context):
            raise ValueError('context_ids must be a subset of retrieved IDs')
        qrels = _qrels(record.get('relevance'))
        metrics = dict.fromkeys(ANSWER_METRICS)
        if qrels and context:
            judged = [i for i in context if i in qrels]
            metrics['context_judged_coverage'] = len(judged)/len(context)
            if judged:
                metrics['context_relevant_rate'] = sum(qrels[i] > 0 for i in judged)/len(judged)
        answer = record.get('answer')
        if answer is not None:
            _string(answer, 'answer', empty=True)
        reference = record.get('reference')
        if reference is not None:
            _string(reference, 'reference')
        expected, observed = record.get('expected_abstain'), record.get('abstained')
        for name, value in [('expected_abstain', expected), ('abstained', observed)]:
            if value is not None and type(value) is not bool:
                raise ValueError(f'{name} must be a boolean when supplied')
        if expected is not None and observed is not None:
            metrics['abstention_correct'] = float(expected == observed)
        raw_claims = record.get('claims')
        claims = []
        if raw_claims is not None:
            if not isinstance(raw_claims, list):
                raise ValueError('claims must be a list of annotated claim objects')
            if answer is None:
                raise ValueError('claims require an answer')
            for claim in raw_claims:
                if not isinstance(claim, Mapping):
                    raise ValueError('Each claim must be an object')
                citations = None if 'citations' not in claim else _ids(claim['citations'], 'citations')
                claims.append({'text': _string(claim.get('text'), 'claim text'), 'citations': citations})
        elif answer is not None and observed is not True:
            claims = [{'text': s, 'citations': None} for s in split_units(answer)]
        claim_source = 'annotated' if raw_claims is not None else 'heuristic_sentences'
        annotated = [c for c in claims if c['citations'] is not None]
        all_cites = [(c, i) for c in annotated for i in c['citations']]
        context_set = set(context)
        valid_count = sum(i in context_set for _, i in all_cites)
        if annotated:
            metrics['citation_coverage'] = sum(bool(c['citations']) for c in annotated)/len(annotated)
        if all_cites:
            metrics['citation_validity'] = valid_count/len(all_cites)
        citation_details = []
        supported_count = 0
        supported_claims = 0
        grounding = similarity = None
        if scorer is not None:
            if len(context)*len(claims) + valid_count > max_pairs:
                raise ValueError(f'{ident}: combined NLI comparisons exceed max_pairs={max_pairs}')
            if claims:
                grounding = evaluate_groundedness([chunks[i] for i in context],
                                                  [c['text'] for c in claims], scorer,
                                                  threshold=nli_threshold, max_pairs=max_pairs)
                for key in ('groundedness_rate', 'contradiction_rate'):
                    metrics[key] = grounding[key]
        for n, claim in enumerate(claims, 1):
            if claim['citations'] is None:
                continue
            citations = []
            for cite in claim['citations']:
                valid = cite in context_set
                status = 'invalid_context_id' if not valid else 'not_scored'
                if valid and scorer is not None:
                    status = evaluate_groundedness([chunks[cite]], [claim['text']], scorer,
                                                   threshold=nli_threshold)['claims'][0]['status']
                    supported_count += status == 'supported'
                citations.append({'id': cite, 'valid': valid, 'status': status})
            supported_claims += any(c['status'] == 'supported' for c in citations)
            citation_details.append({'claim_index': n, 'claim': claim['text'], 'citations': citations})
        if scorer is not None:
            # Invalid citations count as failures; not just valid citations.
            if all_cites:
                metrics['citation_support_rate'] = supported_count/len(all_cites)
            if annotated:
                metrics['claim_with_supported_citation_rate'] = supported_claims/len(annotated)
        if embedder is not None and answer is not None and reference is not None:
            similarity = evaluate_similarity(split_units(reference), split_units(answer), embedder,
                                             match_threshold=similarity_threshold, max_pairs=max_pairs)
            metrics['reference_cosine'] = similarity['mean_pooled_cosine']
        rows.append({'id': ident, 'query': query, 'retrieved': retrieved, 'context_ids': context,
                     'relevance': qrels, 'ranking': {str(k): _rank(list(chunks), qrels, k) for k in ks},
                     'answer': answer, 'reference': reference, 'expected_abstain': expected, 'abstained': observed,
                     'claims': claims, 'claim_source': claim_source, 'citation_details': citation_details,
                     'grounding': grounding, 'similarity': similarity, 'metrics': metrics})
    if not rows:
        raise ValueError('No RAG traces provided')
    summary = {'queries': len(rows), 'ranking': {str(k): {
        m: _mean([r['ranking'][str(k)][m] for r in rows]) for m in RANK_METRICS} for k in ks},
        'answer': {m: _mean([r['metrics'][m] for r in rows]) for m in ANSWER_METRICS},
        'abstention': {'expected': sum(r['expected_abstain'] is True for r in rows),
                       'expected_answer': sum(r['expected_abstain'] is False for r in rows),
                       'missed_abstention': sum(r['expected_abstain'] is True and r['abstained'] is False for r in rows),
                       'excess_abstention': sum(r['expected_abstain'] is False and r['abstained'] is True for r in rows)}}
    return {'format': 'rag-v1', 'settings': {'k': ks, 'nli_enabled': scorer is not None,
            'similarity_enabled': embedder is not None, 'nli_threshold': nli_threshold,
            'similarity_threshold': similarity_threshold, 'max_pairs': max_pairs}, 'summary': summary, 'records': rows}
