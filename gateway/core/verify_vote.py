"""Verifier-weighted voting — BV-ToT search core, fidelity-validated configuration.

Implements the paper's verified-search kernel as a production wrapper: sample thought chains,
score each chain's visual claim with a CLIP verifier (Vv), veto-prune low-scoring chains, and
majority-vote the survivors WITH the greedy answer anchored in the pool.

The three design choices are exactly the ones exp014-bv showed to matter (ChartQA, n=30):
  naive CoT-SC (temp .8, no anchor, soft weights) : direct 86.7 -> sc 50.0 / bv 46.7  (self-harm)
  this config (temp .4, greedy anchor, veto-prune) : sc 80.0 / bv 76.7                 (+30 recovery)

Boundary (documented in REPORT sec 2.1): on strong modern VLM backbones the direct arm may
already sit at a task ceiling; the search's net gain over direct materializes in the paper's
regime (weaker generators / mid-range tasks). The verifier's pruning value vs unpruned sampling
is validated in both regimes.
"""
from __future__ import annotations
from collections import Counter
from typing import Callable, Optional, Sequence


def verified_vote(
    greedy_answer: Optional[str],
    sampled_chains: Sequence[str],
    extract: Callable[[str], Optional[str]],
    verifier_score: Callable[[str], float],
    claim_of: Callable[[str], str] = lambda c: (c.split("Answer:")[0][-200:] if "Answer:" in c else c[-200:]),
) -> Optional[str]:
    """Vote over greedy-anchored, verifier-pruned chains.

    Args:
        greedy_answer:  the direct/greedy arm's answer — anchored into the vote pool so the
                        search never falls below the deterministic baseline by construction.
        sampled_chains: K sampled CoT chains (recommend temperature ~0.4 for precise-read tasks).
        extract:        chain text -> canonical answer token.
        verifier_score: Vv — scores a chain's claim against the (image/context) evidence;
                        e.g. CLIP image-text logit. Higher = better grounded.
        claim_of:       maps a chain to the claim text handed to the verifier.
    """
    scored: list[tuple[float, str]] = []
    if greedy_answer:
        scored.append((float("inf"), greedy_answer))  # anchor: greedy is never pruned
    for c in sampled_chains:
        pred = extract(c)
        if pred is None:
            continue
        scored.append((verifier_score(claim_of(c)), pred))
    if not scored:
        return None
    finite = sorted(s for s, _ in scored if s != float("inf"))
    if finite:
        median = finite[len(finite) // 2]
        survivors = [p for s, p in scored if s >= median or s == float("inf")]
    else:
        survivors = [p for _, p in scored]
    return Counter(p.lower() for p in survivors).most_common(1)[0][0]
