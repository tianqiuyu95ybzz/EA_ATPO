"""One-step question ranking from an immutable public metadata catalog."""
from dataclasses import dataclass
import hashlib
import json
from types import MappingProxyType


@dataclass(frozen=True)
class Decision:
    target: str | None
    candidate_count: int
    related_count: int
    score: int


class MembershipBalance:
    """Maximize a balanced split of metadata membership across public candidates."""

    def __init__(self, evidence, conditions, eligible, seed):
        self.eligible = frozenset(eligible)
        self.seed = seed
        by_condition = {}
        for condition in conditions.values():
            aliases = set(condition.get("symptoms", {})) | set(condition.get("antecedents", {}))
            by_condition[condition["condition_name"]] = frozenset(evidence[key]["name"] for key in aliases)
        self.associations = MappingProxyType(by_condition)
        self.known_codes = frozenset(item["name"] for item in evidence.values())
        self.antecedents = frozenset(item["name"] for item in evidence.values() if item.get("is_antecedent"))
        if len(evidence) != 223 or len(by_condition) != 49 or not self.eligible <= self.known_codes:
            raise ValueError("unexpected public ontology version")
        # The full eligible space is furnished by BASD's schema and link maps, independent of any case row.

    def _tie(self, state, name):
        payload = json.dumps([self.seed, "membership_balance_v1", state, name],
                             sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()

    def select(self, observation):
        if set(observation) != {"observed_evidence"}:
            raise ValueError("question policy accepts the public projection only")
        known = observation["observed_evidence"]
        if not set(known) <= self.known_codes or not set(known.values()) <= {"present", "absent"}:
            raise ValueError("unknown public evidence code or value")
        # Metadata inclusion does not imply that evidence is always present for a condition.
        # A known negative therefore stays excluded from re-query, but does not rule out a condition.
        positives = {name for name, status in known.items() if status == "present"}
        candidates = [related for related in self.associations.values() if positives <= related]
        n = len(candidates)
        unseen = self.eligible - known.keys()
        if n < 2 or not unseen:
            return Decision(None, n, 0, 0)
        related_counts = {name: sum(name in related for related in candidates) for name in unseen}
        target = min(unseen, key=lambda name: (
            -related_counts[name] * (n - related_counts[name]), self._tie(observation, name), name))
        k = related_counts[target]
        score = k * (n - k)
        return Decision(target if score else None, n, k, score)
