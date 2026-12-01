# src/intent/memory.py
"""Short-term conversation memory: structured records that fade with age."""

import time
from collections import deque


class ConversationMemory:
    # settings = config["intent"]["memory"]. clock is injectable so tests can control time.
    def __init__(self, settings, clock=time.monotonic):
        self.full = float(settings["full_weight_seconds"])
        self.zero = float(settings["zero_weight_seconds"])
        self.recent_min = float(settings["recent_min_weight"])

        if not 0 <= self.full < self.zero:
            raise ValueError("memory: need 0 <= full_weight_seconds < zero_weight_seconds")

        self.clock = clock
        self._records = deque(maxlen=int(settings["max_records"]))

    def __len__(self):
        return len(self._records)

    # Forget everything (the Space key in the live app).
    def reset(self):
        self._records.clear()

    # Store one finished sentence. record: words, intent, slots, domains (a list of strings).
    def add(self, record, now=None):
        now = self.clock() if now is None else now
        self._records.append({**record, "time": now})

    # 1.0 while young, then a straight line down to 0.0. A negative age counts as young.
    def weight(self, age):
        if age <= self.full:
            return 1.0
        if age >= self.zero:
            return 0.0
        return 1.0 - (age - self.full) / (self.zero - self.full)

    # (record, weight) pairs still counting, oldest first.
    def active(self, now=None, min_weight=0.0):
        now = self.clock() if now is None else now
        pairs = []
        for record in self._records:
            weight = self.weight(now - record["time"])
            if weight > 0 and weight >= min_weight:
                pairs.append((record, weight))
        return pairs

    # The newest still-counting record that satisfies predicate, as (record, weight), or None.
    def latest(self, predicate, now=None, min_weight=0.0):
        for record, weight in reversed(self.active(now, min_weight)):
            if predicate(record):
                return record, weight
        return None

    # Strongest weight among records that share any of these domains (0.0 if none).
    def domain_weight(self, domains, now=None):
        wanted = set(domains)
        best = 0.0
        for record, weight in self.active(now):
            if wanted & set(record.get("domains", ())):
                best = max(best, weight)
        return best

    # True if a record with one of these domains is still "recent" (weight >= recent_min).
    def has_recent_domain(self, domains, now=None):
        return self.domain_weight(domains, now) >= self.recent_min


def _self_test():
    settings = {"full_weight_seconds": 60, "zero_weight_seconds": 300,
                "recent_min_weight": 0.30, "max_records": 5}
    failures = []

    def check(name, condition):
        print(f"{'PASS' if condition else 'FAIL'}  {name}")
        if not condition:
            failures.append(name)

    def close(a, b):
        return abs(a - b) < 1e-9

    memory = ConversationMemory(settings)

    check("weight: young is 1.0", memory.weight(0) == 1.0 and memory.weight(60) == 1.0)
    check("weight: halfway is 0.5", close(memory.weight(180), 0.5))
    check("weight: old is 0.0", memory.weight(300) == 0.0 and memory.weight(1000) == 0.0)
    check("weight: negative age counts as young", memory.weight(-5) == 1.0)

    check("empty memory has no active records", memory.active(now=0) == [])
    check("empty memory: domain weight is 0", memory.domain_weight(["medical"], now=0) == 0.0)

    memory.add({"words": ["I or Me", "Fever"], "intent": "MEDICAL_COMPLAINT",
                "slots": {}, "domains": ["medical"]}, now=0)

    check("record is active at t=30", len(memory.active(now=30)) == 1)
    check("domain weight is 0.5 at t=180", close(memory.domain_weight(["medical"], now=180), 0.5))
    check("other domains do not match", memory.domain_weight(["education"], now=30) == 0.0)
    check("recent at t=100", memory.has_recent_domain(["medical"], now=100))
    check("not recent at t=250", not memory.has_recent_domain(["medical"], now=250))
    check("record expires by t=400", memory.active(now=400) == [])
    check("expired record is still stored", len(memory) == 1)

    found = memory.latest(lambda r: r["intent"] == "MEDICAL_COMPLAINT", now=30)
    check("latest finds the matching record", found is not None and found[1] == 1.0)
    check("latest returns None when nothing matches",
          memory.latest(lambda r: r["intent"] == "GREETING", now=30) is None)

    for i in range(7):
        memory.add({"words": ["Namaste"], "intent": "GREETING", "slots": {}, "domains": []}, now=10 + i)
    check("max_records keeps only the newest 5", len(memory) == 5)

    memory.reset()
    check("reset empties memory", len(memory) == 0)

    try:
        ConversationMemory({**settings, "zero_weight_seconds": 30})
        check("bad settings are rejected", False)
    except ValueError:
        check("bad settings are rejected", True)

    print()
    if failures:
        print(f"{len(failures)} check(s) failed.")
    else:
        print("All memory checks passed.")


if __name__ == "__main__":
    _self_test()