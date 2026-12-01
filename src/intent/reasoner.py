# src/intent/reasoner.py
"""Rule-based intent reasoning: recognized signs + scene + short-term memory -> intent."""

import logging
import time
import traceback

from src.intent import templates
from src.intent.config import load_intent_config, validate_intent_settings
from src.intent.knowledge import HELP_SIGN, INTENTS, MEDICAL_ROLES, PATTERNS, SIGNS, UNCLEAR
from src.intent.memory import ConversationMemory

log = logging.getLogger(__name__)

EMERGENCY = "EMERGENCY_HELP"
GENERAL_HELP = "GENERAL_HELP"
ANSWER_YES_NO = "ANSWER_YES_NO"
ASK_INFORMATION = "ASK_INFORMATION"
MEDICAL_INTENTS = {"MEDICAL_COMPLAINT", "MEDICAL_CARE_REQUEST"}
UNCLEAR_QUESTION = "Could you please sign that again?"
URGENCY_RANK = {"critical": 0, "high": 1, "normal": 2, "low": 3, "none": 4}
EPSILON = 1e-9   # scores at or below this count as zero (float rounding)


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


# True if every entry in `needs` is satisfied by a DIFFERENT word. Word order is ignored.
def _matches(needs, tag_sets, used=frozenset()):
    if not needs:
        return True
    need, rest = needs[0], needs[1:]
    for index, tags in enumerate(tag_sets):
        if index not in used and tags & need:
            if _matches(rest, tag_sets, used | {index}):
                return True
    return False


# [(score, intent)] highest first. Ties go to the more urgent intent, then to the name.
def _ranked(scores):
    pairs = [(round(score, 6), intent) for intent, score in scores.items() if score > EPSILON]
    pairs.sort(key=lambda pair: (-pair[0], URGENCY_RANK[INTENTS[pair[1]]["urgency"]], pair[1]))
    return pairs


# Reads the scene part of the friend's fused dict, tolerating missing fields.
def _read_scene(fused):
    context = fused.get("context") if isinstance(fused, dict) else None
    context = context if isinstance(context, dict) else {}

    domain = context.get("domain")
    objects = context.get("object_domains")      # optional: not in her output yet
    if isinstance(objects, dict):
        objects = list(objects)
    if not isinstance(objects, (list, tuple, set)):
        objects = []

    return {
        "domain": domain,
        "reliable": bool(context.get("reliable")) and domain is not None,
        "objects": {item for item in objects if isinstance(item, str)},
    }


class IntentReasoner:
    # config: a dict with an "intent" section (our YAML, or the shared config.yaml).
    def __init__(self, config, memory=None, clock=time.monotonic):
        self.settings = config["intent"]
        validate_intent_settings(self.settings)
        self.clock = clock
        self.memory = (memory if memory is not None
                       else ConversationMemory(self.settings["memory"], clock))

    # Forget the conversation (call this when the user presses Space).
    def reset(self):
        self.memory.reset()

    # Main entry point. Never raises unless strict=True (used by tests to surface bugs).
    def reason(self, fused, now=None, strict=False):
        now = self.clock() if now is None else now
        try:
            return self._reason(fused, now)
        except Exception as error:
            if strict:
                raise
            log.error("intent reasoning failed:\n%s", traceback.format_exc())
            return self._result(UNCLEAR, 0.0, [], UNCLEAR_QUESTION, None, (), None,
                                None, None, {}, [f"internal error: {error!r}"])

    def _reason(self, fused, now):
        reasons = []
        words = self._clean_words(fused, reasons)              # Stage A
        if not words:
            reasons.append("no usable words")
            return self._unclear(reasons, {}, words)

        scene = _read_scene(fused)
        gesture = fused.get("gesture")
        level = gesture.get("level") if isinstance(gesture, dict) else None

        scores = self._vote(words, reasons)                    # Stages B and C
        self._apply_help_rules(words, scene, scores, now, reasons)   # Stage D (Help)
        self._apply_context(scene, scores, level, now, reasons)      # Stage D (context)
        return self._decide(words, scene, scores, now, reasons)      # Stages E and F

    # ── Stage A: clean the input ─────────────────────────────
    def _clean_words(self, fused, reasons):
        gesture = fused.get("gesture") if isinstance(fused, dict) else None
        entries = gesture.get("words") if isinstance(gesture, dict) else None
        if not isinstance(entries, list):
            return []

        kept = {}
        for entry in entries:
            if not isinstance(entry, dict):
                reasons.append("ignored a malformed word entry")
                continue

            name, confidence = entry.get("word"), entry.get("confidence")
            if not isinstance(name, str) or name not in SIGNS:
                log.warning("intent: ignoring unknown word %r", name)
                reasons.append(f"ignored unknown word {name!r}")
                continue
            if not _is_number(confidence):
                log.warning("intent: ignoring %r, bad confidence %r", name, confidence)
                reasons.append(f"ignored {name}: confidence is not a number")
                continue

            confidence = min(max(float(confidence), 0.0), 1.0)
            if name in kept:                                   # R5: a repeat is not new evidence
                kept[name]["conf"] = max(kept[name]["conf"], confidence)
                reasons.append(f"{name} repeated: counted once")
                continue

            info = SIGNS[name]
            kept[name] = {"word": name, "conf": confidence, "info": info,
                          "tags": {info["role"], name},
                          "alternatives": entry.get("alternatives") or []}
        return list(kept.values())

    # ── Stages B and C: weigh each word, let words and patterns vote ──
    def _vote(self, words, reasons):
        base = self.settings["strength_base"]
        scores = {intent: 0.0 for intent in INTENTS if intent != UNCLEAR}

        for word in words:
            info = word["info"]
            weight = base[info["strength"]] * word["conf"]
            for intent in info["votes"]:
                scores[intent] += weight
                reasons.append(f"{word['word']} ({info['strength']}, conf {word['conf']:.2f}) "
                               f"votes {intent} +{weight:.2f}")

        tag_sets = [word["tags"] for word in words]
        for pattern in PATTERNS:
            if _matches(pattern["needs"], tag_sets):
                bonus = self.settings["pattern_bonus"][pattern["name"]]
                scores[pattern["intent"]] += bonus
                reasons.append(f"pattern {pattern['name']} matched: {pattern['intent']} +{bonus:.2f}")
        return scores

    # ── Stage D, part 1: the Help rules (H2, H3, H4) ─────────
    def _apply_help_rules(self, words, scene, scores, now, reasons):
        help_word = next((w for w in words if w["word"] == HELP_SIGN), None)
        if help_word is None:
            return

        classroom = scene["reliable"] and scene["domain"] == "education"
        has_medical = any(w["info"]["role"] in MEDICAL_ROLES for w in words)
        recent_medical = self.memory.has_recent_domain({"medical", "emergency"}, now)

        blockers = []
        if not classroom:
            blockers.append("scene is not a reliable classroom")
        if has_medical:
            blockers.append("a medical or emergency word is present")
        if recent_medical:
            blockers.append("a recent medical or emergency sentence is in memory")

        if blockers:
            reasons.append("Help stays an emergency: " + "; ".join(blockers))
            return

        # H3: move Help's own vote from EMERGENCY_HELP to GENERAL_HELP.
        moved = self.settings["strength_base"][help_word["info"]["strength"]] * help_word["conf"]
        scores[EMERGENCY] -= moved
        if scores[EMERGENCY] < EPSILON:
            scores[EMERGENCY] = 0.0
        scores[GENERAL_HELP] += moved
        reasons.append(f"Help in a reliable classroom with no medical evidence -> {GENERAL_HELP} +{moved:.2f}")

    # ── Stage D, part 2: scene, object and memory nudges ─────
    def _apply_context(self, scene, scores, level, now, reasons):
        settings, limits = self.settings["context"], self.settings["thresholds"]
        ranked = _ranked(scores)
        if not ranked:
            return

        top = ranked[0][0]
        gap = top - ranked[1][0] if len(ranked) > 1 else float("inf")

        why = []
        if level != "high":
            why.append(f"gesture level is {level!r}")
        if gap < settings["close_gap"]:
            why.append("the top two intents are close")
        if top < limits["confirm_confidence"]:
            why.append(f"the best score {top:.2f} is weak")
        if not why:
            reasons.append("context not needed: result is already confident and clear")
            return

        for intent in list(scores):
            domains = INTENTS[intent]["domains"]
            if scores[intent] <= EPSILON or not domains:        # cannot create a vote from nothing
                continue

            nudge, parts = 0.0, []
            if scene["reliable"] and scene["domain"] in domains:
                nudge += settings["scene_nudge"]
                parts.append(f"scene '{scene['domain']}' +{settings['scene_nudge']:.2f}")
            if scene["reliable"] and scene["objects"] & domains:
                nudge += settings["object_nudge"]
                parts.append(f"objects +{settings['object_nudge']:.2f}")
            memory_weight = self.memory.domain_weight(domains, now)
            if memory_weight > 0:
                added = settings["memory_nudge"] * memory_weight
                nudge += added
                parts.append(f"memory +{added:.2f}")

            if nudge > 0:
                scores[intent] += nudge
                reasons.append(f"context lifts {intent} +{nudge:.2f} ({', '.join(parts)}); allowed because "
                               + " and ".join(why))

    # ── Stages E and F: decide and package ───────────────────
    def _decide(self, words, scene, scores, now, reasons):
        limits = self.settings["thresholds"]
        ranked = _ranked(scores)
        if not ranked:
            reasons.append("no intent received any evidence")
            return self._unclear(reasons, scores, words)

        top_score, top = ranked[0]
        runner = ranked[1] if len(ranked) > 1 else None

        if top == EMERGENCY:
            floor = limits["min_score_emergency"]
        elif top in MEDICAL_INTENTS:
            floor = limits["min_score_medical"]
        else:
            floor = limits["min_score"]
        if top_score < floor:
            reasons.append(f"best candidate {top} scored {top_score:.2f}, below the {floor:.2f} bar -> UNCLEAR")
            return self._unclear(reasons, scores, words)

        confidence = min(1.0, top_score)
        gap = top_score - runner[0] if runner else float("inf")
        confirm = self._confirm_reasons(words, scene, top, confidence, gap, runner)

        # Yes/No only means something as a reply, so link it to the question before it.
        answer, in_reply_to = None, None
        if top == ANSWER_YES_NO:
            signed = {w["word"] for w in words}
            if "Yes" in signed and "No" not in signed:
                answer = "yes"
            elif "No" in signed and "Yes" not in signed:
                answer = "no"
            else:
                confirm.append("both Yes and No were signed")
            in_reply_to = self._link_reply(now, reasons)

        slots = self._slots(words)
        names = [w["word"] for w in words]
        question = templates.build_question(top, slots, names) if confirm else None
        sentence = templates.build_sentence(top, slots, names)

        # Remember this sentence. Help is left out of the domains so a classroom GENERAL_HELP
        # is not mistaken for a recent emergency.
        domains = set(INTENTS[top]["domains"]) | {
            w["info"]["domain"] for w in words
            if w["info"]["domain"] != "general" and w["word"] != HELP_SIGN}
        self.memory.add({"words": names, "intent": top, "slots": slots,
                         "domains": sorted(domains), "confirmation_question": question,
                         "answered": False}, now)

        reasons.append(f"decided {top} with score {top_score:.2f}")
        if confirm:
            reasons.append("needs confirmation: " + "; ".join(confirm))

        return self._result(top, confidence, confirm, question, sentence, words, runner,
                            in_reply_to, answer, scores, reasons)

    # Why (if at all) we should ask the person before acting. Empty list = no need to ask.
    def _confirm_reasons(self, words, scene, top, confidence, gap, runner):
        limits = self.settings["thresholds"]
        confirm = []

        has_help = any(w["word"] == HELP_SIGN for w in words)
        other_evidence = any(w["word"] != HELP_SIGN and w["info"]["strength"] != "-" for w in words)
        medical_word = any(w["info"]["role"] in MEDICAL_ROLES for w in words)
        if has_help and not other_evidence:
            confirm.append("Help with no other evidence (H1)")
        elif has_help and top == EMERGENCY and not medical_word:
            confirm.append("Help without any medical or emergency word (H5)")

        if confidence < limits["confirm_confidence"]:
            confirm.append(f"confidence {confidence:.2f} is below {limits['confirm_confidence']:.2f}")
        if gap < limits["confirm_gap"]:
            confirm.append(f"the top two intents are close ({top} vs {runner[1]})")

        if top == EMERGENCY:
            if confidence < limits["confirm_emergency_confidence"]:
                confirm.append(f"emergency confidence {confidence:.2f} is below "
                               f"{limits['confirm_emergency_confidence']:.2f}")
            fits = scene["domain"] in INTENTS[EMERGENCY]["domains"]
            # "general" and "information" scenes are neutral: they tell us nothing either way.
            if scene["reliable"] and scene["domain"] not in ("general", "information") and not fits:
                confirm.append(f"emergency in a '{scene['domain']}' scene does not fit the context (D8)")
        return confirm

    # The newest unanswered question or confirmation request, marked as answered if found.
    def _link_reply(self, now, reasons):
        found = self.memory.latest(
            lambda r: not r.get("answered") and
            (r["intent"] == ASK_INFORMATION or r.get("confirmation_question")), now=now)
        if found is None:
            reasons.append("no earlier question to link this Yes/No to")
            return None

        record, _ = found
        record["answered"] = True
        kind = "confirmation" if record.get("confirmation_question") else "question"
        reasons.append(f"Yes/No linked to the earlier {kind} ({record['intent']})")
        return {"kind": kind, "intent": record["intent"], "words": record["words"],
                "question": record.get("confirmation_question")}

    @staticmethod
    def _slots(words):
        slots = {}
        for word in words:
            slot = word["info"]["slot"]
            if slot:
                slots.setdefault(slot, []).append(word["word"])
        return slots

    def _unclear(self, reasons, scores, words):
        return self._result(UNCLEAR, 0.0, [], UNCLEAR_QUESTION, None, words, None,
                            None, None, scores, reasons)

    @staticmethod
    def _result(intent, confidence, confirm, question, sentence, words, runner,
                in_reply_to, answer, scores, reasons):
        return {
            "intent": intent,
            "urgency": INTENTS[intent]["urgency"],
            "confidence": round(confidence, 2),
            "needs_confirmation": intent == UNCLEAR or bool(confirm),
            "confirmation_question": question,
            "sentence": sentence,
            "slots": IntentReasoner._slots(words) if words else {},
            "words": [w["word"] for w in words] if words else [],
            "runner_up": {"intent": runner[1], "score": round(runner[0], 2)} if runner else None,
            "alternatives": {w["word"]: w["alternatives"] for w in words},
            "in_reply_to": in_reply_to,
            "answer": answer,
            "scores": {i: round(s, 2) for i, s in scores.items() if s > EPSILON},
            "reason": reasons,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }


# ── Demo ─────────────────────────────────────────────────────
# Builds the same shape as the friend's fusion output (only the fields we read).
def _fused(words, domain=None, reliable=False):
    low = min((c for _, c in words), default=0.0)
    level = "high" if low >= 0.80 else "medium" if low >= 0.60 else "low"
    return {"gesture": {"words": [{"word": w, "confidence": c, "alternatives": []} for w, c in words],
                        "level": level},
            "context": {"domain": domain, "reliable": reliable}}


def _show(label, result):
    print(f"\n{label}")
    print(f"  -> {result['intent']}  confidence {result['confidence']:.2f}  "
          f"confirm: {result['needs_confirmation']}")
    if result["sentence"]:
        print(f"  sentence: {result['sentence']}")
    if result["confirmation_question"]:
        print(f"  asks: {result['confirmation_question']}")
    if result["in_reply_to"]:
        print(f"  in reply to: {result['in_reply_to']}")
    for line in result["reason"]:
        print(f"     . {line}")


def _demo():
    reasoner = IntentReasoner(load_intent_config())

    single = [
        ("1. I + Fever, hospital", [("I or Me", 0.90), ("Fever", 0.85)], "medical", True),
        ("2. Help alone, unknown scene", [("Help", 0.95)], None, False),
        ("3. Help + Book, classroom", [("Help", 0.92), ("Book", 0.88)], "education", True),
        ("4. Ambulance, classroom", [("Ambulance", 0.97)], "education", True),
        ("5. Doctor alone, hospital", [("Doctor", 0.90)], "medical", True),
        ("6. Home alone, general scene", [("Home", 0.96)], "general", True),
        ("7. Where + Hospital", [("Where", 0.90), ("Hospital", 0.85)], None, False),
        ("8. Fever + an unknown word", [("Fever", 0.90), ("Banana", 0.90)], None, False),
        ("9. Empty input", [], None, False),
    ]
    for label, words, domain, reliable in single:
        reasoner.reset()
        _show(label, reasoner.reason(_fused(words, domain, reliable), now=0.0, strict=True))

    # Memory: a recent Fever stops Help in a classroom from becoming GENERAL_HELP.
    reasoner.reset()
    _show("10a. Fever, classroom (t=0)",
          reasoner.reason(_fused([("Fever", 0.90)], "education", True), now=0.0, strict=True))
    _show("10b. Help, classroom (t=10)",
          reasoner.reason(_fused([("Help", 0.90)], "education", True), now=10.0, strict=True))

    # Memory: Yes answers the confirmation question asked just before.
    reasoner.reset()
    _show("11a. Help alone, unknown scene (t=0)",
          reasoner.reason(_fused([("Help", 0.95)]), now=0.0, strict=True))
    _show("11b. Yes (t=5)",
          reasoner.reason(_fused([("Yes", 0.90)]), now=5.0, strict=True))


if __name__ == "__main__":
    _demo()