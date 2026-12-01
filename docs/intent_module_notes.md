# Intent Reasoning Module - Project Notes
Last updated: 2026-11-29

Written for teammates who did not build this module. Read section 0 for the short version,
sections 1 to 7 to understand what it is, and sections 8 to 14 to understand exactly how it decides.

## Contents
0. Short version
1. Purpose and scope
2. Where it sits in the pipeline
3. Build status
4. Project files
5. Glossary
6. Input contract (what we read from fusion)
7. Output contract (what we give the response module)
8. How the module decides, step by step
9. The numbers (settings reference)
10. Knowledge tables: intents, slots, signs, patterns
11. Safety behaviour at a glance
12. Worked examples
13. Sign sweep results
14. Test set
15. Connecting it to main.py
16. Decision log
17. Design decisions from the sign sweep (all closed)
18. Open questions for the teammate
19. Known limits
20. How to change things safely
21. Troubleshooting
22. Results log
23. Hand-over checklist

---

## 0. Short version
- **What it does:** takes the sign words your gesture model recognised (with confidence) and the scene
  your CLIP step detected, and decides what the person means: an intent (for example MEDICAL_COMPLAINT),
  an English sentence ("I have a fever."), how sure it is, and whether to ask the person to confirm.
- **How it works:** plain, readable rules. No training and no dataset. Every sign, intent, pattern and number
  is written in one place and can be changed without touching the logic.
- **Safety stance:** it always returns a result and never crashes. When unsure it asks a short question
  instead of guessing. Emergencies are easy to activate and hard to act on silently. Medical signs also
  get a lower bar, so a shaky medical word leads to a question and not to "sign again".
- **Status:** finished and tested (61 of 61 test cases pass). It connects to `src/main.py` with 8 small edits.
  It has not yet been run live with the camera.
- **Still open:** 5 questions for the teammate (section 18). No design decision is waiting for the owner.
- **Dependencies:** Python 3 and PyYAML. It does not need torch, OpenCV, MediaPipe or CLIP.

---

## 1. Purpose and scope
Signs come out of the recognizer as bare words with no grammar, for example ["I or Me", "Fever"] or
["Doctor", "Come", "Here"]. A person means "I have a fever" or "Please ask a doctor to come here".
This module turns the words into a meaning, using the scene and the recent conversation as extra evidence.

**It does:**
- score the possible meanings from the words, their confidence and their combinations
- use the scene and the last few minutes of conversation to rescue weak evidence
- decide whether to proceed or ask for confirmation
- build an English sentence and a confirmation question
- explain every decision in a list of short reasons

**It does not:**
- recognise signs or detect scenes (that is the gesture and CLIP steps)
- translate to Nepali, generate replies, or speak (that is the response module)
- act on its own result (it only reports; the response module decides what to show or say)
- learn from data (the rules are hand-written)

---

## 2. Where it sits in the pipeline

```text
camera -> MediaPipe landmarks -> SignSegmenter -> SignPredictor -> accept_prediction -> SentenceManager
                                                                                          |
camera -> CLIP scene detection (+ objects) ----------------------------------------> TaskFusion
                                                                                          |
                                                                     fusion dict (also saved to fusion_output.json)
                                                                                          |
                                                                          [ INTENT REASONING (this module) ]
                                                                                          |
                                                              result dict -> response module (T5, translation, speech)
```

A sentence ends after a 1.2 second pause with no hand motion. Fusion runs once per sentence, and this module
runs once right after fusion, so it is called once per sentence and not once per frame.

---

## 3. Build status

| Part | Files | Status |
|------|-------|--------|
| 1 Knowledge tables | src/intent/knowledge.py | done, self-check passes |
| 2 Settings and memory | configs/intent.yaml, src/intent/config.py, src/intent/memory.py | done, checks pass |
| 3 Reasoner and templates | src/intent/reasoner.py, src/intent/templates.py | done, demo and template self-test pass |
| 4 Tests | tests/intent_cases.json, tests/run_intent_tests.py | done, 61 / 61 pass |
| 4b Extra tools | tests/run_fusion_file.py, tests/sweep_signs.py | done, run and checked |
| 5 Hookup | 8 edits to src/main.py (section 15) | applied, compiles (py_compile); live run pending |
| 6 Sweep follow-ups | min_score_medical (D30) and the words output field (D31) | done, tests updated |

Live run needs things this repo does not ship: a camera, the model checkpoint
`models/gesture_transformer/best/best_model4.pth`, and CLIP. The teammate who owns those runs it.

---

## 4. Project files

We only added files and made small edits to `src/main.py`. We did not change any other file of the teammate.
The backup of the original is `src/main_backup.py`.

| File | What it is |
|------|-----------|
| src/intent/knowledge.py | The 12 intents, 9 slots, all 52 signs and the 10 combination patterns. It also holds a self-check that compares the sign table with class_mapping.json and with the teammate's task_domains.py. |
| src/intent/config.py | Loads configs/intent.yaml and validates every number (ranges and relations) before anything uses it. |
| src/intent/memory.py | Short-term conversation memory with records that fade with age. Has its own self-test. |
| src/intent/templates.py | Builds the English sentence and the confirmation question. Has its own self-test. |
| src/intent/reasoner.py | The decision logic (stages A to F) and a 13-case demo. |
| src/intent/__init__.py | Empty (ships with the repo). |
| configs/intent.yaml | Every weight and threshold, with comments. |
| tests/intent_cases.json | The 61 hand-written test cases. |
| tests/run_intent_tests.py | Runs all cases and prints failures with the scores and reasons. |
| tests/run_fusion_file.py | Runs the reasoner on a real fusion_output.json file (no camera needed). |
| tests/sample_fever.json | A small sample input for the file runner. |
| tests/sweep_signs.py and tests/sweep_results.csv | Runs every sign alone in every scene and saves the table. |
| docs/intent_module_notes.md | This file. |

**Commands** (always from the project root, the folder that contains src and configs):

```text
python -m src.intent.knowledge       sign table vs class_mapping.json and the teammate's task_domains.py
python -m src.intent.config          settings file is valid
python -m src.intent.memory          memory self-test (18 checks)
python -m src.intent.templates       sentence and question self-test
python -m src.intent.reasoner        13-case demo with reasons
python tests\run_intent_tests.py     all 61 test cases (add --all to list the passing ones too)
python tests\run_fusion_file.py      run on data\context\fusion_output.json (or give another path)
python tests\sweep_signs.py          every sign alone in every scene, saves tests\sweep_results.csv
```

Run them with `python -m ...` from a terminal in the project root. Do not use the VS Code run button: the
files import each other as `src.intent...`, which only works from the project root.

---

## 5. Glossary

| Term | Meaning |
|------|---------|
| Sign, word, gloss | One recognised sign written as a word, such as "Fever". The gloss is the list of words in one sentence. |
| Confidence | How sure the gesture model is about a word, 0.0 to 1.0. The model is not calibrated, so 0.85 does not mean 85 percent likely. |
| Level | The teammate's label for confidence: high at 0.80 or more, medium at 0.60 or more, otherwise low. The sentence level is the weakest word's level. |
| Scene | The environment CLIP detects: hospital/clinic, classroom/library, home, street/outdoor, office/public place. |
| Domain | A topic tag. Signs and scenes both carry one: medical, emergency, education, information or general. |
| Reliable scene | The scene's domain is known and its confidence is at least 0.50 (computed by fusion). |
| Neutral scene | A scene whose domain is general or information. It gives no support to or against an emergency. |
| Intent | The goal behind the sentence, one of 12 fixed values (section 10). |
| Slot | A detail that fills in an intent: who, symptom, care, action, when, place, question_type, quality, thing. |
| Role | The kind of word a sign is (symptom, pronoun, question, and so on). Patterns match on roles, not on exact words. |
| Strength S, W, - | S: this sign can decide an intent alone. W: it is weak and needs a partner word. -: detail only, it never votes. |
| Vote | A sign adds its weight to the intents it points to. |
| Pattern | A combination of roles (for example a person plus a symptom) that adds a bonus to one intent. |
| Score | The running total for one intent: votes plus bonuses plus context nudges. |
| Nudge | A small boost from the scene, objects or memory. It can lift an existing vote but never create one. |
| UNCLEAR bar | The minimum top score an intent needs. There are three: 0.55 for most intents, 0.40 for the two medical intents, 0.25 for EMERGENCY_HELP. |
| UNCLEAR | The fallback intent: not enough evidence. The person is asked to sign again. |
| Confirmation | A short yes/no question shown when the module is not sure enough to proceed silently. |
| Memory record | One finished sentence kept in memory: words, intent, slots, domains, time. |
| Fusion | The teammate's TaskFusion step. It organises the words and scene into one dictionary and makes no decision. |

---

## 6. Input contract (what we read from fusion)

The module takes the fusion dictionary (the same one saved to fusion_output.json). It reads only these fields:

| Field | Used for |
|-------|----------|
| gesture.words[].word | the sign |
| gesture.words[].confidence | the weight of the sign's vote |
| gesture.words[].alternatives | passed through to the output, never used for voting |
| gesture.level | decides whether context is allowed to help |
| context.domain | scene domain (None if unknown) |
| context.reliable | whether the scene is trusted |
| context.object_domains | optional, for the object nudge. Not in the teammate's output yet. |

Everything else (gloss, mean and min confidence, task.*) is ignored. Missing or malformed sections never crash
the module: they are treated as "no words" or "no scene". Any change to these fields must be agreed with the teammate.

A word is dropped (with a warning and a line in the reasons) if it is not one of the 52 signs or if its
confidence is not a number. A word repeated in one sentence counts once, using its best confidence.

---

## 7. Output contract (what we give the response module)

`reasoner.reason(fused)` returns one dictionary:

| Key | Meaning |
|-----|---------|
| intent | one of the 12 intents |
| urgency | critical, high, normal, low or none |
| confidence | 0.0 to 1.0. It is min(1.0, top score). It is a score and not a calibrated probability. |
| needs_confirmation | true when we are not sure enough to proceed silently. Always true for UNCLEAR. |
| confirmation_question | the question to show, or null when none is needed |
| sentence | English sentence, or null (null for UNCLEAR and when there are no words) |
| slots | {slot: [signs]}, the details found |
| words | the signs that were used, in order, repeats removed and unknown words dropped. Lets the screen say "I saw: Home" even when the result is UNCLEAR. |
| runner_up | {intent, score} of the second-best intent, or null |
| alternatives | the teammate's per-word alternatives, passed through |
| in_reply_to | for Yes/No only: which earlier question or confirmation it answers, else null |
| answer | "yes", "no" or null |
| scores | score of every intent that got any evidence (for debugging) |
| reason | list of short strings explaining every step of the decision |
| timestamp | ISO time |

Example for ["I or Me" 0.90, "Fever" 0.85] in a hospital scene:

```json
{
  "intent": "MEDICAL_COMPLAINT",
  "urgency": "high",
  "confidence": 1.0,
  "needs_confirmation": false,
  "confirmation_question": null,
  "sentence": "I have a fever.",
  "slots": {"who": ["I or Me"], "symptom": ["Fever"]},
  "words": ["I or Me", "Fever"],
  "runner_up": null,
  "in_reply_to": null,
  "answer": null,
  "scores": {"MEDICAL_COMPLAINT": 1.15},
  "reason": [
    "Fever (S, conf 0.85) votes MEDICAL_COMPLAINT +0.85",
    "pattern P1_who_symptom matched: MEDICAL_COMPLAINT +0.30",
    "context not needed: result is already confident and clear",
    "decided MEDICAL_COMPLAINT with score 1.15"
  ]
}
```

(`alternatives` and `timestamp` are left out of the example to keep it short.)

---

## 8. How the module decides, step by step

Every sentence goes through six stages in order. Each stage appends lines to the `reason` list.

```text
A Clean -> B Weigh -> C Vote -> D Help rules + Context -> E Decide -> F Package and remember
```

### Stage A: Clean the input
- Keep only dictionary entries whose word is one of the 52 signs and whose confidence is a number.
- Clamp the confidence into 0.0 to 1.0.
- A repeated word counts once (requirement R5), keeping the best confidence.
- If no usable word is left, return UNCLEAR immediately.

### Stage B: Weigh each word
`evidence = base weight of the sign's strength x the word's confidence`

Base weights: S = 1.0, W = 0.5, - = 0. So "Fever" (S) at 0.85 gives 0.85, while "Doctor" (W) at 0.90 gives only 0.45.
A detail-only sign (for example "I or Me") gives nothing by itself.

### Stage C: Vote and combine
- Each word adds its evidence to every intent listed in its `votes` (section 10).
- Then each combination pattern is tested. A pattern matches when each of its required roles is filled by a
  different word. Word order does not matter (requirement R4). A matching pattern adds its bonus to its intent.

### Stage D, part 1: The Help rules
These only run when "Help" is among the words.
- Help votes EMERGENCY_HELP. It becomes GENERAL_HELP only when all three of these hold:
  1. the scene is a reliable education scene (classroom/library), and
  2. no medical or emergency word is in the sentence, and
  3. no medical or emergency sentence is in memory from the last few minutes (recent means weight 0.30 or more, about 228 seconds).
- If any condition fails, Help stays an emergency, and the reasons name which condition blocked it.
- Why: lowering an alarm needs clear evidence, and a student can faint in class.

### Stage D, part 2: Context nudges (scene, objects, memory)
Context is allowed to help only if at least one of these holds:
- the gesture level is not "high", or
- the top two intents are within 0.20 of each other, or
- the best score is below 0.70.

If none holds, the result is already confident and context is skipped ("context not needed").

When allowed, each intent that already has a score above zero and has domains can be lifted:

| Source | Boost | Condition |
|--------|-------|-----------|
| Scene | +0.15 | scene is reliable and its domain is one of the intent's domains |
| Objects | +0.10 | scene is reliable and a detected object's domain matches (not active yet) |
| Memory | +0.15 x recency weight | a remembered sentence shares a domain with the intent |

Rules that keep context honest:
- Context can lift an existing vote but cannot create one from nothing (an intent with score zero stays zero).
- Intents without domains (movement, basic need, state, greeting, yes/no) are never nudged.
- A confident gesture is never overridden: context only adds to scores, it never removes the word or changes it.

### Stage E: Decide
1. Rank the intents by score. Ties go to the more urgent intent, then to the name.
2. Apply the UNCLEAR bar to the top-ranked intent. The bar depends on which intent is on top:
   - EMERGENCY_HELP needs at least 0.25
   - MEDICAL_COMPLAINT and MEDICAL_CARE_REQUEST need at least 0.40
   - every other intent needs at least 0.55

   Below its bar, the result is UNCLEAR. The three bars grow with how little a wrong guess costs:
   a missed emergency or a missed medical need is worse than one extra question.
3. `confidence = min(1.0, top score)`. The gap is top score minus runner-up score.
4. Collect the reasons to ask for confirmation (next list).
5. For Yes/No intents, work out the answer and link it to an earlier question (see below).

Confirmation is requested when ANY of these holds:

| # | Condition |
|---|-----------|
| 1 | H1: Help with no other evidence (Help alone) |
| 2 | H5: Help stays an emergency and no medical or emergency word is present (for example "Help Come") |
| 3 | confidence is below 0.70 |
| 4 | the lead over the runner-up is below 0.20 |
| 5 | the top intent is EMERGENCY_HELP and confidence is below 0.90 |
| 6 | D8: the top intent is EMERGENCY_HELP, the scene is reliable, its domain is not general or information, and it is not emergency or medical (for example Ambulance in a classroom) |
| 7 | both Yes and No were signed |

UNCLEAR always has needs_confirmation = true with the question "Could you please sign that again?".

**Yes/No linking.** A Yes/No means nothing alone, so the module looks in memory for the newest unanswered
question (an ASK_INFORMATION record) or unanswered confirmation request, reports it in `in_reply_to`, and marks
it answered so a second "Yes" does not attach to the same question again. The module only reports the link;
the response module decides what to do with it.

### Stage F: Package and remember
- Fill the slots and the `words` list from the words, build the sentence and (if needed) the question with templates.py.
- Save the sentence as a memory record: words, intent, slots, domains, the question asked, and time.
- UNCLEAR results are not saved to memory.
- The domains stored for a record are the intent's domains plus the domains of its signs, leaving out "general"
  and leaving out the Help sign (so a classroom GENERAL_HELP is not mistaken for a recent emergency).

### Memory
- Session only. Nothing is written to disk. Space clears it (`reasoner.reset()`).
- A record counts fully (weight 1.0) for 60 seconds, then fades in a straight line to 0 at 300 seconds.
  Expired records stay in the list but never count. The list holds at most 200 records.
- Uses: the Help rules, the memory nudge, and linking Yes/No to the previous question.

### Sentences and questions (templates.py)
- No "who" sign means the signer, so "Fever" alone becomes "I have a fever."
- Family signs mean "my" relatives: "Mother" + "Cough" becomes "My mother has a cough."
- "Yesterday" switches to past tense; other day words are added at the end of the sentence.
- If the signs cannot form a grammatical sentence, the module echoes the signs ("Book.") instead of inventing a meaning.
- The templates never raise an error. Any problem falls back to echoing the signs, so a template bug cannot turn
  an emergency into UNCLEAR.
- Confirmation questions: EMERGENCY_HELP asks "Do you need an ambulance?" (if Ambulance was signed) or
  "Do you need urgent help?". Other intents ask `Did you mean "<sentence>"?`.

Examples that are covered by the test set:

| Words | Sentence |
|-------|----------|
| I or Me + Fever | I have a fever. |
| Mother + Cough | My mother has a cough. |
| Doctor + Come + Here | Please ask a doctor to come here. |
| Help + Sick | I need urgent help. I am sick. |
| Ambulance + Hospital | Please call an ambulance. I need to go to the hospital. |
| Where + Hospital | Where is the hospital? |
| I or Me + Go + Home | I want to go home. |
| She + Come + Here | She wants to come here. |
| We + Play | We want to play. |
| I or Me + Good | I feel good. |

---

## 9. The numbers (settings reference)

All numbers live in `configs/intent.yaml` and are checked by `src/intent/config.py` at load time. They are starter
values chosen by reasoning and adjusted using the test set, not tuned on real data yet.

### Strength weights
| Key | Value | Meaning |
|-----|-------|---------|
| strength_base S | 1.0 | a strong sign can decide an intent alone |
| strength_base W | 0.5 | a weak sign needs a partner (a lone W sign scores at most 0.50) |
| strength_base - | 0.0 | detail-only signs never vote (must stay 0) |

### Pattern bonuses
| Pattern | Bonus |
|---------|-------|
| P1_who_symptom | 0.3 |
| P2_doctor_come | 0.7 |
| P3_symptom_treatment | 0.5 |
| P4_question_target | 0.3 |
| P5_who_move_place | 0.3 |
| P6_who_need | 0.2 |
| P7_who_quality | 0.3 |
| P8_help_medical | 0.5 |
| P9_ambulance_action | 0.5 |
| P10_who_activity | 0.3 |

### Context
| Key | Value | Meaning |
|-----|-------|---------|
| scene_nudge | 0.15 | boost when a reliable scene supports an intent |
| object_nudge | 0.10 | boost when a detected object supports an intent |
| memory_nudge | 0.15 | boost (times recency weight) when a recent sentence shares a domain |
| close_gap | 0.20 | top two intents closer than this count as "close" |

### Thresholds
| Key | Value | Meaning | If you raise it |
|-----|-------|---------|-----------------|
| min_score | 0.55 | an ordinary intent below this is UNCLEAR | more UNCLEAR, fewer guesses |
| min_score_medical | 0.40 | a medical intent (complaint or care request) below this is UNCLEAR | more UNCLEAR for medical signs |
| min_score_emergency | 0.25 | an emergency below this is UNCLEAR | fewer emergencies are noticed |
| confirm_confidence | 0.70 | confidence below this asks a question | more questions |
| confirm_gap | 0.20 | lead over the runner-up below this asks a question | more questions |
| confirm_emergency_confidence | 0.90 | an emergency below this asks a question | more questions about emergencies |

With a lone weak medical sign, the score is 0.5 times the confidence, so the medical bar of 0.40 is reached from a
confidence of 0.80. A scene or memory can lift it from lower confidence.

### Memory
| Key | Value | Meaning |
|-----|-------|---------|
| full_weight_seconds | 60 | a record counts fully for this long |
| zero_weight_seconds | 300 | it has faded to nothing by this age |
| recent_min_weight | 0.30 | "recent" means weight at or above this (about 228 seconds) |
| max_records | 200 | safety cap, the oldest records are dropped first |

### What the checker enforces
Every number must be a real number in a sensible range. In addition: S is not weaker than W; the detail-only weight is 0;
the pattern names in the YAML file match the patterns in knowledge.py exactly (both directions); every bonus is above 0;
the emergency bar is not above the normal bar; min_score_medical lies between the emergency bar and the normal bar;
the emergency confirm level is not below the normal confirm level; zero_weight_seconds is greater than full_weight_seconds;
recent_min_weight is above 0; max_records is a whole number.
A wrong value stops the program at start-up with a message listing every problem.

---

## 10. Knowledge tables

### The 12 intents
| Intent | Urgency | Supporting scene domains | Main signs |
|--------|---------|--------------------------|-----------|
| EMERGENCY_HELP | critical | emergency, medical | Ambulance, Help |
| MEDICAL_COMPLAINT | high | medical | Fever, Cough, Headache, Sick |
| MEDICAL_CARE_REQUEST | high | medical | Doctor, Nurse, Medicine, Injection, Bandage, Hospital |
| GENERAL_HELP | normal | education | Help in a classroom (rule H3 only, no sign votes for it directly) |
| ASK_INFORMATION | normal | information | What, When, Where, Who, Time |
| MOVEMENT_DIRECTION | normal | none | Go, Come, Here, Home, Left, Right |
| BASIC_NEED | normal | none | Eat, Water |
| ACTIVITY | low | education | Play, Read, Book |
| EXPRESS_STATE | low | none | Good, Bad, Strong |
| GREETING | low | none | Namaste |
| ANSWER_YES_NO | low | none | Yes, No |
| UNCLEAR | none | none | fallback |

### The 9 slots
who, symptom, care, action, when, place, question_type, quality, thing

### The 52 signs
Domains match the teammate's SIGN_DOMAINS (the self-check compares them). 15 signs are S, 19 are W, 18 are detail-only.

| Sign | Role | Slot | Domain | Strength | Votes for |
|------|------|------|--------|----------|-----------|
| Ambulance | emergency_vehicle | care | emergency | S | EMERGENCY_HELP |
| Help | request | none | emergency | S | EMERGENCY_HELP (or GENERAL_HELP by the Help rules) |
| Fever, Cough, Headache, Sick | symptom | symptom | medical | S | MEDICAL_COMPLAINT |
| Doctor, Nurse | medical_person | care | medical | W | MEDICAL_CARE_REQUEST |
| Medicine, Injection, Bandage | treatment | care | medical | W | MEDICAL_CARE_REQUEST |
| Hospital | medical_place | care | medical | W | MEDICAL_CARE_REQUEST |
| What, When, Where, Who | question | question_type | information | S | ASK_INFORMATION |
| Time | question_helper | question_type | information | W | ASK_INFORMATION |
| Come, Go | movement | action | general | W | MOVEMENT_DIRECTION |
| Here, Left, Right | position | place | information | W | MOVEMENT_DIRECTION |
| Home | place | place | general | W | MOVEMENT_DIRECTION |
| Eat | basic_need | action | general | S | BASIC_NEED |
| Water | basic_need | thing | general | S | BASIC_NEED |
| Play | activity | action | general | W | ACTIVITY |
| Read | study | action | education | W | ACTIVITY |
| Book | study | thing | education | W | ACTIVITY |
| Good, Bad, Strong | quality | quality | general | W | EXPRESS_STATE |
| Namaste | greeting | none | general | S | GREETING |
| Yes, No | answer | none | general | S | ANSWER_YES_NO |
| I or Me, You, We, She | pronoun | who | general | - | nothing |
| Mother, Father, Elder Brother, Elder Sister | family | who | general | - | nothing |
| Today, Tomorrow, Yesterday | day_reference | when | general | - | nothing |
| Monday to Sunday (7 signs) | weekday | when | general | - | nothing |

Signs that deserve a note: Strong may mean strong or severe; Time may mean "what time" or a time reference;
Eat and Water may be a request or a statement; Hospital is both a place and a medical sign.

### The 10 combination patterns
A pattern matches when each required role is filled by a different word. Word order is ignored.

| Name | Needs | Intent | Bonus |
|------|-------|--------|-------|
| P1_who_symptom | pronoun or family + symptom | MEDICAL_COMPLAINT | 0.3 |
| P2_doctor_come | Doctor or Nurse + (Come or Help) | MEDICAL_CARE_REQUEST | 0.7 |
| P3_symptom_treatment | symptom + treatment | MEDICAL_CARE_REQUEST | 0.5 |
| P4_question_target | question word + (place, position, medical place, medical person, family, pronoun or Time) | ASK_INFORMATION | 0.3 |
| P5_who_move_place | pronoun or family + Come or Go + place or position | MOVEMENT_DIRECTION | 0.3 |
| P6_who_need | pronoun or family + Eat or Water | BASIC_NEED | 0.2 |
| P7_who_quality | pronoun or family + quality | EXPRESS_STATE | 0.3 |
| P8_help_medical | Help + any medical or emergency word | EMERGENCY_HELP | 0.5 |
| P9_ambulance_action | Ambulance + (Come, Help or Hospital) | EMERGENCY_HELP | 0.5 |
| P10_who_activity | pronoun or family + Play, Read or Book | ACTIVITY | 0.3 |

P3 is larger than P1 on purpose: "Fever Medicine" means a treatment request and should beat the plain complaint.
P2 is large so that "Doctor Come Here" is a doctor request and not a movement.

---

## 11. Safety behaviour at a glance

| Situation | Result |
|-----------|--------|
| Ambulance recognised at 0.95, no scene that contradicts it | EMERGENCY_HELP, no question |
| Ambulance recognised at 0.85 | EMERGENCY_HELP, asks (emergency below 0.90) |
| Ambulance in a classroom | EMERGENCY_HELP, asks (scene does not fit) |
| Ambulance in an office or at home | EMERGENCY_HELP, no question (neutral scenes) |
| Help alone, any scene | asks (in a reliable classroom it becomes GENERAL_HELP, and still asks) |
| Help + Book in a reliable classroom, nothing medical recently | GENERAL_HELP, no question |
| The same, right after a Fever sentence | EMERGENCY_HELP, asks |
| Help + Book in an unreliable classroom | EMERGENCY_HELP, asks |
| Help + Doctor in a hospital | EMERGENCY_HELP, no question |
| Help recognised at 0.30 | EMERGENCY_HELP, asks (emergency bar is 0.25) |
| Fever alone | MEDICAL_COMPLAINT, no question |
| Fever alone at 0.52 | MEDICAL_COMPLAINT, asks (score 0.52 is above the medical bar 0.40) |
| Doctor alone in a hospital, confidence 0.90 | MEDICAL_CARE_REQUEST, asks (score 0.60) |
| Doctor alone anywhere else, confidence 0.90 | MEDICAL_CARE_REQUEST, asks (score 0.45, medical bar 0.40) |
| Doctor alone, confidence 0.70, no scene help | UNCLEAR (score 0.35 is below the medical bar) |
| Eat alone at 0.52 | UNCLEAR (score 0.52 is below the ordinary bar 0.55) |
| Home alone | UNCLEAR |
| Yes right after a confirmation question | ANSWER_YES_NO linked to that question |
| Empty, unknown or garbage input | UNCLEAR, never a crash |

---

## 12. Worked examples

All numbers below come from the real demo and test output.

**Example 1: "I or Me" 0.90 + "Fever" 0.85, hospital scene.**
Fever is S: 1.0 x 0.85 = 0.85 for MEDICAL_COMPLAINT. "I or Me" gives nothing. Pattern P1 (who + symptom) adds 0.30, so the score is 1.15.
Level is high and the score is above 0.70, so context is not needed. Confidence is min(1.0, 1.15) = 1.00. No condition for a question holds.
Result: MEDICAL_COMPLAINT, "I have a fever.", no question.

**Example 2: "Doctor" 0.90 alone, hospital scene.**
Doctor is W: 0.5 x 0.90 = 0.45 for MEDICAL_CARE_REQUEST. The best score is below 0.70, so context may help. The scene domain
medical supports this intent: +0.15, giving 0.60. That passes the medical bar, but confidence 0.60 is below 0.70.
Result: MEDICAL_CARE_REQUEST, "I need a doctor.", asks `Did you mean "I need a doctor"?`.

**Example 3: "Doctor" 0.90 alone, no scene.**
Same word, but nothing lifts it: the score stays 0.45. Before decision D30 this was UNCLEAR (bar 0.55). Now the medical bar is 0.40,
so 0.45 passes it, and because 0.45 is below 0.70 the module asks.
Result: MEDICAL_CARE_REQUEST, "I need a doctor.", asks `Did you mean "I need a doctor"?`. Compare "Doctor" at 0.70: score 0.35,
below 0.40, so UNCLEAR.

**Example 4: "Home" 0.96 alone, home scene.**
Home is W: 0.5 x 0.96 = 0.48 for MOVEMENT_DIRECTION. Context is allowed, but MOVEMENT_DIRECTION has no domains, so no nudge.
0.48 is below the ordinary bar 0.55 (movement is not a medical or emergency intent). Result: UNCLEAR, asks "Could you please sign that again?".
`words` is ["Home"], so the screen can say "I saw: Home". Nothing is saved to memory.
This is the teammate's own sample (Home 0.96 in a classroom), and UNCLEAR is the intended answer.

**Example 5: "Help" 0.92 + "Book" 0.88, reliable classroom.**
Help votes EMERGENCY_HELP 0.92 and Book votes ACTIVITY 0.44. The Help rules check the three conditions: reliable classroom yes,
no medical word yes, no recent medical sentence yes. So Help's 0.92 moves from EMERGENCY_HELP to GENERAL_HELP.
GENERAL_HELP leads with 0.92 against 0.44. Help is not alone (Book is other evidence), so no H1 question.
Result: GENERAL_HELP, "I need help with the book.", no question.

**Example 6: "Help" 0.90 in a classroom, 10 seconds after "Fever".**
Memory holds a Fever record with weight 1.0, so the Help rules are blocked: "a recent medical or emergency sentence is in memory".
Help stays EMERGENCY_HELP with 0.90. Two reasons to ask: H1 (Help alone) and D8 (an emergency in a classroom does not fit).
Result: EMERGENCY_HELP, asks "Do you need urgent help?".

**Example 7: "Yes" 5 seconds after a Help confirmation question.**
Yes is S: 0.90 for ANSWER_YES_NO. Memory holds the Help record with its confirmation question and answered = false, so the result carries
`in_reply_to = {kind: confirmation, intent: EMERGENCY_HELP, ...}` and `answer = "yes"`. The record is marked answered.
The module does not act on it; the response module should treat it as "emergency confirmed".

---

## 13. Sign sweep results

`python tests\sweep_signs.py` runs every sign alone at confidence 0.90 in 6 scene settings (312 runs). Result, in plain words:

- All 18 detail-only signs: UNCLEAR everywhere. This is by design (they never vote).
- All 15 S signs give an intent in every scene. Only Help and Ambulance sometimes ask a question (rules H1, H5 and D8).
- Doctor, Nurse, Medicine, Injection, Bandage, Hospital: MEDICAL_CARE_REQUEST with a question in every scene
  (after decision D30; before it they only reached an intent in a hospital scene).
- Read, Book, Play: ACTIVITY with a question, only in a classroom scene.
- Time: ASK_INFORMATION with a question, only in an office scene.
- All other W signs alone (Come, Go, Here, Left, Right, Home, Good, Bad, Strong): UNCLEAR in every scene.
- Help: EMERGENCY_HELP with a question in every scene except a reliable classroom, where it is GENERAL_HELP with a question.

The full table is saved in `tests/sweep_results.csv`. No result contradicted the rules.
The first sweep (before D30) raised three observations, all now closed in section 17:
1. A lone medical word outside a hospital was UNCLEAR. Now it asks a question (D30).
2. A lone weak sign gave no information on screen. Now the `words` field carries it (D31).
3. Play is lifted by a classroom scene because ACTIVITY is linked to the education domain, although Play is not a school word. Left as is.

---

## 14. Test set

`tests/intent_cases.json` holds 61 hand-written cases. Each case has the words with confidences, a scene code,
optionally earlier turns in a `history` list with times, and the expected answer.

| Group | Cases | What it checks |
|-------|-------|----------------|
| 1 One clear case per intent | 12 | every intent can be reached |
| 2 Combination patterns P1 to P10 | 10 | each pattern fires correctly |
| 3 Help rules | 7 | H1, H2, H3, and the cases that block H3 or trigger H5 |
| 4 Weak words rescued by context | 8 | scene lifts a weak vote; a lone medical word reaches a question above the medical bar and is UNCLEAR below it |
| 5 Gesture and scene mismatch | 5 | the word is never overridden; only a question is asked |
| 6 Memory | 6 | Help after Fever, Yes after a question, expired memory, memory cannot invent evidence |
| 7 Edge cases | 13 | empty, unknown, repeated, reordered, too weak, garbage input never crashes; the words field |

**Scene codes:** none, medical, education, home, street, office, education_unreliable.

**What a case can check:** the intent, whether a question is asked, the sentence (optional), the yes/no answer (optional),
which earlier turn a Yes/No answers (optional) and the `words` list (optional).

**Run:** `python tests\run_intent_tests.py`. For each failure it prints the expected and actual values, the scores and the reasons.
Exit codes: 0 all passed, 1 some failed, 2 the cases file itself has an error (typo in an intent name, duplicate id and so on).

**Add a case:** copy an existing case, give it a new id, change the words, scene and expectation, then run the tests.

**Important limit:** the rules and the expected answers were both written by us. Passing proves the code does what the design says.
It does not prove real-world accuracy. Real fusion_output.json files from live sessions are the next test material.

---

## 15. Connecting it to main.py

Prerequisites (the teammate's side): camera, CLIP, the checkpoint `best_model4.pth`, and the packages in requirements.txt.
Our module adds one dependency: PyYAML (already in her requirements).

Design choice: main.py loads `configs/intent.yaml` directly, so the live app and the tests use the same numbers (one copy).
Merging our settings into the shared config.yaml is optional.

Make a backup first (`copy src\main.py src\main_backup.py`), then make these 8 edits in `src/main.py`.

**1. Imports.** Below `from src.fusion.task_fusion import TaskFusion`:

```python
from src.intent.config import load_intent_config
from src.intent.reasoner import IntentReasoner
```

**2. Helper function.** Above `def main():`:

```python
# Decide what the fused sentence means, print it, and return the result.
def interpret(reasoner, fused):
    result = reasoner.reason(fused)
    print(f"intent: {result['intent']} ({result['confidence']:.2f}) | "
          f"confirm: {result['needs_confirmation']} | {result['sentence']}")
    if result["confirmation_question"]:
        print(f"ask: {result['confirmation_question']}")
    return result
```

**3. Create the reasoner.** Below `fusion = TaskFusion(config)`:

```python
    reasoner = IntentReasoner(load_intent_config())
```

**4. A variable for the latest result.** Below the first `fused = None` (near `last_result`):

```python
    intent_result = None
```

**5. Run it after each sentence.** Replace the line `fused = fuse_sentence(sentence, fusion, scene_detector) or fused` with:

```python
                new_fused = fuse_sentence(sentence, fusion, scene_detector)
                if new_fused:
                    fused = new_fused
                    intent_result = interpret(reasoner, new_fused)
```

**6. Show it on screen.** Above the line that draws `Sentence:`:

```python
            if intent_result:
                put_text(frame, f"Intent: {intent_result['intent']} "
                                f"({intent_result['confidence']:.2f})", 315, (0, 255, 0), 0.5)
                if intent_result["sentence"]:
                    put_text(frame, f"Says: {intent_result['sentence']}", 345, (0, 255, 0), 0.5)
                if intent_result["confirmation_question"]:
                    put_text(frame, f"Ask: {intent_result['confirmation_question']}", 375, (0, 165, 255), 0.5)
```

**7. The q key.** Replace the body of `if key == ord("q"):` with:

```python
                last = fuse_sentence(sentence, fusion, scene_detector)
                if last:
                    interpret(reasoner, last)
                break
```

**8. The Space key.** In the block `if key == ord(" "):` add `reasoner.reset()` below `sentence.reset()`, and `intent_result = None`
below the `fused = None` line inside that block.

Check the syntax with `python -m py_compile src\main.py` (it prints nothing when fine).

**Suggested handling by the response module** (a suggestion, not yet agreed with the response-module owner):

| Result | Suggested action |
|--------|------------------|
| needs_confirmation is false | use `sentence` (translate, generate reply, speak) |
| needs_confirmation is true | show or say `confirmation_question` and wait for a Yes or No |
| the next result has `answer = "yes"` and `in_reply_to` set | treat the earlier question as confirmed and act on `in_reply_to.intent` |
| the next result has `answer = "no"` | drop the earlier suggestion and ask the person to sign again |
| intent is UNCLEAR | show "I saw: " followed by the `words` list, and ask the person to sign again |
| urgency is critical | consider alerting a helper at once, even while the question is waiting |

---

## 16. Decision log

| # | Decision | Reason |
|---|----------|--------|
| D1 | Hybrid approach: rules first, LLM later (idea only) | 52-sign closed vocabulary; rules are explainable and testable |
| D2 | No training dataset; hand-written tables and a hand-written test set | Rules are written by us, not learned |
| D3 | Reason in domains, not raw scene names | Scene names may change |
| D4 | A confident gesture is never overridden by the scene | Scene detector is the weaker part |
| D5 | Help alone = EMERGENCY_HELP with needs_confirmation = true | Missed emergency costs more than one extra question |
| D6 | Help = GENERAL_HELP only if: reliable classroom scene AND no medical or emergency word AND no recent medical or emergency record in memory | Lowering an alarm needs clear evidence |
| D7 | Memory: structured records, session only, cleared by Space, full weight 60 s then linear fade to 0 at 300 s | Rules need queryable facts; no storing of people's conversations |
| D8 | Confident emergency word in a scene that does not fit: the word stays, score unchanged, needs_confirmation = true, mismatch written in the reason | A student can talk about an ambulance in class |
| D9 | Context runs BEFORE the UNCLEAR check; it can lift an existing vote but never create one from zero evidence | A forced guess is worse than asking |
| D10 | Intent list stays at 12 (no "mention" intent) | A mention cannot be told from a request using sign words alone; confirmation is the safety net |
| D11 | Code lives in src/intent/ inside the teammate's structure | Same imports and style as her modules |
| D12 | Output sentences in English from templates (Nepali can be added later) | Rules stay independent of language |
| D13 | Alternatives are passed through but do not vote | The teammate's pipeline rejects any word within 0.20 of the runner-up |
| D14 | Module outputs a confirmation question when needs_confirmation is true | The response module only has to display it |
| D15 | LLM hook: not built, idea only | Keeps scope small |
| D16 | Unknown word: ignore, warn, continue; no known words left -> UNCLEAR | Never crash on bad input |
| D17 | Test set drafted by Claude, expectations reviewed by the owner | Expected answers are design decisions |
| D18 | All numbers live in the intent: section of a YAML file (configs/intent.yaml), validated at load time | Tuning needs no code change; typos are caught early |
| D19 | Slot "thing" added (Water, Book) | They fit no existing slot |
| D20 | min_score raised from 0.40 to 0.55 | A lone W sign (at most 0.50) must be UNCLEAR unless context lifts it; the old number contradicted this |
| D21 | Context may help when the gesture level is not high, or the top two are within 0.20, or the best score is below 0.70 | Doctor is a W sign, so its score is low even when recognition is perfect |
| D22 | Scenes with domain general or information are neutral in the D8 mismatch check | The teammate maps office to information; an ambulance sign there is not a mismatch |
| D23 | Pattern P10 added (person + Play, Read or Book -> ACTIVITY, bonus 0.3) | "We Play" scored 0.44 and was wrongly UNCLEAR |
| D24 | P2 bonus raised from 0.4 to 0.7 | "Doctor Come Here" lost to MOVEMENT_DIRECTION (0.86 vs 0.85) |
| D25 | Rule H5: Help that stays an emergency with no medical or emergency word always asks | The Help rules required it; the code only asked for Help alone |
| D26 | Templates: no "who" sign means the signer; family signs mean "my" relatives; unclear signs are echoed, never invented | Most likely meaning; confirmation covers wrong guesses |
| D27 | A Yes/No also answers the module's own confirmation questions (in_reply_to) | Lets the response module act on "Yes" |
| D28 | Templates never raise; on any error they echo the signs | A template bug must not turn an emergency into UNCLEAR |
| D29 | main.py loads configs/intent.yaml directly instead of merging into config.yaml | One copy of the numbers for the live app and the tests |
| D30 | Separate lower UNCLEAR bar for the two medical intents: min_score_medical = 0.40, between the emergency bar 0.25 and the normal bar 0.55 | A lone medical word outside a hospital (for example Doctor) should lead to a question, not "sign again". Such results score below 0.70, so they always ask first |
| D31 | Output gets a words field: the cleaned sign names in order | The screen can say "I saw: Home" on UNCLEAR; no decision changes |

---

## 17. Design decisions from the sign sweep (all closed)

- **OD1, a lone medical word outside a hospital scene:** decided Option A, implemented as D30 (min_score_medical = 0.40).
  Cases changed: g4_03 now expects MEDICAL_CARE_REQUEST with a question; g7_05 uses Eat instead of Fever so it still tests the
  ordinary bar; new cases g4_07, g4_08 and g7_11 test the medical bar.
- **OD2, what to show on UNCLEAR:** decided Option A, implemented as D31 (the words field). New cases g7_12 and g7_13 test it.
- **OD3, Play lifted by a classroom scene:** decided to leave it as it is; it still asks for confirmation (listed in section 19).

Nothing is waiting for the owner.

---

## 18. Open questions for the teammate

1. Add `"object_domains": dict(object_domains)` to the `context` block returned by `fuse()` in task_fusion.py (one line).
   It is computed there but dropped, and our object nudge reads it.
2. Which keys does the response module read from our result (sentence, intent, needs_confirmation, confirmation_question, words)?
3. What does the response module do when nobody answers a confirmation question?
4. Please send several real fusion_output.json files from live runs, so we can tune the numbers on real data.
5. Please run the live app with the 8 edits and report anything odd (the confidence of her sentences, and whether questions appear too often).

Resolved earlier: the scene list is final at five scenes; reset goes next to `sentence.reset()` in the Space branch;
main.py loads configs/intent.yaml directly (D29).

---

## 19. Known limits

- A lone weak sign (for example Home) is UNCLEAR unless the scene or memory lifts it.
- A lone weak medical sign (for example Doctor) needs a confidence of about 0.80 or more to reach even a question; below that it is UNCLEAR
  unless a scene or recent memory lifts it.
- The UNCLEAR bar is applied to the top-ranked intent only. Example: Hospital 0.85 + Here 0.90 gives 0.425 for a medical request
  but 0.45 for movement. Movement is on top and below its bar, so the result is UNCLEAR even though the medical score would have passed 0.40.
  In a hospital scene the medical score is lifted to 0.575 and wins, with a question.
- Yes/No means something only with an earlier question or confirmation in memory.
- "Strong" may mean strong or severe; "Time" may mean "what time" or a time reference; Eat and Water may be a request or a statement.
- Talking ABOUT an emergency cannot be told from asking for help. The confirmation question is the safety net.
- Play is lifted by a classroom scene because ACTIVITY is linked to the education domain.
- Sentences are template-based English. There is no free grammar and no Nepali yet.
- The gesture model has about 79 percent validation accuracy (train about 86 percent) and no calibration is wired in. About one word in five may be wrong,
  sometimes with high confidence. The confirmation questions are the safety net, and the test set does not yet include a wrong confident word.
- The object nudge rarely fires: the teammate's objects need a CLIP similarity of 0.50, which is seldom reached, and fusion drops the object domains it computes.
- Confidence is a score and not a calibrated probability.
- Rules and expected answers were written by us, so passing the tests proves the code matches the design and not real-world accuracy.

---

## 20. How to change things safely

After any change: run `python -m src.intent.config`, then `python tests\run_intent_tests.py`, and add a row to the results log (section 22).

| I want to... | Do this |
|--------------|---------|
| Change a number | Edit configs/intent.yaml. The checker rejects invalid values at start-up. |
| Add a combination pattern | Add it to PATTERNS in knowledge.py AND add its bonus to intent.yaml (the checker fails if they do not match). Add a test case. |
| Add or change a sign (when the gesture model gets a new class) | Edit SIGNS in knowledge.py (role, slot, domain, strength, votes). The domain must match the teammate's SIGN_DOMAINS and the name must match class_mapping.json; `python -m src.intent.knowledge` checks both. Add wording in templates.py if needed, and add tests. |
| Add an intent | Add it to INTENTS in knowledge.py, give at least one sign a vote for it (or mark it special), add a branch in `_sentence` in templates.py, and add tests. If it is a medical intent, add it to MEDICAL_INTENTS in reasoner.py so it uses the medical bar. |
| Add a scene domain | The teammate changes SCENE_DOMAINS. Then decide which intents it supports (the `domains` set of each intent in knowledge.py). |
| Support Nepali | Add a translation step after the sentence is built. Keep the rules language-independent. |
| Understand one result | Read its `reason` list: it lists every vote, bonus, nudge, rule and confirmation reason in order. |

---

## 21. Troubleshooting

| Problem | Cause and fix |
|---------|---------------|
| `No module named src.intent.knowledge` | You are not in the project root, or the file is missing or misnamed. Open a terminal in the folder that contains `src` and run `python -m src.intent.knowledge`. |
| `No module named yaml` | Run `pip install pyyaml`. |
| Config check says a pattern has no bonus (or a bonus has no pattern) | knowledge.py and intent.yaml are out of sync. Add the missing line. |
| `Invalid intent settings: ...` at start-up | The message lists every wrong number. Fix them in intent.yaml. |
| Config check says `min_score_medical: missing or not a number` | The line `min_score_medical: 0.40` is missing under `thresholds:` in configs/intent.yaml. |
| A test fails after a change | Read the FAIL block: it shows expected against actual, the scores and the reasons. Decide whether the code or the expectation is wrong. |
| The knowledge check prints "domain check skipped" | `src/fusion/task_domains.py` was not found. Run from the project root of the teammate's repo. |
| The demo prints a warning about "Banana" | Correct. Demo case 8 uses an unknown word on purpose. |
| Running a file with the VS Code run button fails with import errors | Use `python -m ...` from the project root instead. |

---

## 22. Results log

| Date | Change | Result |
|------|--------|--------|
| 2026-11-29 | First demo run (13 cases, compared by hand with the expected table) | 13 / 13 |
| 2026-11-29 | Added P10, P2 bonus 0.4 to 0.7, rule H5; first run of the full test set | 56 / 56 |
| 2026-11-29 | Ran the reasoner on the teammate's real fusion_output.json (Home 0.96, classroom) and on a Fever sample | UNCLEAR as designed; MEDICAL_COMPLAINT |
| 2026-11-29 | Hookup into main.py (8 edits), syntax check | compiles; live run pending |
| 2026-11-29 | Sign sweep: 52 signs x 6 scenes (312 runs) | output matches the rules; 3 observations (now closed in section 17) |
| 2026-11-29 | Added min_score_medical 0.40 (D30) and the words output field (D31); g4_03 changed; g7_05 now uses Eat; 5 cases added | 61 / 61 |

Add a row after every change to a rule, a number or a pattern.

---

## 23. Hand-over checklist

Send the teammate:
- the folder `src/intent/` (6 files)
- `configs/intent.yaml`
- the folder `tests/`
- `docs/intent_module_notes.md`
- the 8 main.py edits (section 15) or the edited `src/main.py`

Ask the teammate for:
- the live run result and several real fusion_output.json files
- the one-line change that adds `object_domains` to the fusion output (question 1 in section 18)
- answers to questions 2 and 3 in section 18

Do not push to the shared GitHub repository until you have agreed with the teammate who commits what.