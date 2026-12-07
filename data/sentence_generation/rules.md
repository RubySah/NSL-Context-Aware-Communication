# Sentence generation: dataset rules

Built: 2026-12-05T19:47:31 | seed 42 | 12026 rows | per intent 500-1300

Every input's first target is the safe template sentence from src/intent/templates.py,
except 'Yesterday' inputs of non-medical intents (the template has no past tense there).
Rows are picked breadth-first: every input gets 1 target before any gets 2, and so on.
A target is dropped if it loses a sign's word. Intents with too few distinct inputs
are filled up to the minimum by repeating rows (marked is_repeat).

## MEDICAL_COMPLAINT
- Shape: Symptoms (1-2 of Fever, Cough, Headache, Sick), who = none / one person / two people, when = none / today / yesterday.
- Phrasing: have / have got / am suffering from + symptom; am running a fever; am / feel / am feeling sick
- Phrasing: Yesterday gives past tense; the time word is also put first ('Yesterday, my mother had a fever.')
- Phrasing: Contractions (I'm, I've got) only for the signer
- Note: Two people at once are included (the template joins them: 'My mother and I').
- Result: 450 inputs, 1300 unique rows, 0 repeated, 1300 total (0 dropped by the keyword check)

## MEDICAL_CARE_REQUEST
- Shape: A: Doctor/Nurse + Come (+ Here, + today/tomorrow), no 'who'.
- Shape: B: optional symptom + a care need (Doctor, Nurse, Medicine, Injection, Bandage, Hospital, Doctor+Medicine), who = none / one person, when = none / today / yesterday.
- Phrasing: A: Could you (please) ask.. / Can you ask.. / I need .. to come, please / Please have .. come
- Phrasing: B: symptom predicate + 'and' + need / am in need of / need to go|get to the hospital
- Note: Shape A has far fewer inputs than Shape B: check it separately when evaluating.
- Result: 963 inputs, 1300 unique rows, 0 repeated, 1300 total (0 dropped by the keyword check)

## EMERGENCY_HELP
- Shape: Help, Ambulance, or both; optional symptom (none, Fever, Cough, Headache, Sick, Fever+Sick) and care (none, Doctor, Hospital, Medicine); who = none / one person; never a time word.
- Phrasing: Ambulance: Please call an ambulance. / Call an ambulance, please. / Can you call an ambulance, please?
- Phrasing: No ambulance: <subject> need(s) urgent help. / need(s) help urgently / is in need of urgent help; signer: Please help me!
- Phrasing: Optionally followed by the symptom / care sentence about the subject (like the template)
- Note: Safety: a wrong word here is costly. The run-time rule check and the template fallback must stay.
- Note: Inputs with Ambulance + a person but no symptom/care are skipped: the template drops that person.
- Result: 632 inputs, 1300 unique rows, 0 repeated, 1300 total (0 dropped by the keyword check)

## GENERAL_HELP
- Shape: Help + who (none / one / two people) + optional Book or Read + when (none / today / tomorrow / yesterday).
- Phrasing: need (some / your / a bit of) help, am in need of help, + 'with the book' / 'with reading'
- Phrasing: Signer, not past: Can you help me.. / Could you (please) help me.. / Please help me.. / Would you help me.. / I'd like some help..
- Note: Template has no past tense here: Yesterday inputs skip the template target.
- Result: 180 inputs, 1300 unique rows, 0 repeated, 1300 total (0 dropped by the keyword check)

## ASK_INFORMATION
- Shape: Where + a thing/place, person or two people; Who + a person; What + a thing; a question word alone; What time / Time.
- Phrasing: Where is X? / Could you tell me where X is? / Do you know.. / Please tell me.. / Excuse me, .. / Where can I find X?
- Phrasing: Question word alone: 'Where is it?'; Time: What time is it? / Could you tell me the time?
- Note: Template ignores 'when' for questions, so no time words are used.
- Note: Few distinct inputs (about 45): variety comes from the question frames.
- Result: 43 inputs, 651 unique rows, 0 repeated, 651 total (0 dropped by the keyword check)

## MOVEMENT_DIRECTION
- Shape: Without 'who': an instruction (Come: none/Here/Home, Go: none/Here/Home/Left/Right), when none/today/tomorrow.
- Shape: With 'who' (one or two people): the person wants to come/go, when none/today/tomorrow/yesterday.
- Phrasing: Instruction: Please go.. / Go.., please. / Could you (please) go..?
- Phrasing: Wish: want to / would like to (past: wanted to / had wanted to); time word also put first
- Note: Template has no past tense here: Yesterday inputs skip the template target.
- Result: 472 inputs, 1300 unique rows, 0 repeated, 1300 total (0 dropped by the keyword check)

## BASIC_NEED
- Shape: Eat, Water, or Eat+Water, who = none / one / two people, when = none / today / tomorrow / yesterday.
- Phrasing: want / would like to eat, something to eat, (some) water; Eat+Water joined with 'and'
- Phrasing: Signer, no time word: Can I have some water? / Could I have something to eat, please?
- Phrasing: Not used on purpose: hungry, drink (they add meaning the signer did not sign)
- Note: Template has no past tense here: Yesterday inputs skip the template target.
- Result: 180 inputs, 1300 unique rows, 0 repeated, 1300 total (0 dropped by the keyword check)

## ACTIVITY
- Shape: Play; Read; Read+Book; Play+Read; Play+Read+Book (Book alone is not used), who = none / one / two people, when = none / today / tomorrow / yesterday.
- Phrasing: want / would like to play, to read (the book), to play and read (the book); time word also put first
- Note: Template has no past tense here: Yesterday inputs skip the template target.
- Result: 300 inputs, 1300 unique rows, 0 repeated, 1300 total (0 dropped by the keyword check)

## EXPRESS_STATE
- Shape: Good, Bad, Strong, or Good+Strong, who = none / one / two people, when = none / today / yesterday.
- Phrasing: feel good / am feeling good; time word also put first
- Phrasing: 'am bad' is never used: it can mean a bad person
- Note: Template has no past tense here: Yesterday inputs skip the template target.
- Result: 180 inputs, 675 unique rows, 0 repeated, 675 total (0 dropped by the keyword check)

## GREETING
- Shape: Namaste only.
- Phrasing: Namaste. / Hello. / Hello, namaste. / Hi. / Hello there.
- Note: Only 1 distinct input: rows are repeats, up to MIN_ROWS.
- Result: 1 inputs, 7 unique rows, 493 repeated, 500 total (0 dropped by the keyword check)

## ANSWER_YES_NO
- Shape: Yes alone; No alone.
- Phrasing: Yes. / Yes, that is right. / Yes, that is correct. / Yes, it is. (same for No)
- Note: Only 2 distinct inputs: rows are repeats, up to MIN_ROWS.
- Result: 2 inputs, 8 unique rows, 492 repeated, 500 total (0 dropped by the keyword check)

## UNCLEAR
- Shape: Random sets of 2-3 signs taken from all of knowledge.py.
- Phrasing: Always the template question: 'Could you please sign that again?'
- Note: The target is a question to the signer, not the signer's meaning.
- Note: The output never depends on the signs, so T5 learns one fixed reply here.
- Result: 600 inputs, 600 unique rows, 0 repeated, 600 total (0 dropped by the keyword check)

## Coverage
Signs in knowledge.py that are in no training input: none
