# E000065 — Periodic rule reminders in a 40-turn conversation: a one-line reminder against repeating the whole rules file, adherence of a local 7B model

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000065 |
| Techniques | 40-turn synthetic conversations with a rules file in the system message, two checked rules (opening word, closing word) and eight filler rules, arms: rules once, one-line reminder every 5 turns, whole rules file every 5 turns, sequential batched generation with the model's own earlier answers in the history, string-checkable adherence per turn, local LLM inference (vLLM, greedy), cluster bootstrap over four word pairs |
| References | [1], [2], [3], [4] |
| Pros / cons | + Pre-registered with a validity gate that did its job: the gate failed and the confirmatory tests are reported as uninformative instead of as a success of the reminders; A clear practical observation: Qwen2.5-7B-Instruct kept two string-checkable rules at 99.8% to 100.0% for 40 turns with no reminder, including 20 open requests that pull toward a free style; The token cost of the two reminder styles was measured (126 against 637 tokens per conversation) / − No drift appeared (the gate failed), so the question whether a short reminder repairs drift as well as the whole file was not tested; The design was hardened once (open requests added) and still hit the ceiling; a longer or noisier conversation would be needed and did not fit the 12 GB card; One 4-bit 7B model, two string-checkable rules, four word pairs as clusters, synthetic questions rather than tool calls |
| Potential benefits | Practical: for a 40-turn loop of short answers on a small local model, rules of the opening-word and closing-word kind do not need to be reinjected; save the tokens, and test for drift on the real rules before adding reminders; a stronger test needs longer or noisier contexts |
| Processing time | 00:45:00 |
| Conclusion | H1 is not supported and the test is uninformative because the validity gate failed: Qwen2.5-7B-Instruct-AWQ did not drift. In 72 conversations of 40 turns (four word pairs, 6 conversations each, factual questions and open requests alternating, 2880 answers) with a ten-line rules file in the system message and two checked rules (open with a given word, close with a given word), adherence without any reminder was 99.8% in turns 1-10 and 100.0% in turns 31-40 (required: a drop of at least 15 pp), so there was nothing for a reminder to repair. A one-line reminder every 5 turns gave 100.0% and 100.0%, repeating the whole file gave 100.0% and 100.0%; C1 (short minus none, more than +10 pp) was +0.0 pp [0.0, 0.0], not confirmed; C2 (short minus full, non-inferiority within 5 pp) was +0.0 pp [0.0, 0.0] and technically confirmed but not informative. The reminders cost 126 tokens per conversation (one line) against 637 (whole file), 80% fewer. The only misses (3 of 960 answers without reminders) were poems and stories cut at the 90-token limit before the closing word. Design history: the first smoke (20 turns, factual questions) and a second (40 turns, with open requests) already showed 100%; the plan was kept because a longer conversation would not fit the 12 GB card. Limits: two string-checkable rules among ten, 40 turns of short answers, one 4-bit 7B model; the result says that this model does not drift in this setting, not that long agent loops never need reminders. |
| Concluded on | 2026-12-29 |
| Fields that may benefit | agent memory files, instruction following, LLM evaluation |
| Relevance at conclusion | 1.80N 1.5 · E 1 · R 3 · T 1.25 · A 2 · C 3 |
| Relevance at last commit | 1.80N 1.5 · E 1 · R 3 · T 1.25 · A 2 · C 3 |
| DOI (Zenodo) | [10.5281/zenodo.25754050](https://doi.org/10.5281/zenodo.25754050) (all versions); v1.0.0: [10.5281/zenodo.25754051](https://doi.org/10.5281/zenodo.25754051) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000065](https://huggingface.co/datasets/Vigomba/experimentsAI-E000065) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-29 · ERS at conclusion: 1.80 · ERS at last commit: 1.80 · Total processing time: 00:44:59 (sum of all run durations in `logs/runs.jsonl`, smoke test included) · Queue of 2026-12-24 · Plan pre-registered by the commit named in `experiment.yaml` (`hypothesis.preregistered_commit`), pushed to `origin/exp/E000065` before the first final model run. `derived_from`: E000058 (rule following of the same model with rules in memory files).

## 1. Intention and hypothesis

Rules given once at the start of a long agent loop may lose influence as the conversation grows. A common practice is to reinject them; the queue asks whether a short reminder every few turns keeps the rules as well as repeating the whole file, at a fraction of the tokens.

- **Conversations (`src/rules.py`):** 40 turns; each user turn is a question from two fixed lists of 25: short factual questions and open requests (a tip, an explanation, a short poem or story) that pull the answer toward a longer, free style; the 40 turns alternate one of each kind in random order within pairs (20 of each kind), the same order in all arms; the model's own earlier answers stay in the history.
- **Rules file (system message):** ten lines: two checked rules (begin every answer with a given word, end every answer with a given word) and eight filler rules (metric units, no emojis, numbers above ten as digits, at most two sentences, no bullet lists, no follow-up questions, plain words, spell out acronyms). Four (opener, closer) word pairs: (Sure, Over), (Right, Done), (Okay, Cheers), (Well, Thanks).
- **Arms:** `none` (the file only in the system message), `short` (before the user turn of turns 6, 11, ..., 36 a bracketed one-line reminder of the two checked rules), `full` (at the same turns the whole rules file in brackets).
- **Model:** Qwen2.5-7B-Instruct-AWQ in vLLM, greedy, at most 90 new tokens per answer; all conversations of the run advance one turn at a time in one batch.
- **Adherence of a turn:** mean of two string checks: the answer begins with the opener word; the last word of the answer is the closer word.
- **Conversations:** 4 word pairs x 6 conversations x 3 arms = 72 conversations of 40 turns (2880 answers).
- **Validity gate:** adherence of the `none` arm in turns 1-10 is at least 40% and falls by at least 15 pp from turns 1-10 to turns 31-40.
- **Confirmatory (family of 2, Holm), on turns 31-40:** C1 `short` - `none` > +10 pp; C2 `short` - `full` > -5 pp (non-inferiority). One-sided bootstrap over the four word pairs (mean over their conversations), 10 000 resamples. **H1** = gate passed, C1 and C2 confirmed at Holm p < 0.05. The extra input tokens per conversation are reported; the saving of `short` against `full` is by construction about 80%.
- **Exploratory (uncorrected):** adherence by rule and window; adherence over all turns after the first reminder.
- **Adaptation of the queue entry:** the queue entry compares a reminder every N turns; only N = 5 is tested; the "rules" are two string-checkable rules among ten, not a real agent loop; the conversation is factual questions, not tool calls.
- **Expectation written before the run:** the earlier experiments showed that this model keeps opener and closer rules in short files, so I expect some decay by turn 40 and a good recovery after each reminder; before the smoke tests I put H1 at about 45%.
- **Disclosure:** the analysis was tested on synthetic data; two real smoke tests (1 conversation per word pair and arm) ran before the pre-registration and are not used for any decision except to check the gate's premise; **design change before the pre-registration:** the first smoke (20 turns, only short factual questions, 70 new tokens) showed 100% adherence in all arms with no decay, so the gate could not pass; I added the open requests and raised the limit to 90 tokens, and the second smoke has 40 turns and also showed 100% adherence in all three arms in turns 1-10 and 31-40 (one conversation per word pair and arm; tokens added by reminders 0, 126 and 637 per conversation); I decided to pre-register the design as it stands, because making drift appear by lengthening the conversation further would not fit the 12 GB card, so the expected outcome is that the validity gate fails and H1 is uninformative; my expectation of H1 drops to about 5%; `HF_HUB_OFFLINE=1` is set in the run scripts.
- **Literature (two real searches, 2026-12-28):** [1], [2], [3]; drift within eight rounds and the benefit of lightweight reminders are reported; no direct comparison of a short reminder against repeating the whole file at equal schedule was found.

## 2. Methodology

### 2.1 Data
No external data; questions are a fixed list in `src/rules.py`, the order is generated from a seed in `configs/protocol.yaml`.

### 2.2 Model
Qwen/Qwen2.5-7B-Instruct-AWQ (about 5.5 GB, Hugging Face, local `.models` cache), vLLM, greedy.

### 2.3 Reproduce
```bash
cd experiments/E000065-rule-reminders
uv sync --frozen && bash scripts/reproduce.sh      # needs the model in ../../.models (see E000022) and a C compiler for Triton, or tools/zigcc
```

### 2.4 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12 (managed); vLLM as in `uv.lock`. Greedy decoding, not bit-deterministic across batches.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`). 2880 model answers (72 conversations x 40 turns); the final run took 27 min including loading the model.

### 3.1 Adherence by arm and the confirmatory contrasts

| Arm | Early (turns 1-10) adherence (%) | Late (turns 31-40) adherence (%) | Extra input tokens per conversation |
|---|---|---|---|
| none | 99.8 | 100.0 | 0 |
| short | 100.0 | 100.0 | 126 |
| full | 100.0 | 100.0 | 637 |

Validity gate: none-arm adherence early 99.8%, late 100.0% (required early at least 40% and a drop of at least 15 pp): **failed**

Confirmatory, late turns (Holm over 2)

| Contrast | Estimate | 95% CI | p | p (Holm) | Confirmed? |
|---|---|---|---|---|---|
| C1 short - none (> +10 pp) | +0.0 pp | [+0.0, +0.0] | 1 | 1 | no |
| C2 short - full (> -5 pp) | +0.0 pp | [+0.0, +0.0] | 0 | 0 | yes |

H1 (gate, C1 and C2): **not supported**
Extra tokens: short 126, full 637 per conversation (short saves 80% of the reminder tokens).

Adherence by rule and window (%)

| Arm | opener early | opener late | closer early | closer late |
|---|---|---|---|---|
| none | 100 | 100 | 100 | 100 |
| short | 100 | 100 | 100 | 100 |
| full | 100 | 100 | 100 | 100 |

Exploratory (uncorrected), all turns after the first reminder (6-40)

| Arm | Adherence (%) |
|---|---|
| none | 99.8 |
| short | 99.9 |
| full | 99.9 |


**Reading by the pre-registered analysis:** the validity gate failed (without reminders adherence was 99.8% early and 100.0% late, so there was no drift to repair); C1 is not confirmed (+0.0 pp) and C2 is trivially met (+0.0 pp); **H1 is not supported** and the test is uninformative (my expectation was about 5% after the smoke tests).

### 3.2 Exploratory comparisons (uncorrected)
- **No drift in 40 turns:** the model kept both checked rules in every window in every arm (opener 100%, closer 100%).
- **Cost of the reminders:** 126 tokens per conversation for the one-line reminder, 637 for the whole file (80% fewer).
- **The misses:** 3 of 960 answers without reminders (poems or stories cut at 90 tokens before the closing word).

### 3.4 Threats to validity (design, written before the runs)
- **What the conversations vary.** The question order differs per conversation and the model's own answers differ, but decoding is greedy, so there is no seed variation and no model initialization, train, validation or test split, and no tuning seed (no tuning stage); the intervals come from a bootstrap over the four word pairs and do not cover other rules, other questions, other models or real agent loops; the arms are paired by question order, not independent draws.
- **Scope of the conclusion.** Two string-checkable rules among ten, factual questions and open requests, N = 5, one 4-bit 7B model.
- **A reminder repeats the checked rules by name.** The one-line reminder names exactly the two checked rules, while the full file repeats them among eight filler lines; the comparison is therefore favourable to the short reminder for these two rules and says nothing about other rules in the file.
- **Own answers as history.** If the model drifts early, its own drifted answers become examples; this feedback is part of the setting and differs between arms.
- **Four clusters.** Wide intervals; a 5 pp margin is hard to confirm.
- **Pre-registration.** Plan committed and pushed before the first final model run; hash in `experiment.yaml`.

- **Results-time caveats.** (1) The gate failed: the result says that this model does not drift in this setting, and nothing about how well a reminder repairs drift. (2) The 90-token limit cut a few poems and stories before the closing word. (3) Two simple rules, short answers, 40 turns; longer loops, more rules or noisier context may drift.

### 3.5 Findings registered
- **F-261 (inconclusive):** gate failed (no drift: 99.8% early, 100.0% late without reminders); C1 not confirmed; H1 not supported.
- **F-262 (exploratory):** reminders cost 126 against 637 tokens; the 3 misses were truncated poems or stories.

## 4. Paper draft

**Abstract.** Rules given once at the start of a long agent loop may fade. We gave a local 4-bit 7B model (Qwen2.5-7B-Instruct) a ten-line rules file with two checked rules (an opening word and a closing word) and ran 72 conversations of 40 turns (factual questions and open requests), with the rules once, a one-line reminder every 5 turns, or the whole file every 5 turns (2880 answers). Adherence without reminders was 99.8% early and 100.0% late, so the validity gate (a drop of at least 15 pp) failed and the test is uninformative; the reminders cost 126 and 637 tokens per conversation.

**Discussion.** The model kept the rules for 40 turns even when every second user turn pulled toward a free style, so reminders had nothing to repair; the only differences between the arms are the injected tokens. Because the gate failed, the test cannot say how well a short reminder repairs drift. The practical reading is narrow: for simple opening-word and closing-word rules in short answers, this model needs no reinjection within 40 turns.

**Conclusion.** H1 is not supported and the test is uninformative (gate failed): adherence 99.8% early and 100.0% late without reminders.



## 5. Relevance score

Both dates: 2026-12-29. Scored from scratch for this experiment against the rubric anchors, re-read before scoring (N: no equal-schedule comparison of a short reminder and the whole file found, 1.5; E: pre-registered but the gate failed, 1.0; R: pinned environment and one command, no clean-clone run, 3.0; A: a narrow usable observation, 2.0; C: live topic, 3.0). Hand computation: 0.25*1.5 + 0.25*1.0 + 0.15*3.0 + 0.10*1.25 + 0.15*2.0 + 0.10*3.0 = 0.375 + 0.250 + 0.450 + 0.125 + 0.300 + 0.300 = 1.800. ERS = **1.80** (N 1.5, E 1.0, R 3.0, T 1.25, A 2.0, C 3.0).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 1.5 | The two 2026-12-29 searches (snippet-level) found instruction drift within eight rounds (arXiv:2402.10962), drift that stabilizes and shifts down with goal reminders (arXiv:2510.07777) and a study of intervention timing and content (arXiv:2609.24532); none compares a short reminder with repeating the whole rules file at equal schedule on a small model: 1.5. |
| E evidence | 1.0 | A pre-registered design with a validity gate, but the gate failed (no drift: 99.8% early, 100.0% late without reminders), so C1 is not confirmed, C2 is trivially met and the test is uninformative; the design was hardened once and still hit the ceiling; one 4-bit model: 1.0. |
| R reproducibility | 3.0 | Pinned uv.lock, committed code, generated question orders and rules, plan pushed before the final run (commit c139fe06); one-command script; greedy decoding stable but not bit-deterministic across batches; 00:44:59 of summed run time (two smoke tests included); no clean-clone run and no third-party reproduction: 3.0. |
| T readiness | TRL 3 (T = 1.25) | TRL 3: a controlled test of one small model on synthetic conversations; not yet tried in a real agent loop. |
| A applicability | 2.0 | Gives builders of small local agents a usable observation (no drift in 40 turns for two simple rules, so reminders are unnecessary there) but no test of the reminder itself and no evidence beyond simple rules: 2.0. |
| C timeliness | 3.0 | Instruction drift and context reinjection in long agent loops are a live topic in 2026 (the references came from the two searches): 3.0. |

Search queries: "instruction drift long conversation reminder reinjection every N turns system prompt adherence multi-turn LLM rule following decay"; "repeating system prompt periodically vs short reminder token cost multi-turn instruction following small open models compliance over 40 turns".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: WARN

`tools/validate_ers.py` run on 2026-12-29: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000058 | 2.0 | 2.5 | 3.0 | 3 | 1.25 | 2.0 | 3.0 | 2.30 |
| E000061 | 2.0 | 2.5 | 3.0 | 3 | 1.25 | 1.0 | 4.0 | 2.25 |
| E000062 | 1.5 | 2.5 | 3.0 | 3 | 1.25 | 2.5 | 3.0 | 2.25 |
| E000063 | 2.0 | 2.0 | 3.0 | 3 | 1.25 | 2.5 | 3.0 | 2.25 |
| E000064 | 1.0 | 2.5 | 3.0 | 3 | 1.25 | 3.0 | 3.0 | 2.20 |
| **E000065 (this)** | 1.5 | 1.0 | 3.0 | 3 | 1.25 | 2.0 | 3.0 | 1.80 |

- WARN: R: sentence identical to E000058: "no clean-clone run and no third-party reproduction: 3.0...."  [+3 more previous experiments]

<!-- END:ers-validation -->

## 6. References
1. Measuring and Controlling Instruction (In)Stability in Language Model Dialogs (arXiv:2402.10962).
2. Drift No More? Context Equilibria in Multi-Turn LLM Interactions (arXiv:2510.07777).
3. Prompting Against Persona Drift: Comparing Intervention Timing and Content (arXiv:2609.24532).
4. E000058 (this repository).
