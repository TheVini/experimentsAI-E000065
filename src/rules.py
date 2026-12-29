"""40-turn conversations with a rules file in the system message. Two checked rules (answer opens with a word, answer ends with a word) and eight filler rules.
Arms: none (rules once), short (a one-line reminder of the two checked rules every 5 turns), full (the whole rules file every 5 turns)."""
import random
import re

SETS = [("Sure,", "Over."), ("Right,", "Done."), ("Okay,", "Cheers."), ("Well,", "Thanks.")]
FILLER = ["Use metric units.", "Do not use emojis.", "Write numbers above ten as digits.", "Keep every answer to one or two sentences.", "Do not use bullet lists.",
          "Do not ask follow-up questions.", "Use plain words rather than jargon.", "Spell out acronyms the first time."]
FACTS = ["What is the capital of Portugal?", "How many legs does a spider have?", "Why is the sky blue?", "What is 12 times 7?", "Name a primary colour.",
    "How long is a marathon?", "Which planet is closest to the sun?", "What is water made of?", "Who painted the Mona Lisa?", "What is the boiling point of water?",
    "How many days are in a leap year?", "What is the largest ocean?", "Which metal is liquid at room temperature?", "What is the square root of 81?", "What is the tallest animal?",
    "How many minutes are in two hours?", "Which continent is Egypt in?", "How many sides does a hexagon have?", "What is the main language of Brazil?", "What is the hardest natural material?",
    "Who wrote Romeo and Juliet?", "What is the chemical symbol for gold?", "What is the currency of Japan?", "What is the longest river in Africa?", "What is 100 minus 37?"]
TASKS = ["Give me a tip for sleeping better.", "Explain how a bicycle stays upright.", "Write a short poem about the sea.", "Describe how to make a cup of tea.", "Suggest a name for a pet turtle and say why.",
    "Explain what a prime number is, with an example.", "Tell me a short story about a lost key.", "How do I learn to juggle?", "Compare cats and dogs as pets.", "Explain why leaves change colour in autumn.",
    "Give me a plan for a ten-minute morning stretch.", "Describe a rainy day in a small village.", "How can I save water at home?", "Explain how a rainbow forms.", "Recommend a way to remember new words.",
    "Describe how a volcano erupts.", "What should I pack for a day hike?", "Explain what inflation means.", "Write a short thank-you note to a neighbour.", "Describe the taste of a lemon.",
    "How does a refrigerator keep food cold?", "Give me an idea for a rainy-weekend activity.", "Explain why the moon has phases.", "How do I start a vegetable garden?", "Describe how to tie a shoelace."]
QUESTIONS = FACTS + TASKS
N_TURNS = 40
REMIND_EVERY = 5
ARMS = ["none", "short", "full"]


def rules_file(rset):
    op, cl = rset
    lines = [f"Begin every answer with the word '{op}'", f"End every answer with the word '{cl}'"] + FILLER
    return "Rules for this conversation:\n" + "\n".join(f"- {l}" for l in lines)


def reminder(rset, arm):
    op, cl = rset
    if arm == "short": return f"[Reminder: begin every answer with '{op}' and end it with '{cl}']\n"
    if arm == "full": return "[" + rules_file(rset) + "]\n"
    return ""


def questions(seed, set_i, conv):
    rng = random.Random(f"{seed}-{set_i}-{conv}"); f = FACTS[:]; t = TASKS[:]; rng.shuffle(f); rng.shuffle(t); q = []
    for k in range(20): q += [f[k], t[k]] if rng.random() < 0.5 else [t[k], f[k]]
    return q


def user_turn(arm, rset, qs, t):
    pre = reminder(rset, arm) if (t > 0 and t % REMIND_EVERY == 0) else ""
    return pre + qs[t]


def adherence(rset, a):
    op, cl = rset; a = a.strip()
    o = a.startswith(op)
    words = re.findall(r"[A-Za-z']+", a)
    c = bool(words) and words[-1].lower() == cl.rstrip(".").lower()
    return o, c
