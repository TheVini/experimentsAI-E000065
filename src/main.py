"""E000065: periodic rule reminders in a 40-turn conversation: rule adherence of a local 7B model."""
import argparse, json, time
from pathlib import Path

import yaml

from . import runlog
from .rules import SETS, adherence, questions, rules_file, user_turn

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load(open(ROOT / "configs" / "protocol.yaml"))


def run(stage):
    from .llm import load, chat_msgs
    info = runlog.start_info(); t0 = time.time()
    nsets = CFG["n_sets"]; nconv = CFG["convs_per_set"]; turns = CFG["turns"]
    if stage == "smoke": nconv, turns = 1, 40
    llm = load(max_len=CFG["max_len"]); tk = llm.get_tokenizer()
    convs = []
    for arm in CFG["arms"]:
        for s in range(nsets):
            for c in range(nconv):
                convs.append({"arm": arm, "set": s, "conv": c, "qs": questions(CFG["probe_seed"], s, c), "msgs": [{"role": "system", "content": rules_file(SETS[s])}], "extra": 0, "turns": []})
    for t in range(turns):
        for cv in convs:
            u = user_turn(cv["arm"], SETS[cv["set"]], cv["qs"], t)
            cv["extra"] += len(tk.encode(u)) - len(tk.encode(cv["qs"][t])); cv["msgs"].append({"role": "user", "content": u})
        ans = chat_msgs(llm, [cv["msgs"] for cv in convs], CFG["max_new_tokens"])
        for cv, a in zip(convs, ans):
            o, c = adherence(SETS[cv["set"]], a); cv["turns"].append({"t": t + 1, "open": o, "close": c, "answer": a}); cv["msgs"].append({"role": "assistant", "content": a})
        print("turn", t + 1, round(time.time() - t0), "s", flush=True)
    out = ROOT / "results" / ("smoke.json" if stage == "smoke" else "raw.json"); out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps([{k: v for k, v in cv.items() if k not in ("msgs", "qs")} for cv in convs]), encoding="utf-8")
    runlog.write({**info, "stage": stage, "prompts": len(convs) * turns, "duration_s": round(time.time() - t0, 1), "model": "Qwen/Qwen2.5-7B-Instruct-AWQ"})
    for arm in CFG["arms"]:
        cs = [cv for cv in convs if cv["arm"] == arm]
        for lo, hi in ((1, min(10, turns)), (max(1, turns - 9), turns)):
            v = [(x["open"] + x["close"]) / 2 for cv in cs for x in cv["turns"] if lo <= x["t"] <= hi]
            print(arm, f"turns {lo}-{hi}", "adherence", round(100 * sum(v) / len(v), 1), "extra tokens", round(sum(cv["extra"] for cv in cs) / len(cs)))
    print("done", stage, round(time.time() - t0), "s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", choices=["smoke", "final"], required=True)
    run(ap.parse_args().stage)
