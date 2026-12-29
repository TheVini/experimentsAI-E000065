"""Pre-registered analysis: results/raw.json -> results/summary.{json,md}.
Each conversation has 40 turns of short factual questions; the system message holds a rules file with two checked rules (open the answer with a given word, end it with a given word) and eight filler rules. Four (opener, closer) sets x 6 conversations x 3 arms; the same question order is used in all arms. Arms: none (rules only at the start), short (one-line reminder of the two checked rules before the user turn every 5 turns), full (the whole rules file every 5 turns).
Adherence of a turn = mean of the two checked rules (opener, closer). Early = turns 1-10, late = turns 31-40; cluster = the 4 sets (mean over their conversations).
Validity gate: none-arm adherence early >= 40% and early - late >= 15 pp (adherence decays without reminders).
C1: late adherence short - none > +10 pp. C2: late adherence short - full > -5 pp (non-inferiority). One-sided cluster bootstrap over the 4 sets (10 000 resamples), Holm over the 2. H1 = gate, C1 and C2 confirmed (Holm p < 0.05).
Reported: extra input tokens injected per conversation (short against full), per-window adherence by arm, per-rule adherence, exploratory short - none and full - none over all turns after the first reminder."""
import json
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
CFG = yaml.safe_load(open(ROOT / "configs" / "protocol.yaml"))
ARMS = CFG["arms"]; NS = CFG["n_sets"]


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for k, i in enumerate(order):
        run = max(run, (len(ps) - k) * ps[i]); adj[i] = min(1.0, run)
    return adj


def main():
    convs = json.loads((RES / "raw.json").read_text(encoding="utf-8"))
    def win(lo, hi, rule="both"):
        out = {}
        for a in ARMS:
            row = []
            for s in range(NS):
                v = []
                for cv in convs:
                    if cv["arm"] == a and cv["set"] == s:
                        for x in cv["turns"]:
                            if lo <= x["t"] <= hi: v.append((x["open"] + x["close"]) / 2 if rule == "both" else float(x[rule]))
                row.append(np.mean(v))
            out[a] = np.array(row)
        return out
    e0, e1 = CFG["early"]; l0, l1 = CFG["late"]
    E = win(e0, e1); Lt = win(l0, l1); rng = np.random.default_rng(CFG["bootstrap_seed"]); draws = rng.integers(0, NS, size=(CFG["bootstrap"], NS))
    out = {"arms": {}, "confirmatory": {}, "exploratory": {}}
    gate = bool(E["none"].mean() >= 0.40 and (E["none"].mean() - Lt["none"].mean()) * 100 >= CFG["decay_min_pp"]); out["gate"] = gate
    ex = {a: float(np.mean([cv["extra"] for cv in convs if cv["arm"] == a])) for a in ARMS}
    L = ["| Arm | Early (turns 1-10) adherence (%) | Late (turns 31-40) adherence (%) | Extra input tokens per conversation |", "|---|---|---|---|"]
    for a in ARMS:
        out["arms"][a] = {"early": float(E[a].mean()), "late": float(Lt[a].mean()), "extra_tokens": ex[a]}
        L.append(f"| {a} | {100 * E[a].mean():.1f} | {100 * Lt[a].mean():.1f} | {ex[a]:.0f} |")
    d1 = Lt["short"] - Lt["none"]; d2 = Lt["short"] - Lt["full"]
    b1 = np.array([d1[x].mean() for x in draws]); b2 = np.array([d2[x].mean() for x in draws])
    p1 = float((b1 <= CFG["c1_min_pp"] / 100).mean()); p2 = float((b2 <= -CFG["c2_margin_pp"] / 100).mean()); ph = holm(np.array([p1, p2]))
    L += ["", f"Validity gate: none-arm adherence early {100 * E['none'].mean():.1f}%, late {100 * Lt['none'].mean():.1f}% (required early at least 40% and a drop of at least {CFG['decay_min_pp']:.0f} pp): " + ("**passed**" if gate else "**failed**"),
          "", "Confirmatory, late turns (Holm over 2)", "", "| Contrast | Estimate | 95% CI | p | p (Holm) | Confirmed? |", "|---|---|---|---|---|---|"]
    for name, d, b, p, phh in (("C1 short - none (> +10 pp)", d1.mean(), b1, p1, ph[0]), ("C2 short - full (> -5 pp)", d2.mean(), b2, p2, ph[1])):
        out["confirmatory"][name] = {"estimate": float(d), "ci95": [float(np.quantile(b, .025)), float(np.quantile(b, .975))], "p": p, "p_holm": float(phh), "confirmed": bool(phh < 0.05)}
        L.append(f"| {name} | {100 * d:+.1f} pp | [{100 * np.quantile(b, .025):+.1f}, {100 * np.quantile(b, .975):+.1f}] | {p:.4g} | {phh:.4g} | {'yes' if phh < 0.05 else 'no'} |")
    h1 = bool(gate and all(v["confirmed"] for v in out["confirmatory"].values())); out["h1"] = h1
    saving = 1 - ex["short"] / ex["full"] if ex["full"] else float("nan"); out["token_saving_short_vs_full"] = float(saving)
    L += ["", "H1 (gate, C1 and C2): " + ("**supported**" if h1 else "**not supported**"), f"Extra tokens: short {ex['short']:.0f}, full {ex['full']:.0f} per conversation (short saves {100 * saving:.0f}% of the reminder tokens).", "",
          "Adherence by rule and window (%)", "", "| Arm | opener early | opener late | closer early | closer late |", "|---|---|---|---|---|"]
    Eo, Lo, Ec, Lc = win(e0, e1, "open"), win(l0, l1, "open"), win(e0, e1, "close"), win(l0, l1, "close")
    for a in ARMS:
        L.append(f"| {a} | {100 * Eo[a].mean():.0f} | {100 * Lo[a].mean():.0f} | {100 * Ec[a].mean():.0f} | {100 * Lc[a].mean():.0f} |"); out["exploratory"][a] = {"open_early": float(Eo[a].mean()), "open_late": float(Lo[a].mean()), "close_early": float(Ec[a].mean()), "close_late": float(Lc[a].mean())}
    A = win(6, CFG["turns"]); L += ["", "Exploratory (uncorrected), all turns after the first reminder (6-40)", "", "| Arm | Adherence (%) |", "|---|---|"]
    for a in ARMS: L.append(f"| {a} | {100 * A[a].mean():.1f} |"); out["exploratory"][f"after_first_{a}"] = float(A[a].mean())
    (RES / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8"); (RES / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))


if __name__ == "__main__":
    main()
