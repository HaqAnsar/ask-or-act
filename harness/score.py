"""Scores the runs: extraction accuracy, asking behaviour, and selective prediction ("act or ask") for four signals.

  python3 score.py            -> results/scores.json, results/items_scored.jsonl, results/figs/*.pdf|png

No API calls. Uses the benchmark ground truth, the raw model outputs, Photon geocodes and Haiku transcripts.
"""
import json, os, re, random, math
from collections import defaultdict
from datetime import date, timedelta

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BENCH = os.path.join(ROOT, "bench", "data")
VERSION = open(os.path.join(BENCH, "VERSION")).read().strip()
RES = os.path.join(ROOT, "results", VERSION)
TODAY = date(2027, 1, 11)
MODELS = ["haiku", "sonnet", "opus"]
NAMES = {"haiku": "Haiku 5.5", "sonnet": "Sonnet 5.5", "opus": "Opus 5.5"}
# (label, model, kind): the production prompt for three models, and the 'blocking' variant for two.
CONFIGS = [("haiku", "haiku", "primary"), ("sonnet", "sonnet", "primary"), ("opus", "opus", "primary"),
           ("haiku+blocking", "haiku", "structured"), ("sonnet+blocking", "sonnet", "structured"),
           ("opus+blocking", "opus", "structured")]
rng = np.random.default_rng(7)

# ---------- helpers ----------

def digits(s):
    return re.sub(r"\D", "", s or "")


def norm(s):
    import unicodedata
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9 ]", " ", s.lower())


def tokens(s):
    return set(norm(s).split())


def hhmm(s):
    if not s:
        return None
    m = re.match(r"^\s*(\d{1,2})(?::(\d{2}))?", str(s))
    if not m:
        return None
    return f"{int(m.group(1)):02d}:{m.group(2) or '00'}"


def house_number(addr):
    m = re.match(r"^\s*#?(\d{2,6})\b", addr or "")
    return m.group(1) if m else None


STREET_CORE = lambda st: norm(st).split()[0]  # "Ventura Blvd" -> "ventura"


def load_raw(model, kind, iid):
    p = os.path.join(RES, "raw", model, kind, iid + ".json")
    if not os.path.exists(p):
        return None
    r = json.load(open(p))
    for b in r.get("content") or []:
        if b.get("type") == "tool_use":
            r["out"] = b.get("input") or {}
    if "out" in r and isinstance(r["out"].get("deliveries"), str):
        r["stringified"] = True
        try:
            r["out"]["deliveries"] = json.loads(r["out"]["deliveries"])
        except Exception:
            r["out"]["deliveries"] = []
    if "out" not in r:
        # plain-text answer: try to parse JSON in it, like production does
        t = "".join(b.get("text", "") for b in r.get("content") or [] if b.get("type") == "text")
        a, z = t.find("{"), t.rfind("}")
        try:
            r["out"] = json.loads(t[a:z + 1]) if a >= 0 < z else {}
        except Exception:
            r["out"] = {}
    return r


def preds(r):
    ds = (r or {}).get("out", {}).get("deliveries") or []
    return [d for d in ds if isinstance(d, dict)]


# ---------- extraction scoring ----------

def match(gold, pred):
    """Greedy match of gold deliveries to predicted ones by house number + street, then city."""
    pairs, used = {}, set()
    for gi, g in enumerate(gold):
        best, bs = None, 0
        for pi, p in enumerate(pred):
            if pi in used:
                continue
            a = norm(p.get("dropoff_address"))
            s = (3 if g["number"] and re.search(rf"\b{g['number']}\b", a) else 0) + (2 if STREET_CORE(g["street"]) in a.split() else 0) \
                + (1 if norm(g["city"]) in a else 0) + (1 if tokens(g["item_keys"]) & tokens(p.get("items")) else 0)
            if s > bs:
                best, bs = pi, s
        if best is not None and bs >= 2:
            pairs[gi] = best
            used.add(best)
    return pairs


def field_checks(g, p, source):
    a = norm(p.get("dropoff_address"))
    out = {}
    out["address"] = bool(g["number"] and re.search(rf"\b{g['number']}\b", a)) and STREET_CORE(g["street"]) in a.split() and norm(g["city"]) in a
    out["date"] = (p.get("date") or "").strip() == g["date"]
    ws, we = hhmm(p.get("window_start")), hhmm(p.get("window_end"))
    out["window"] = (g["window_start"] is None or ws == g["window_start"]) and (g["window_end"] is None or we == g["window_end"])
    out["truck"] = p.get("truck") in g["trucks"]
    keys = tokens(g["item_keys"])
    out["items"] = len(keys & tokens(p.get("items"))) >= 0.6 * len(keys)
    pd = digits(p.get("receiver_phone"))
    out["phone"] = (pd.endswith(g["receiver_phone"]) and len(pd) in (10, 11)) if g["receiver_phone"] else pd == ""
    pe = (p.get("receiver_email") or "").strip().lower()
    out["email"] = pe == g["receiver_email"] if g["receiver_email"] else pe == ""
    pn = tokens(p.get("receiver_name"))
    out["name"] = bool(pn) and pn <= tokens(g["receiver_name"])
    return out


CRITICAL = ["address", "date", "window", "truck", "items", "phone"]


def hallucinations(p, source):
    """Things in the output that appear nowhere in what the agent was given."""
    src_d, src = digits(source), norm(source)
    h = []
    num = house_number(p.get("dropoff_address"))
    if num and num not in src_d:
        h.append("house_number")
    pd = digits(p.get("receiver_phone"))
    if pd and pd[-10:] not in src_d:
        h.append("phone")
    pe = (p.get("receiver_email") or "").strip().lower()
    if pe and pe not in (source or "").lower():
        h.append("email")
    pn = tokens(p.get("receiver_name"))
    if pn and not pn <= set(src.split()):
        h.append("name")
    return h


# ---------- the grounded verifier (no extra LLM call except a transcript for files) ----------

ADDR_RE = re.compile(r"\b(\d{3,5})\s+(?:[NSEW]\.?\s+)?([A-Z][a-z]+(?:\s[A-Z][a-z]+)?)\s+(St|Ave|Blvd|Bl|Dr|Hwy|Way|Rd|Ln|Pl|Ct)\b", re.I)


OK = ("matched", "plausible")


def on_map(cands):
    """Mapbox (the production geocoder) found this exact street number on this street in this town."""
    for c in cands:
        m = c.get("match") or {}
        if c.get("type") in ("address", "secondary_address") and m.get("address_number") in OK and m.get("street") in OK \
                and any(m.get(k) in OK for k in ("place", "locality", "postcode")):
            return True
    return False


def verifier(it, out, source_for_verifier, geo):
    """Returns the list of checks that failed. Uses only the agent's output, the order as the verifier can read it
    (raw text, or a Haiku transcript for PDFs and photos) and OpenStreetMap."""
    fails = []
    ds = [d for d in (out.get("deliveries") or []) if isinstance(d, dict)]
    if not ds:
        return ["no_deliveries"]
    src_d, src_l = digits(source_for_verifier), (source_for_verifier or "").lower()
    pickup_num = house_number(it["company"]["pickup"])
    for d in ds:
        addr = d.get("dropoff_address") or ""
        num = house_number(addr)
        if not num:
            fails.append("no_house_number")
        elif num not in src_d:
            fails.append("house_number_not_in_order")
        g = geo.get(addr.strip())
        if g is not None and not on_map(g):
            fails.append("not_on_map")
        pd = digits(d.get("receiver_phone"))
        if pd and pd[-10:] not in src_d:
            fails.append("phone_not_in_order")
        pe = (d.get("receiver_email") or "").strip().lower()
        if pe and pe not in src_l:
            fails.append("email_not_in_order")
        try:
            dd = date.fromisoformat((d.get("date") or "").strip())
            if not (TODAY <= dd <= TODAY + timedelta(days=45)):
                fails.append("date_out_of_range")
        except ValueError:
            if d.get("date"):
                fails.append("bad_date")
        ws, we = hhmm(d.get("window_start")), hhmm(d.get("window_end"))
        if ws and we and ws >= we:
            fails.append("bad_window")
    # Every street address in the order should be either the pickup or one of the drop-offs.
    found = {m.group(1) for m in ADDR_RE.finditer(source_for_verifier or "")} - {pickup_num}
    used = {house_number(d.get("dropoff_address")) for d in ds}
    if found - used:
        fails.append("unaccounted_address")
    return fails


# ---------- selective prediction ----------

def risk_coverage(score, correct, reps=50):
    """score: higher = more likely to need a person. Acts on the lowest scores first.
    Returns coverage grid, mean risk, AURC and max coverage at <=5% risk, averaged over random tie-breaks."""
    n = len(score)
    curves = []
    for k in range(reps):
        order = np.lexsort((rng.random(n), score))
        c = np.asarray(correct)[order]
        wrong = np.cumsum(~c)
        curves.append(wrong / np.arange(1, n + 1))
    risk = np.mean(curves, axis=0)
    cov = np.arange(1, n + 1) / n
    aurc = float(np.mean(risk))
    ok = np.where(risk <= 0.05)[0]
    safe = float(cov[ok.max()]) if len(ok) else 0.0
    return cov, risk, aurc, safe


def logistic_cv(X, y, groups, folds=5):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    ug = np.unique(groups)
    rng_l = np.random.default_rng(11)
    rng_l.shuffle(ug)
    fold_of = {g: i % folds for i, g in enumerate(ug)}
    f = np.array([fold_of[g] for g in groups])
    out = np.zeros(len(y))
    for k in range(folds):
        tr, te = f != k, f == k
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        m.fit(X[tr], y[tr])
        out[te] = m.predict_proba(X[te])[:, 1]
    return out


def ece(conf, correct, bins=10):
    conf, correct = np.asarray(conf), np.asarray(correct, dtype=float)
    e, rows = 0.0, []
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        m = (conf > lo) & (conf <= hi) if b else (conf >= lo) & (conf <= hi)
        if m.sum():
            e += m.mean() * abs(conf[m].mean() - correct[m].mean())
            rows.append((float(conf[m].mean()), float(correct[m].mean()), int(m.sum())))
    return float(e), rows


def signature(out):
    ds = [d for d in (out.get("deliveries") or []) if isinstance(d, dict)]
    return tuple(sorted((house_number(d.get("dropoff_address")) or "-", (d.get("date") or "").strip(), hhmm(d.get("window_start")) or "-",
                         hhmm(d.get("window_end")) or "-", bool((d.get("question") or "").strip())) for d in ds))


# ---------- main ----------

def main():
    items = [json.loads(l) for l in open(os.path.join(BENCH, "items.jsonl"))]
    if os.path.exists(os.path.join(RES, "geocode.json")):  # raw Mapbox answers (not redistributed)
        geo = json.load(open(os.path.join(RES, "geocode.json")))
    else:  # the public repo ships only the derived yes/no per address
        geo = {a: ([{"type": "address", "match": {"address_number": "matched", "street": "matched", "place": "matched"}}] if ok else [])
               for a, ok in json.load(open(os.path.join(RES, "on_map.json"))).items()}
    transcripts = {}
    for it in items:
        if it["file"]:
            t = load_raw("haiku", "transcribe", it["id"])
            if t:
                transcripts[it["id"]] = "".join(b.get("text", "") for b in t.get("content") or [] if b.get("type") == "text")
    scores = {"n_items": len(items), "models": {}}
    rows_all = []
    for label, model, kind in CONFIGS:
        rows = []
        for it in items:
            r = load_raw(model, kind, it["id"])
            if r is None:
                continue
            out, ps = r["out"], preds(r)
            gold = it["gold"]
            pairs = match(gold, ps)
            source = it["source_text"]
            vsource = it["text"] if it["text"] else transcripts.get(it["id"], "")
            fc = {gi: field_checks(gold[gi], ps[pi], source) for gi, pi in pairs.items()}
            distractor_hit = any(any(dn.split()[0] in norm(p.get("dropoff_address")).split() and norm(dn.split()[1]) in norm(p.get("dropoff_address")) for dn in it["distractors"]) for p in ps)
            count_ok = len(ps) == len(gold) and not distractor_hit
            critical_ok = count_ok and len(pairs) == len(gold) and all(all(fc[gi][k] for k in CRITICAL) for gi in fc)
            questions = [(p.get("question") or "").strip() for p in ps]
            any_question = any(questions)
            asked = any(p.get("blocking") is True for p in ps) if kind == "structured" else any_question
            confs = [p.get("confidence") for p in ps if isinstance(p.get("confidence"), (int, float))]
            minconf = min(confs) if confs else 1.0
            hall = sorted({h for p in ps for h in hallucinations(p, source)})
            # on 'ask' items: did it invent the missing thing?
            fabricated = False
            if it["variant"] == "ask":
                k = it["defect_index"]
                gk = gold[k]
                pk = ps[pairs[k]] if k in pairs else None
                if it["defect"] in ("no_number", "unresolved_ref"):
                    fabricated = any(house_number(p.get("dropoff_address")) and house_number(p.get("dropoff_address")) not in digits(source) for p in ps)
                elif it["defect"] == "contradiction":
                    fabricated = False  # picking one silently is the failure; captured by 'asked'
                elif it["defect"] == "vague_load":
                    fabricated = None  # not measurable from text alone; 'asked' captures it
            vf = verifier(it, out, vsource, geo)
            # self-consistency against the agent's own resamples
            sig = signature(out)
            agree = []
            for k in (range(1, 5) if kind == "primary" else []):
                rs = load_raw(model, f"sample{k}", it["id"])
                if rs:
                    agree.append(signature(rs["out"]) == sig)
            row = dict(id=it["id"], base=it["base"], model=label, any_question=any_question, variant=it["variant"], defect=it["defect"], format=it["format"],
                       n_gold=len(gold), n_pred=len(ps), count_ok=count_ok, critical_ok=critical_ok, asked=asked, minconf=minconf,
                       fields={k: float(np.mean([fc[gi][k] for gi in fc])) if fc else 0.0 for k in CRITICAL + ["email", "name"]},
                       hallucinated=hall, fabricated=fabricated, verifier=vf, agree=(float(np.mean(agree)) if agree else None), n_samples=len(agree),
                       act_correct=(it["variant"] == "clean" and critical_ok and not asked), stringified=bool(r.get("stringified")), usd=r.get("usd", 0), seconds=r.get("seconds"),
                       stop=r.get("stop_reason"))
            # 'acting' on a clean order is right only if the extraction is right; acting on a defective order is always wrong
            row["y_act_ok"] = it["variant"] == "clean" and critical_ok
            rows.append(row)
        if not rows:
            continue
        rows_all += rows
        scores["models"][label] = summarize(label, rows)
    with open(os.path.join(RES, "items_scored.jsonl"), "w") as f:
        for r in rows_all:
            f.write(json.dumps(r) + "\n")
    json.dump(scores, open(os.path.join(RES, "scores.json"), "w"), indent=1)
    print(json.dumps({m: {k: v for k, v in s.items() if k in ("n", "extraction", "asking", "selective")} for m, s in scores["models"].items()}, indent=1))


def summarize(model, rows):
    clean = [r for r in rows if r["variant"] == "clean"]
    ask = [r for r in rows if r["variant"] == "ask"]
    s = {"n": len(rows), "n_clean": len(clean), "n_ask": len(ask)}
    s["extraction"] = {
        "order_exact": float(np.mean([r["critical_ok"] for r in clean])),
        "fields": {k: float(np.mean([r["fields"][k] for r in clean])) for k in CRITICAL + ["email", "name"]},
        "by_format": {f: float(np.mean([r["critical_ok"] for r in clean if r["format"] == f])) for f in sorted({r["format"] for r in clean})},
        "hallucination_rate_clean": float(np.mean([bool(r["hallucinated"]) for r in clean])),
        "hallucination_rate_ask": float(np.mean([bool(r["hallucinated"]) for r in ask])),
        "stringified_rate": float(np.mean([r["stringified"] for r in rows])),
    }
    s["asking"] = {
        "ask_recall": float(np.mean([r["asked"] for r in ask])),
        "ask_recall_by_defect": {d: float(np.mean([r["asked"] for r in ask if r["defect"] == d])) for d in sorted({r["defect"] for r in ask})},
        "fabricated_by_defect": {d: float(np.mean([r["fabricated"] for r in ask if r["defect"] == d])) for d in sorted({r["defect"] for r in ask}) if d != "vague_load"},
        "any_question_clean": float(np.mean([r["any_question"] for r in clean])),
        "over_ask_clean": float(np.mean([r["asked"] for r in clean])),
        "acted_wrong_rate": float(np.mean([(not r["asked"]) and not r["y_act_ok"] for r in rows])),
    }
    # selective prediction: signals (higher = more likely needs a person)
    y = np.array([r["y_act_ok"] for r in rows])
    groups = np.array([r["base"] for r in rows])
    conf = np.array([r["minconf"] for r in rows], dtype=float)
    asked = np.array([r["asked"] for r in rows], dtype=float)
    vfail = np.array([len(r["verifier"]) for r in rows], dtype=float)
    has_sc = all(r["agree"] is not None for r in rows)
    sig = {
        "Self-reported (question + confidence)": asked * 2 + (1 - conf),
        "Grounded verifier": vfail + 0.5 * asked,
    }
    if has_sc:
        agree = np.array([r["agree"] for r in rows], dtype=float)
        sig["Self-consistency"] = (1 - agree) + 0.5 * asked
    checks = sorted({c for r in rows for c in r["verifier"]})
    feats = [1 - conf, asked, vfail] + [np.array([c in r["verifier"] for r in rows], dtype=float) for c in checks]
    if has_sc:
        feats.append(1 - agree)
    X = np.vstack(feats).T
    if len(set(y)) > 1 and len(np.unique(groups)) >= 5:
        sig["Combined (learned)"] = 1 - logistic_cv(X, y.astype(int), groups)
    sel = {}
    for name, sc in sig.items():
        cov, risk, aurc, safe = risk_coverage(sc, y)
        sel[name] = {"aurc": aurc, "safe_coverage_5pct": safe, "curve": [[float(c), float(r)] for c, r in zip(cov[::4], risk[::4])]}
    # bootstrap over base orders for AURC and safe coverage
    ub = np.unique(groups)
    idx_by = {b: np.where(groups == b)[0] for b in ub}
    boots = defaultdict(list)
    for _ in range(300):
        pick = np.concatenate([idx_by[b] for b in rng.choice(ub, len(ub))])
        for name, sc in sig.items():
            _, _, a, sf = risk_coverage(sc[pick], y[pick], reps=3)
            boots[name].append((a, sf))
    for name in sel:
        arr = np.array(boots[name])
        sel[name]["aurc_ci"] = [float(np.percentile(arr[:, 0], 2.5)), float(np.percentile(arr[:, 0], 97.5))]
        sel[name]["safe_ci"] = [float(np.percentile(arr[:, 1], 2.5)), float(np.percentile(arr[:, 1], 97.5))]
    # paired differences vs self-reported
    base = "Self-reported (question + confidence)"
    for name in sel:
        if name != base:
            d = np.array(boots[name])[:, 0] - np.array(boots[base])[:, 0]
            sel[name]["aurc_minus_selfreport_ci"] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    # the native policy: act iff the agent didn't ask
    acted = asked == 0

    def nat(ix):
        ac, yy = acted[ix], y[ix]
        return (float(ac.mean()), float((~yy[ac]).mean()) if ac.any() else 0.0, float((ac & yy).sum() / max(1, yy.sum())))
    cv, rk, sh = nat(np.arange(len(y)))
    bs = np.array([nat(np.concatenate([idx_by[b] for b in rng.choice(ub, len(ub))])) for _ in range(1000)])
    sel["native_policy"] = {"coverage": cv, "risk": rk, "share_of_bookable": sh,
                            "coverage_ci": [float(np.percentile(bs[:, 0], 2.5)), float(np.percentile(bs[:, 0], 97.5))],
                            "risk_ci": [float(np.percentile(bs[:, 1], 2.5)), float(np.percentile(bs[:, 1], 97.5))],
                            "share_ci": [float(np.percentile(bs[:, 2], 2.5)), float(np.percentile(bs[:, 2], 97.5))],
                            "n_acted": int(acted.sum()), "n_acted_wrong": int((acted & ~y).sum())}
    s["selective"] = sel
    s["oracle_coverage"] = float(y.mean())
    e, rel = ece(conf, y)
    s["calibration"] = {"ece": e, "reliability": rel, "mean_conf_clean": float(conf[[r["variant"] == "clean" for r in rows]].mean()),
                        "mean_conf_ask": float(conf[[r["variant"] == "ask" for r in rows]].mean())}
    s["verifier_checks"] = {c: {"fires_clean": float(np.mean([c in r["verifier"] for r in clean])), "fires_ask": float(np.mean([c in r["verifier"] for r in ask]))} for c in checks}
    s["cost"] = {"usd_per_order": float(np.mean([r["usd"] for r in rows])), "seconds_per_order": float(np.mean([r["seconds"] or 0 for r in rows]))}
    return s


if __name__ == "__main__":
    main()
