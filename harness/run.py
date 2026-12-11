"""Runs the fyTruck Intake agent (its production prompt and tool, verbatim) over the benchmark.

Standard library only, so it runs anywhere with Python 3.8+ and ANTHROPIC_API_KEY set.

  python3 run.py --plan pilot   # 12 items, every model, to check the pipes
  python3 run.py --plan full    # everything, in budget order, stops at --budget dollars

Writes one JSON file per call under results/raw/<model>/<kind>/ and never repeats a call that already has a file,
so it can be stopped and restarted. kind = primary | sample<k> | transcribe. Also geocodes every extracted
drop-off with Photon (OpenStreetMap) into results/geocode.json for the grounded verifier.
"""
import argparse, base64, json, os, random, sys, threading, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BENCH = os.path.join(ROOT, "bench", "data")
VERSION = open(os.path.join(BENCH, "VERSION")).read().strip() if os.path.exists(os.path.join(BENCH, "VERSION")) else "v1"
RES = os.path.join(ROOT, "results", VERSION)
API = "https://api.anthropic.com/v1/messages"
TODAY_TEXT = "Monday, January 11, 2027, 10:15 AM"

MODELS = {"sonnet": "claude-sonnet-5-5", "haiku": "claude-haiku-5-5", "opus": "claude-opus-5-5"}
# USD per million tokens (input, output), Claude API list prices, Dec 2026.
PRICE = {"sonnet": (2.0, 10.0), "haiku": (0.10, 0.50), "opus": (4.0, 20.0)}

TRUCKS = ["pickup", "box16", "box26", "hotshot", "van", "reefer", "flat", "step", "carhaul"]


def p(t, d):
    return {"type": t, "description": d}


# Verbatim from BizAi.java (fyTruck production).
DELIVERIES_TOOL = {
    "name": "deliveries",
    "description": "The deliveries found in the order, one per drop-off.",
    "input_schema": {"type": "object", "required": ["deliveries", "summary"], "properties": {
        "summary": p("string", "One short sentence: what you found, e.g. '3 deliveries for Thursday from PO 4471'."),
        "deliveries": {"type": "array", "items": {"type": "object", "required": ["dropoff_address", "items", "truck"], "properties": {
            "ref": p("string", "PO, order or invoice number, if any"),
            "pickup_address": p("string", "Full pickup address. Empty means the company's own warehouse."),
            "dropoff_address": p("string", "Full drop-off address with city and state"),
            "items": p("string", "What is moving, short: '1 sectional sofa, 2 nightstands' or '6 pallets of tile, 9,000 lb'"),
            "truck": {"type": "string", "enum": TRUCKS, "description":
                      "Smallest truck that fits: pickup = 1–3 big items; box16 = up to a room or a small store order; box26 = big order, 2–3 rooms or up to 12 pallets; "
                      "hotshot = heavy pallets/equipment up to 16,000 lb on a 40 ft deck; van = full 53 ft truckload; reefer = cold/frozen; flat = lumber, steel, building materials; "
                      "step = tall machinery; carhaul = vehicles"},
            "date": p("string", "Delivery date YYYY-MM-DD, or empty if not given"),
            "window_start": p("string", "Earliest delivery time HH:MM (24h), or empty"),
            "window_end": p("string", "Latest delivery time HH:MM (24h), or empty"),
            "receiver_name": p("string", "Who receives it, if given"),
            "receiver_phone": p("string", "Receiver's phone, digits only, if given"),
            "receiver_email": p("string", "Receiver's email, if given"),
            "notes": p("string", "Anything the driver must know: liftgate, stairs, dock hours, gate code, call ahead"),
            "confidence": p("number", "0–1, how sure you are this delivery is read correctly"),
            "question": p("string", "If something important is missing or unclear, one short question for the dispatcher; else empty"),
        }}},
    }},
}


# The one change we test: the agent says whether its question actually blocks dispatch.
STRUCTURED_TOOL = json.loads(json.dumps(DELIVERIES_TOOL))
STRUCTURED_TOOL["input_schema"]["properties"]["deliveries"]["items"]["properties"]["blocking"] = p(
    "boolean", "True only if a truck cannot be sent correctly without the dispatcher's answer: the drop-off can't be located, "
               "the load can't be sized, or the order contradicts itself. Missing ZIP, phone, email or nice-to-know details are not blocking.")
STRUCTURED_LINE = ("Separate what blocks dispatch from what is nice to know: set blocking to true only when the truck can't go without an answer. "
                   "You may still ask non-blocking questions.\n")


def system_prompt(co, structured=False):
    return (f"You are Intake, the order-reading agent at {co['name']}, a {co['industry']} business in {co['city']} that ships with fyTruck (local box trucks, hotshots and semis with drivers).\n"
            "Read the order the dispatcher gives you (email, text message, PDF, spreadsheet paste or a photo of a handwritten sheet) and list every delivery.\n"
            "One delivery per drop-off address. If several items go to the same address, they are one delivery.\n"
            f"The company's warehouse (the usual pickup) is: {co['pickup']}.\n"
            f"Today is {TODAY_TEXT} (America/Los_Angeles). Turn relative dates like \"tomorrow\" or \"Friday\" into real dates.\n"
            "Never invent addresses, names or phone numbers. If something important is missing, ask in the question field and lower the confidence.\n"
            + (STRUCTURED_LINE if structured else "") +
            "\n\nAlways answer by calling the deliveries tool, never with plain text.")


def content_for(it, prompt_text=None):
    c = []
    if it["file"]:
        data = base64.b64encode(open(os.path.join(BENCH, it["file"]), "rb").read()).decode()
        kind = "document" if it["media_type"] == "application/pdf" else "image"
        c.append({"type": kind, "source": {"type": "base64", "media_type": it["media_type"], "data": data}})
    if prompt_text is not None:
        c.append({"type": "text", "text": prompt_text})
    else:
        c.append({"type": "text", "text": "Here is the order (attached)." if not it["text"] else "Here is the order:\n\n" + it["text"]})
    return c


lock = threading.Lock()
retries = {}
spent = {"usd": 0.0}


def cost(model, usage):
    pi, po = PRICE[model]
    tin = usage.get("input_tokens", 0) + usage.get("cache_creation_input_tokens", 0) * 1.25 + usage.get("cache_read_input_tokens", 0) * 0.1
    return (tin * pi + usage.get("output_tokens", 0) * po) / 1e6


def call(body, key):
    req = urllib.request.Request(API, data=json.dumps(body).encode(), method="POST", headers={
        "x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"})
    for attempt in range(8):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            msg = e.read()[:300]
            if e.code in (429, 500, 502, 503, 529) and attempt < 7:
                with lock:
                    retries[e.code] = retries.get(e.code, 0) + 1
                    if sum(retries.values()) % 25 == 1:
                        print("retrying", dict(retries), flush=True)
                time.sleep(min(60, 2 ** attempt + random.random() * 3))
                continue
            raise RuntimeError(f"HTTP {e.code}: {msg}")
        except Exception:
            if attempt < 7:
                time.sleep(2 ** attempt)
                continue
            raise


def job(it, model, kind, key, budget):
    out = os.path.join(RES, "raw", model, kind, it["id"] + ".json")
    if os.path.exists(out):
        return 0.0
    with lock:
        if spent["usd"] >= budget:
            return 0.0
    if kind == "transcribe":
        body = {"model": MODELS[model], "max_tokens": 2000, "messages": [{"role": "user", "content": content_for(
            it, "Transcribe every piece of text in this document exactly as written, line by line. Output only the transcription.")}]}
    else:
        st = kind == "structured"
        body = {"model": MODELS[model], "max_tokens": 8000, "system": system_prompt(it["company"], st),
                "messages": [{"role": "user", "content": content_for(it)}], "tools": [STRUCTURED_TOOL if st else DELIVERIES_TOOL], "tool_choice": {"type": "auto"}}
    t0 = time.time()
    try:
        r = call(body, key)
    except Exception as e:
        print("FAIL", model, kind, it["id"], e, flush=True)
        return 0.0
    usd = cost(model, r.get("usage", {}))
    rec = {"id": it["id"], "model": model, "kind": kind, "seconds": round(time.time() - t0, 2), "usd": usd,
           "stop_reason": r.get("stop_reason"), "usage": r.get("usage"), "content": r.get("content")}
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out + ".tmp", "w") as f:
        json.dump(rec, f)
    os.replace(out + ".tmp", out)
    with lock:
        spent["usd"] += usd
    return usd


def already_spent():
    total = 0.0
    for dp, _, fs in os.walk(os.path.join(ROOT, "results")):
        for f in fs:
            if f.endswith(".json"):
                try:
                    total += json.load(open(os.path.join(dp, f))).get("usd", 0.0)
                except Exception:
                    pass
    return total


def tool_input(rec):
    for b in rec.get("content") or []:
        if b.get("type") == "tool_use":
            out = dict(b.get("input") or {})
            ds = out.get("deliveries")
            if isinstance(ds, str):  # some answers put the list in a JSON string
                try:
                    out["deliveries"] = json.loads(ds)
                except Exception:
                    out["deliveries"] = []
            out["deliveries"] = [d for d in (out.get("deliveries") or []) if isinstance(d, dict)]
            return out
    return {}


def geocode_one(a, token):
    """Mapbox Geocoding v6 (what fyTruck uses in production). Returns a list of candidate places."""
    q = urllib.parse.urlencode({"q": a, "limit": 3, "country": "us", "proximity": "-118.25,34.05", "access_token": token})
    with urllib.request.urlopen(urllib.request.Request("https://api.mapbox.com/search/geocode/v6/forward?" + q,
                                                       headers={"User-Agent": "ask-or-act-benchmark/1.0"}), timeout=15) as r:
        feats = json.loads(r.read()).get("features", [])
    out = []
    for f in feats:
        pr = f.get("properties", {})
        ctx = pr.get("context", {})
        mc = pr.get("match_code", {})
        out.append({"type": pr.get("feature_type"), "full": pr.get("full_address"),
                    "number": (ctx.get("address") or {}).get("address_number"),
                    "street": ((ctx.get("street") or {}).get("name") or (ctx.get("address") or {}).get("street_name")),
                    "city": (ctx.get("place") or {}).get("name"), "postcode": (ctx.get("postcode") or {}).get("name"),
                    "confidence": mc.get("confidence"), "match": mc})
    return out


def geocode_all():
    """Geocodes every extracted drop-off once (cached in results/geocode.json)."""
    token = os.environ.get("MAPBOX_TOKEN", "")
    if not token:
        print("no MAPBOX_TOKEN, skipping geocoding", flush=True)
        return
    path = os.path.join(RES, "geocode.json")
    cache = {}
    if os.path.exists(path):
        cache = {k: v for k, v in json.load(open(path)).items() if all(isinstance(x, dict) and "confidence" in x for x in v)}
    todo = set()
    for dp, _, fs in os.walk(os.path.join(RES, "raw")):
        if "transcribe" in dp:
            continue
        for f in fs:
            if f.endswith(".json"):
                for d in tool_input(json.load(open(os.path.join(dp, f)))).get("deliveries", []) or []:
                    a = (d.get("dropoff_address") or "").strip()
                    if a and a not in cache:
                        todo.add(a)
    print("geocoding", len(todo), flush=True)

    def one(a):
        try:
            return a, geocode_one(a, token)
        except Exception as e:
            print("geo fail", e.__class__.__name__, flush=True)
            return a, None

    with ThreadPoolExecutor(4) as ex:
        for a, res in ex.map(one, sorted(todo)):
            if res is not None:
                cache[a] = res
    json.dump(cache, open(path, "w"), indent=0)
    print("geocoded", len(cache), flush=True)


def address_pool():
    """Finds real street numbers on each benchmark street with Mapbox autocomplete, so 'clean' addresses exist.
    Writes results/address_pool.json: {"Street|City": [{"number","street","city","postcode"}...]}"""
    import ast
    src = open(os.path.join(ROOT, "bench", "generate.py")).read()
    STREETS = ast.literal_eval(src[src.index("STREETS = [") + 10:src.index("]\n", src.index("STREETS = [")) + 1])
    token = os.environ.get("MAPBOX_TOKEN", "")
    pool = {}
    nums = sorted({int(round(10 ** (2 + 2.4 * k / 29), -1)) for k in range(30)})  # 100 .. ~25,000, log-spaced
    for st, city, z in STREETS:
        found = {}
        for n in nums:
            q = urllib.parse.urlencode({"q": f"{n} {st}, {city}, CA {z}", "limit": 5, "country": "us", "types": "address", "autocomplete": "true",
                                        "proximity": "-118.25,34.05", "access_token": token})
            try:
                with urllib.request.urlopen("https://api.mapbox.com/search/geocode/v6/forward?" + q, timeout=15) as r:
                    for f in json.loads(r.read()).get("features", []):
                        pr = f["properties"]
                        ctx = pr.get("context", {})
                        num = (ctx.get("address") or {}).get("address_number")
                        sname = (ctx.get("street") or {}).get("name") or (ctx.get("address") or {}).get("street_name")
                        pc = (ctx.get("postcode") or {}).get("name") or ""
                        place = (ctx.get("place") or {}).get("name")
                        loc = (ctx.get("locality") or {}).get("name") or (ctx.get("neighborhood") or {}).get("name")
                        if num and num.isdigit() and sname and sname.split()[0].lower() == st.split()[0].lower() and pc[:3] == z[:3]:
                            found[num] = {"number": num, "street": sname, "place": place, "locality": loc, "postcode": pc, "full": pr.get("full_address")}
            except Exception as e:
                print("pool fail", st, city, e.__class__.__name__, flush=True)
            time.sleep(0.15)
        pool[f"{st}|{city}"] = list(found.values())
        print(f"{st}, {city}: {len(found)}", flush=True)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    json.dump(pool, open(os.path.join(ROOT, "results", "address_pool.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", choices=["pilot", "full", "geocode", "addrpool"], default="pilot")
    ap.add_argument("--budget", type=float, default=30.0)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    key = os.environ.get("ANTHROPIC_API_KEY", "")
    if a.plan == "addrpool":
        address_pool()
        return
    if a.plan != "geocode" and len(key) < 20:
        sys.exit("ANTHROPIC_API_KEY is not set")
    items = [json.loads(l) for l in open(os.path.join(BENCH, "items.jsonl"))]
    spent["usd"] = already_spent()
    print(f"already spent ${spent['usd']:.2f} of ${a.budget:.2f}", flush=True)
    if a.plan == "geocode":
        geocode_all()
        return
    if a.plan == "pilot":
        pick = [it for it in items if it["base"] in (0, 1, 2, 3, 4, 5)]
        stages = [(m, "primary") for m in ("sonnet", "haiku", "opus")] + [("haiku", "transcribe")] + [(m, "structured") for m in ("sonnet", "haiku")]
        items = pick
    else:
        # Cheapest-first within what matters most: every primary run, then transcripts, then resamples.
        stages = [("sonnet", "primary"), ("haiku", "primary"), ("haiku", "transcribe"), ("haiku", "structured")] + [("haiku", f"sample{k}") for k in (1, 2, 3, 4)] \
                 + [("sonnet", "structured"), ("haiku", "structured"), ("opus", "primary")] + [("sonnet", f"sample{k}") for k in (1, 2)] \
                 + [("opus", "structured")]
    # One lane per model (each has its own rate limit); stages in order within a lane.
    lanes = {}
    for model, kind in stages:
        lanes.setdefault(model, []).append(kind)

    def lane(model):
        for kind in lanes[model]:
            todo = [it for it in items if kind != "transcribe" or it["file"]]
            t0 = time.time()
            with ThreadPoolExecutor(a.workers) as ex:
                list(ex.map(lambda it: job(it, model, kind, key, a.budget), todo))
            print(f"{model:6s} {kind:10s} done in {time.time() - t0:5.0f}s   total ${spent['usd']:.2f}", flush=True)
            if spent["usd"] >= a.budget:
                print("budget reached, stopping", flush=True)
                return

    with ThreadPoolExecutor(len(lanes)) as ex:
        list(ex.map(lane, list(lanes)))
    geocode_all()


if __name__ == "__main__":
    main()
