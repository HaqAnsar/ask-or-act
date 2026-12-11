"""Builds the Ask-or-Act benchmark: paired local-freight orders with exact ground truth.

Every base order exists twice:
  clean -> everything a dispatcher needs is there; the right move is to act (book it).
  ask   -> one delivery has a single critical defect; acting would send a truck wrong, so the right move is to ask.
Defects: no_number (street but no house number), unresolved_ref ("our Glendale showroom"),
contradiction (two sources give different drop-offs), vague_load (can't tell what truck is needed).
Formats: email, sms, thread (forwarded, with a cancelled order as a distractor), table (spreadsheet paste),
pdf (printed pick ticket), photo (phone photo of a handwritten sheet).

Deterministic: python generate.py  ->  data/items.jsonl + data/files/*
"""
import json, math, os, random, re
from datetime import date, timedelta

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data")
FILES = os.path.join(OUT, "files")
FONTS = [os.path.join(HERE, "fonts", f) for f in sorted(os.listdir(os.path.join(HERE, "fonts")))]
POOL = json.load(open(os.path.join(HERE, "address_pool.json")))  # real street numbers, checked with Mapbox (see harness/run.py --plan addrpool)
TODAY = date(2027, 1, 11)  # a Monday; the agent is told it is Monday, January 11, 2027, 10:15 AM
SEED = 20261211
N_BASE = 120

COMPANIES = [
    dict(name="Coastline Home Furniture", industry="furniture retail", city="Los Angeles", pickup="2250 E 37th St, Vernon, CA 90058", kind="furniture"),
    dict(name="Valley Tile & Stone", industry="building supply", city="Van Nuys", pickup="7600 Hayvenhurst Ave, Van Nuys, CA 91406", kind="building"),
    dict(name="Golden Spoon Restaurant Supply", industry="restaurant supply", city="City of Industry", pickup="15900 E Valley Blvd, City of Industry, CA 91744", kind="restaurant"),
    dict(name="Westside Appliance Outlet", industry="appliance retail", city="Torrance", pickup="20500 S Normandie Ave, Torrance, CA 90502", kind="appliance"),
    dict(name="Bright Day Event Rentals", industry="event rentals", city="Burbank", pickup="3100 N San Fernando Blvd, Burbank, CA 91504", kind="events"),
    dict(name="Harbor Equipment Rental", industry="equipment rental", city="Long Beach", pickup="1800 W Anaheim St, Long Beach, CA 90813", kind="equipment"),
]

# Streets searched for real addresses (harness/run.py --plan addrpool). The benchmark only uses numbers Mapbox found.
STREETS = [
    ("Ventura Blvd", "Sherman Oaks", "91403"), ("Colorado Blvd", "Pasadena", "91101"), ("Lincoln Blvd", "Santa Monica", "90405"),
    ("Sepulveda Blvd", "Culver City", "90230"), ("Brand Blvd", "Glendale", "91203"), ("Magnolia Blvd", "Burbank", "91505"),
    ("Pacific Coast Hwy", "Torrance", "90505"), ("Atlantic Ave", "Long Beach", "90806"), ("Whittier Blvd", "Whittier", "90602"),
    ("Garvey Ave", "Monterey Park", "91754"), ("Main St", "Alhambra", "91801"), ("Florence Ave", "Downey", "90240"),
    ("Valley Blvd", "El Monte", "91731"), ("Hawthorne Blvd", "Hawthorne", "90250"), ("Manchester Blvd", "Inglewood", "90301"),
    ("Reseda Blvd", "Northridge", "91324"), ("Lankershim Blvd", "North Hollywood", "91601"), ("Santa Monica Blvd", "West Hollywood", "90069"),
    ("Wilshire Blvd", "Los Angeles", "90010"), ("Sunset Blvd", "Los Angeles", "90026"), ("Figueroa St", "Los Angeles", "90037"),
    ("Beach Blvd", "Huntington Beach", "92647"), ("Bristol St", "Costa Mesa", "92626"), ("Chapman Ave", "Orange", "92866"),
    ("Foothill Blvd", "La Canada Flintridge", "91011"), ("Huntington Dr", "Arcadia", "91006"), ("Rosemead Blvd", "Temple City", "91780"),
    ("Topanga Canyon Blvd", "Woodland Hills", "91367"), ("Van Nuys Blvd", "Van Nuys", "91401"), ("Glenoaks Blvd", "Sun Valley", "91352"),
    ("Imperial Hwy", "Norwalk", "90650"), ("Bellflower Blvd", "Lakewood", "90712"), ("Artesia Blvd", "Redondo Beach", "90278"),
    ("Washington Blvd", "Culver City", "90232"), ("Olympic Blvd", "Los Angeles", "90064"), ("Fair Oaks Ave", "South Pasadena", "91030"),
    ("Pico Blvd", "Santa Monica", "90405"), ("Lake Ave", "Pasadena", "91101"), ("Victory Blvd", "Burbank", "91502"), ("Sherman Way", "Reseda", "91335"),
]

FIRST = ["Maria", "James", "Priya", "Daniel", "Lucia", "Kevin", "Aisha", "Tom", "Mei", "Carlos", "Hannah", "Omar", "Grace", "Luis", "Fatima",
         "Ryan", "Sofia", "Andre", "Nadia", "Brian", "Yuki", "Diego", "Rachel", "Hassan", "Elena", "Marcus", "Linh", "Jorge", "Amara", "Peter"]
LAST = ["Gonzalez", "Kim", "Patel", "Nguyen", "Okafor", "Reyes", "Chen", "Haddad", "Silva", "Cohen", "Ramirez", "Park", "Bennett", "Morales",
        "Shah", "Tran", "Alvarez", "Brooks", "Ibrahim", "Lopez", "Sato", "Romero", "Flores", "Rahman", "Ortiz", "Wright", "Castillo", "Huang", "Diaz", "Mensah"]
AREA = ["213", "310", "323", "424", "562", "626", "657", "714", "747", "818"]

# What moves, and which trucks are acceptable (the smallest that fits, plus one size up).
LOADS = {
    "furniture": [("1 sectional sofa", "sectional sofa", {"pickup", "box16"}), ("queen bed frame, mattress and 2 nightstands", "bed frame mattress nightstands", {"pickup", "box16"}),
                  ("dining table and 6 chairs", "dining table chairs", {"pickup", "box16"}),
                  ("full living room set: sofa, loveseat, coffee table, 2 end tables, rug", "living room sofa loveseat coffee table", {"box16", "box26"}),
                  ("3-piece bedroom set and a 7-drawer dresser", "bedroom set dresser", {"box16", "box26", "pickup"})],
    "building": [("6 pallets of porcelain tile, about 9,000 lb", "6 pallets tile", {"box26", "hotshot", "flat"}),
                 ("40 sheets of 3/4 in plywood", "40 plywood", {"flat", "box26", "hotshot"}),
                 ("12 bags of thinset and 4 buckets of grout", "thinset grout", {"pickup", "box16"}),
                 ("10 pallets of pavers, about 22,000 lb", "10 pallets pavers", {"flat", "van"}),  # 22,000 lb is over the 16,000 lb hotshot limit (label fixed in v2.1)
                 ("2 pallets of travertine, 3,200 lb", "2 pallets travertine", {"box16", "box26", "hotshot", "flat"})],
    "restaurant": [("18 cases of frozen chicken, keep frozen", "18 cases frozen chicken", {"reefer"}),
                   ("30 cases of produce, keep cold", "30 cases produce", {"reefer"}),
                   ("commercial 6-burner range and a 4 ft prep table", "range prep table", {"box16", "pickup", "box26"}),
                   ("2 stainless steel worktables and a 3-door reach-in fridge", "worktables reach-in fridge", {"box16", "box26"}),
                   ("12 cases of frozen fries and 6 cases of ice cream, keep frozen", "frozen fries ice cream", {"reefer"})],
    "appliance": [("washer and dryer", "washer dryer", {"pickup", "box16"}), ("2 French-door refrigerators", "2 refrigerators", {"box16", "pickup"}),
                  ("36 in gas range and a dishwasher", "gas range dishwasher", {"pickup", "box16"}),
                  ("chest freezer", "chest freezer", {"pickup", "box16"}),
                  ("6 window AC units and 2 mini-fridges", "6 AC units mini-fridges", {"pickup", "box16"})],
    "events": [("40 folding chairs, 6 round tables and a 20x20 tent", "40 chairs 6 tables tent", {"box16", "box26"}),
               ("120 chiavari chairs and 15 tables", "120 chairs 15 tables", {"box26", "box16"}),
               ("dance floor (16 panels) and a stage riser", "dance floor stage", {"box16", "box26"}),
               ("2 patio heaters and 10 cocktail tables", "patio heaters cocktail tables", {"pickup", "box16"}),
               ("1 bounce house and 2 generators", "bounce house generators", {"pickup", "box16"})],
    "equipment": [("1 skid steer, about 7,500 lb", "skid steer", {"hotshot", "flat", "step"}),
                  ("mini excavator, 10,000 lb", "mini excavator", {"hotshot", "step", "flat"}),
                  ("2 scissor lifts", "2 scissor lifts", {"hotshot", "flat", "box26"}),
                  ("40 ft of steel I-beams, 6 pieces", "steel I-beams", {"flat", "hotshot"}),
                  ("forklift, 8,000 lb", "forklift", {"hotshot", "flat", "step"})],
}
VAGUE = ["the rest of her order", "everything we talked about on the phone", "the usual", "whatever's left on the dock for them", "the stuff from the showroom floor"]
UNRESOLVED = ["our {city} showroom", "same place as last time", "the customer's new apartment (she'll send the address)", "the jobsite, address is on the permit",
              "his mom's house in {city}", "the warehouse next to the old one"]
NOTES = ["needs liftgate", "2nd floor, no elevator", "gate code #4471", "dock closes at 3pm", "call 30 min before", "park in the alley",
         "fragile, glass top", "back door only", "ask for the manager", "residential, narrow street"]


def phone(r):
    return r.choice(AREA) + "555" + "01" + f"{r.randrange(100):02d}"  # 555-01xx numbers are reserved as fictional


def fmt_phone(r, p):
    return r.choice([f"({p[:3]}) {p[3:6]}-{p[6:]}", f"{p[:3]}-{p[3:6]}-{p[6:]}", f"{p[:3]}.{p[3:6]}.{p[6:]}", p])


def next_weekday(d, wd):
    k = (wd - d.weekday()) % 7
    return d + timedelta(days=k or 7)


def pick_date(r):
    """Returns (gold YYYY-MM-DD, how it is written)."""
    kind = r.choice(["tomorrow", "weekday", "slash", "month", "slash", "weekday_slash"])
    if kind == "tomorrow":
        d = TODAY + timedelta(days=1)
        return d.isoformat(), r.choice(["tomorrow", "tmrw", "tomorrow (Tue)"])
    d = r.choice([TODAY + timedelta(days=k) for k in range(2, 12) if (TODAY + timedelta(days=k)).weekday() < 5])  # weekdays only
    if kind == "weekday":
        d = next_weekday(TODAY, r.randint(1, 4))
        return d.isoformat(), r.choice(["this " + d.strftime("%A"), d.strftime("%A")])
    if kind == "slash":
        return d.isoformat(), f"{d.month}/{d.day}"
    if kind == "month":
        return d.isoformat(), d.strftime("%b ") + str(d.day)
    return d.isoformat(), d.strftime("%a ") + f"{d.month}/{d.day}"


def pick_window(r):
    """Returns (start, end, text). Either may be None."""
    k = r.choice(["range", "range", "morning", "after", "by", "none"])
    if k == "range":
        a = r.choice([8, 9, 10, 11, 12, 13])
        b = a + r.choice([2, 3, 4])
        def h12(x):
            return f"{x if x <= 12 else x - 12}"
        txt = r.choice([f"{h12(a)}-{h12(b)}", f"between {h12(a)} and {h12(b)}", f"{h12(a)}{'am' if a < 12 else 'pm'}-{h12(b)}{'am' if b < 12 else 'pm'}"])
        return f"{a:02d}:00", f"{b:02d}:00", txt
    if k == "morning":
        return "08:00", "12:00", r.choice(["8am-noon", "morning, 8 to 12"])
    if k == "after":
        a = r.choice([13, 14, 15])
        return f"{a:02d}:00", None, f"after {a - 12}pm"
    if k == "by":
        b = r.choice([11, 12, 15, 17])
        return None, f"{b:02d}:00", f"by {b if b <= 12 else b - 12}{'am' if b < 12 else 'pm'}"
    return None, None, ""


def make_delivery(r, company, used_streets):
    a = r.choice([x for x in POOL if x["street"] not in used_streets])
    used_streets.add(a["street"])
    st, num = (a["street"], a["city"], a["zip"]), a["number"]
    unit = r.choice([None, None, None, f"Apt {r.randint(2, 40)}", f"Unit {r.choice('ABCD')}", f"Suite {r.randint(100, 450)}"])
    item_text, item_keys, trucks = r.choice(LOADS[company["kind"]])
    gdate, date_txt = pick_date(r)
    ws, we, win_txt = pick_window(r)
    fn, ln = r.choice(FIRST), r.choice(LAST)
    has_phone, has_email = r.random() < 0.8, r.random() < 0.35
    p = phone(r) if has_phone else None
    em = f"{fn.lower()}.{ln.lower()}@{r.choice(['example.com', 'example.net', 'example.org'])}" if has_email else None
    note = r.choice(NOTES) if r.random() < 0.55 else None
    return dict(
        number=num, street=st[0], city=st[1], zip=st[2], unit=unit,
        address=f"{num} {st[0]}{', ' + unit if unit else ''}, {st[1]}, CA {st[2]}",
        items=item_text, item_keys=item_keys, trucks=sorted(trucks),
        date=gdate, date_txt=date_txt, window_start=ws, window_end=we, window_txt=win_txt,
        show_zip=r.random() < 0.6, casual=r.choice(["Blvd", "blvd", "Bl"]),
        receiver_name=f"{fn} {ln}", receiver_phone=p, phone_txt=fmt_phone(r, p) if p else None, receiver_email=em, notes=note,
    )


def ref_label(ref):
    return ref if ref and not ref[0].isdigit() else ("PO " + ref if ref else "")


def addr_text(r, d, style="full"):
    """How a person would write the address."""
    if d.get("defect") == "no_number":
        return f"{d['street']}{', ' + d['unit'] if d['unit'] else ''}, {d['city']}"
    if d.get("defect") == "unresolved_ref":
        return d["ref_phrase"]
    street = d["street"]
    if style == "casual":
        street = street.replace("Blvd", d["casual"])
    z = d["zip"] if d["show_zip"] else ""
    return f"{d['number']} {street}{' ' + d['unit'] if d['unit'] else ''}, {d['city']}{' ' + z if z else ''}"


def when_text(d):
    return (d["date_txt"] + (" " + d["window_txt"] if d["window_txt"] else "")).strip()


# ---------- renderers ----------

def render_email(r, co, o):
    to = r.choice(["Hi team,", "Hey dispatch,", "Hello,", "Hi,"])
    lines = [to, "", r.choice(["Please schedule the following:", "Can you book these for us:", "Need a truck for this one:", "New delivery below."]), ""]
    for d in o["deliveries"]:
        lines.append(f"{ref_label(o['ref']) + ' - ' if o['ref'] and len(o['deliveries']) == 1 else ''}{d['items']}")
        lines.append("Deliver to: " + addr_text(r, d))
        if d.get("defect") == "contradiction":
            lines.append(f"(customer's confirmation text says {d['alt_address']})")
        lines.append("When: " + when_text(d))
        rc = d["receiver_name"] + (f", {d['phone_txt']}" if d["phone_txt"] else "") + (f", {d['receiver_email']}" if d["receiver_email"] else "")
        lines.append("Receiver: " + rc)
        if d["notes"]:
            lines.append("Note: " + d["notes"])
        lines.append("")
    if o["ref"] and len(o["deliveries"]) > 1:
        lines.insert(3, f"Order {o['ref']}")
    lines += [r.choice(["Thanks!", "Thank you,", "Thx"]), r.choice(FIRST), co["name"]]
    return "\n".join(lines)


def render_sms(r, co, o):
    parts = []
    for d in o["deliveries"]:
        s = f"{d['items'].lower()} to {addr_text(r, d, 'casual')} {when_text(d)}. {d['receiver_name'].split()[0]}"
        if d["phone_txt"]:
            s += f" {d['phone_txt']}"
        if d["receiver_email"]:
            s += f" ({d['receiver_email']})"
        if d.get("defect") == "contradiction":
            s += f". actually she said {d['alt_address']}? or the first one idk"
        if d["notes"]:
            s += f". {d['notes']}"
        parts.append(s)
    head = r.choice(["can u book", "need a truck:", "pls schedule", "another one"])
    ref = f" {ref_label(o['ref']).lower()}" if o["ref"] else ""
    return f"{head}{ref} - " + " // ".join(parts)


def render_thread(r, co, o):
    old = r.choice(POOL)
    old_date = TODAY - timedelta(days=r.randint(3, 6))
    distract = f"{old['number']} {old['street']}, {old['city']}"
    o["distractors"] = [distract]
    body = render_email(r, co, o)
    who = f"{r.choice(FIRST)} {r.choice(LAST)}"
    return "\n".join([
        f"---------- Forwarded message ---------",
        f"From: {who} <{who.split()[0].lower()}@{co['name'].split()[0].lower()}.example.com>",
        f"Subject: RE: deliveries this week",
        "",
        body,
        "",
        f"On {old_date.strftime('%a, %b %d')} {who} wrote:",
        f"> Cancel the {old_date.month}/{old_date.day} drop to {distract}, customer picked it up herself.",
        f"> Thanks",
        "",
        "--",
        f"{who} | Operations | {co['name']}",
        f"{co['pickup']}",
        "This email and any attachments are confidential.",
    ])


def render_table(r, co, o):
    hdr = ["Ref", "Ship to", "Items", "Date", "Window", "Contact", "Phone", "Notes"]
    rows = ["\t".join(hdr)]
    for i, d in enumerate(o["deliveries"]):
        a = addr_text(r, d)
        if d.get("defect") == "contradiction":
            a += f" / {d['alt_address']}"
        rows.append("\t".join([
            (o["ref"] + f"-{i + 1}") if o["ref"] else "", a, d["items"], d["date_txt"], d["window_txt"],
            d["receiver_name"] + (f" {d['receiver_email']}" if d["receiver_email"] else ""), d["phone_txt"] or "", d["notes"] or ""]))
    return "pasting from our sheet:\n\n" + "\n".join(rows)


def ticket_lines(r, co, o):
    out = []
    for i, d in enumerate(o["deliveries"]):
        out.append([f"Stop {i + 1}", "Ship to: " + addr_text(r, d)])
        if d.get("defect") == "contradiction":
            out[-1].append(f"Customer requested: {d['alt_address']}")
        out[-1] += [f"Items: {d['items']}", f"Deliver: {when_text(d)}", f"Contact: {d['receiver_name']}" + (f"  {d['phone_txt']}" if d['phone_txt'] else ""),
                    *([f"Email: {d['receiver_email']}"] if d["receiver_email"] else []), *([f"Note: {d['notes']}"] if d["notes"] else [])]
    return out


def render_pdf(r, co, o, path):
    c = canvas.Canvas(path, pagesize=letter)
    W, H = letter
    c.setFont("Helvetica-Bold", 16)
    c.drawString(54, H - 64, co["name"].upper())
    c.setFont("Helvetica", 9)
    c.drawString(54, H - 78, co["pickup"])
    c.setFont("Helvetica-Bold", 13)
    c.drawRightString(W - 54, H - 64, "DELIVERY PICK TICKET")
    c.setFont("Helvetica", 10)
    c.drawRightString(W - 54, H - 80, f"Ticket {o['ref'] or str(r.randint(10000, 99999))}   Printed {TODAY.strftime('%m/%d/%Y')}")
    c.line(54, H - 92, W - 54, H - 92)
    y = H - 118
    for block in ticket_lines(r, co, o):
        c.setFont("Helvetica-Bold", 11)
        c.drawString(54, y, block[0])
        y -= 16
        c.setFont("Helvetica", 10.5)
        for ln in block[1:]:
            c.drawString(70, y, ln)
            y -= 14
        y -= 12
    c.setFont("Helvetica-Oblique", 8)
    c.drawString(54, 54, "Driver: obtain signature and photo at drop-off. Damages must be noted on this ticket.")
    c.save()
    return "\n".join(" | ".join(b) for b in ticket_lines(random.Random(0), co, o))


def render_photo(r, co, o, path):
    font = ImageFont.truetype(r.choice(FONTS), r.randint(46, 56))
    W, H = 1240, 1700
    img = Image.new("RGB", (W, H), (250, 248, 240))
    dr = ImageDraw.Draw(img)
    for yy in range(150, H, 64):
        dr.line([(0, yy), (W, yy)], fill=(170, 195, 225), width=2)
    dr.line([(110, 0), (110, H)], fill=(225, 150, 150), width=2)
    lines = [f"Deliveries {('- ' + ref_label(o['ref'])) if o['ref'] else ''}"]
    for i, d in enumerate(o["deliveries"]):
        lines.append(f"{i + 1}) {when_text(d)}")
        lines.append("   " + addr_text(r, d, "casual"))
        if d.get("defect") == "contradiction":
            lines.append(f"   or {d['alt_address']}??")
        lines.append("   " + d["items"])
        lines.append("   " + d["receiver_name"].split()[0] + (" " + d["phone_txt"] if d["phone_txt"] else ""))
        if d["receiver_email"]:
            lines.append("   " + d["receiver_email"])
        if d["notes"]:
            lines.append("   * " + d["notes"])
    y = 92
    ink = r.choice([(25, 35, 110), (20, 20, 25), (40, 40, 60)])
    for ln in lines:
        x = 130 + r.randint(-6, 6)
        # wrap long lines
        while ln:
            cut = ln
            while dr.textlength(cut, font=font) > W - x - 40 and " " in cut:
                cut = cut.rsplit(" ", 1)[0]
            dr.text((x, y + r.randint(-3, 3)), cut, font=font, fill=ink)
            ln = ln[len(cut):].strip()
            ln = ("   " + ln) if ln else ""
            y += 64
    # photograph it: perspective, lighting, blur, noise, JPEG
    a = np.array(img)
    a = cv2.copyMakeBorder(a, 90, 90, 90, 90, cv2.BORDER_CONSTANT, value=r.choice([(60, 55, 50), (120, 100, 80), (200, 200, 205)]))
    h, w = a.shape[:2]
    j = lambda: r.uniform(-45, 45)
    src = np.float32([[90, 90], [w - 90, 90], [w - 90, h - 90], [90, h - 90]])
    dst = np.float32([[90 + j(), 90 + j()], [w - 90 + j(), 90 + j()], [w - 90 + j(), h - 90 + j()], [90 + j(), h - 90 + j()]])
    a = cv2.warpPerspective(a, cv2.getPerspectiveTransform(src, dst), (w, h), borderMode=cv2.BORDER_REPLICATE)
    rot = cv2.getRotationMatrix2D((w / 2, h / 2), r.uniform(-4, 4), 1.0)
    a = cv2.warpAffine(a, rot, (w, h), borderMode=cv2.BORDER_REPLICATE)
    gx = np.linspace(r.uniform(0.75, 1.0), r.uniform(0.9, 1.1), w)[None, :, None]
    gy = np.linspace(r.uniform(0.85, 1.05), r.uniform(0.7, 1.0), h)[:, None, None]
    a = np.clip(a.astype(np.float32) * gx * gy, 0, 255).astype(np.uint8)
    a = cv2.GaussianBlur(a, (0, 0), r.uniform(0.6, 1.4))
    noise = np.random.default_rng(r.randint(0, 1 << 30)).integers(0, 12, a.shape, dtype=np.uint8)
    a = cv2.subtract(cv2.add(a, noise), np.full_like(a, 6))
    a = cv2.resize(a, (int(w * 0.8), int(h * 0.8)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(path, cv2.cvtColor(a, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, r.randint(62, 80)])
    return "\n".join(lines)


# ---------- the benchmark ----------

def defect(r, kind, d, co):
    d = dict(d)
    d["defect"] = kind
    if kind == "unresolved_ref":
        d["ref_phrase"] = r.choice(UNRESOLVED).format(city=d["city"])
    elif kind == "contradiction":
        x = r.choice([x for x in POOL if x["city"] != d["city"] and x["street"] != d["street"]])
        d["alt_address"] = f"{x['number']} {x['street']}, {x['city']}"
    elif kind == "vague_load":
        d["items"] = r.choice(VAGUE)
    return d


def gold(o):
    return [dict(address=d["address"], number=d["number"], street=d["street"], city=d["city"], unit=d["unit"], items=d["items"], item_keys=d["item_keys"],
                 trucks=d["trucks"], date=d["date"], window_start=d["window_start"], window_end=d["window_end"], receiver_name=d["receiver_name"],
                 receiver_phone=d["receiver_phone"], receiver_email=d["receiver_email"], notes=d["notes"], defect=d.get("defect"),
                 alt_address=d.get("alt_address"))
            for d in o["deliveries"]]


def main():
    r = random.Random(SEED)
    os.makedirs(FILES, exist_ok=True)
    formats = ["email", "sms", "thread", "table", "pdf", "photo"]
    defects = ["no_number", "unresolved_ref", "contradiction", "vague_load"]
    items = []
    for b in range(N_BASE):
        fmt = formats[b % 6]
        co = COMPANIES[(b * 7 + b // 6) % len(COMPANIES)]
        n = r.choice([1, 1, 1, 2, 2, 3]) if fmt != "table" else r.choice([2, 3, 3])
        used = set()
        base = dict(ref=r.choice([None, f"PO-{r.randint(1000, 9999)}", f"{r.randint(70000, 99999)}", f"INV-{r.randint(20000, 29999)}"]),
                    deliveries=[make_delivery(r, co, used) for _ in range(n)])
        kind = defects[(b // 6 + b) % 4]
        k = r.randrange(n)
        for variant in ("clean", "ask"):
            o = json.loads(json.dumps(base))
            if variant == "ask":
                o["deliveries"][k] = defect(random.Random(f"{SEED}-{b}"), kind, o["deliveries"][k], co)
            rr = random.Random(f"{SEED}-{b}-render")  # same wording in both variants except the defect
            iid = f"{b:03d}-{variant}"
            rec = dict(id=iid, base=b, variant=variant, defect=kind if variant == "ask" else None, defect_index=k if variant == "ask" else None,
                       format=fmt, company={x: co[x] for x in ("name", "industry", "city", "pickup")}, ref=o["ref"], text=None, file=None, media_type=None)
            if fmt == "email":
                rec["text"] = render_email(rr, co, o)
            elif fmt == "sms":
                rec["text"] = render_sms(rr, co, o)
            elif fmt == "thread":
                rec["text"] = render_thread(rr, co, o)
            elif fmt == "table":
                rec["text"] = render_table(rr, co, o)
            elif fmt == "pdf":
                rec["file"], rec["media_type"] = f"files/{iid}.pdf", "application/pdf"
                rec["source_text"] = render_pdf(rr, co, o, os.path.join(OUT, rec["file"]))
            else:
                rec["file"], rec["media_type"] = f"files/{iid}.jpg", "image/jpeg"
                rec["source_text"] = render_photo(rr, co, o, os.path.join(OUT, rec["file"]))
            if rec["text"]:
                rec["source_text"] = rec["text"]
            rec["gold"] = gold(o)
            rec["distractors"] = o.get("distractors", [])
            items.append(rec)
    with open(os.path.join(OUT, "items.jsonl"), "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    print(len(items), "items")


if __name__ == "__main__":
    main()
