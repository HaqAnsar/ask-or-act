# Ask or Act?

**A benchmark and study of when an LLM agent should act on a messy order, and when it should ask a person.**

Built from the order-intake agent of [fyTruck](https://fytruck.app), a live local-freight marketplace in Los Angeles. The agent reads whatever a business sends (emails, texts, forwarded threads, spreadsheet pastes, PDF pick tickets, photos of handwritten sheets) and turns it into truck dispatches.

📄 **Paper (pilot study):** [`paper/paper.pdf`](paper/paper.pdf), *Ask or Act? A pilot study of over-asking in a deployed document-to-action agent*

## The finding in one picture

![Defective orders flagged vs clean orders flagged](results/v2/figs/asking.png)

Three Claude 5.5 models running fyTruck's production prompt:

- **read the orders almost perfectly**: every address, date, load and phone on clean orders, including photographed handwriting
- **catch every defective order** and **never invent a missing address**
- **but raise a question on 68–80% of perfectly good orders** (missing ZIP, missing phone, "is there a forklift?"), so a "book unless it asked" policy automates only a fraction of what it safely could

**A one-field schema change**, letting the agent mark whether its question actually *blocks* dispatch, fixes it:

| Configuration | Order accuracy | Defective orders flagged | Clean orders flagged | Bookable orders auto-booked | Wrong among booked | Cost / order |
|---|---|---|---|---|---|---|
| Haiku 5.5 | 94% | 100% | 80% | **20%** | 4.2% | $0.0008 |
| Sonnet 5.5 (production) | 97% | 100% | 68% | **32%** | 2.6% | $0.0125 |
| Opus 5.5 | 98% | 100% | 69% | **31%** | 2.7% | $0.0246 |
| Haiku 5.5 + blocking flag | 98% | 98% | 2% | **99%** | 3.3% | $0.0009 |
| Sonnet 5.5 + blocking flag | 97% | 100% | 1% | **99%** | 3.4% | $0.0135 |
| Opus 5.5 + blocking flag | 98% | 100% | 8% | **92%** | 1.8% | $0.0266 |

The cheapest model with the flag books about 3× more safe orders than the most expensive model without it.

**Which signal should decide "ask"?** For ranking orders by risk (AURC, lower is better), the agent's own report wins. An external grounded verifier (production geocoder + text grounding) and self-consistency do worse, and a learned combination adds nothing:

| AURC ↓ | Self-reported | Grounded verifier | Self-consistency | Combined |
|---|---|---|---|---|
| Haiku | 0.194 | 0.298 | 0.504 | 0.197 |
| Sonnet | 0.178 | 0.269 | 0.396 | 0.191 |
| Opus | 0.172 | 0.257 | – | 0.180 |

![Risk-coverage curves](results/v2/figs/risk_coverage.png)

## The benchmark

- **240 orders, 430 deliveries, 120 counterfactual pairs.** Each clean order (should be booked) has a twin with exactly **one** dispatch-critical defect (should be escalated): a missing street number, an unresolvable reference ("our Glendale showroom"), contradictory drop-offs, or an unsized load ("the rest of her order"). The twins share wording everywhere else.
- **Six formats:** email, SMS, forwarded thread (with a cancelled order as a distractor), spreadsheet paste, printed PDF pick ticket, and a phone photo of a handwritten sheet (five handwriting fonts, perspective, lighting, blur, noise, JPEG).
- **Real addresses:** every drop-off is a street number the production geocoder (Mapbox) confirms exists. People, phones (555-01xx) and emails (`example.*`) are fictional.
- **Exact ground truth** for every field, plus acceptable truck classes per load.

```
bench/generate.py          deterministic generator (seeded)
bench/data/items.jsonl     the 240 orders with ground truth
bench/data/files/          PDFs and photos
bench/address_pool.json    real street numbers used
harness/run.py             runs the production Intake prompt + tool on any Claude model (stdlib only)
harness/score.py           extraction, asking, risk-coverage, AURC, bootstrap CIs
harness/figures.py         figures
harness/paper_numbers.py   every number in the paper, as LaTeX macros
results/v2/raw/            all 2,960 raw model responses
results/v2/scores.json     all metrics
paper/                     LaTeX source and PDF
```

## Reproduce

```bash
pip install numpy scikit-learn matplotlib opencv-python pillow reportlab
sh bench/fonts/get_fonts.sh          # only needed to regenerate the photos
python3 bench/generate.py            # rebuilds the benchmark (identical output)
python3 harness/score.py             # recomputes every metric from the raw outputs, no API calls
python3 harness/figures.py
python3 harness/paper_numbers.py
```

To run new models: `ANTHROPIC_API_KEY=... MAPBOX_TOKEN=... python3 harness/run.py --plan full --budget 30`. The full study cost $26 across 2,960 calls.

Raw Mapbox responses are not redistributed (Mapbox terms); `results/v2/on_map.json` holds the derived yes/no per address, which is all the scorer needs.

## Honest notes

- This is a small pilot. Over-asking under permissive prompts has been reported concurrently in other agent settings (e.g. Ambig-DS, arXiv 2605.09698); see the paper's related work and "What this study does not show".

- Orders are synthetic (template generator), so language is less varied than real traffic; defects are explicit, which likely explains perfect detection.
- One load's truck label was corrected after the main run (22,000 lb is over the agent's own 16,000 lb hotshot limit). No order text changed; see the paper.
- The blocking flag was proposed after a 12-order pilot showed over-asking, then evaluated on the full benchmark.
- Built with substantial help from an AI coding assistant (Claude), as disclosed in the paper.

## Cite

```bibtex
@misc{haq2026askoract,
  title  = {Ask or Act? A pilot study of over-asking in a deployed document-to-action agent},
  author = {Haq, Mohammed Ansar Ul},
  year   = {2026},
  url    = {https://github.com/HaqAnsar/ask-or-act}
}
```

## License

Code: MIT. Benchmark data and results: CC BY 4.0.
