"""
run_v26_blind_test.py - run the frozen v2.6 model once on a blind test file.

  python run_v26_blind_test.py > outputs/v26_blind_test_v3_1.txt

Test file: data/blind_test_v3_1.csv (40 posts: 20 scams, 20 genuine). v2.6 never trained on or was
tuned with any of them (checked 1 Dec 2026 against real_test_set, heldout_test_set, listings,
blind2 and blind3). Notes in [square brackets] that a buyer would not see were removed.

Same settings as blind test 4: event check and website lookups off; details not recorded count as
unknown (neutral); warning = score >= 0.4 or a hard stop.
Progress messages appear on screen; the results go to the text file.
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

TEST = Path("data/blind_test_v3_1.csv")
OUT = Path("outputs")


def progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


progress("Loading v2.6 (rules + MiniLM)... the first time can take a few minutes")
import features as f26  # noqa: E402
import semantic_flags as sem  # noqa: E402
from data_utils import metrics, real_flags  # noqa: E402

bundle = joblib.load("model/scam_model_v26.joblib")
assert bundle.get("version") == "2.6", "this must be the frozen v2.6 model"

test = pd.read_csv(TEST)
test["platform"] = test.platform.fillna("")
test["link"] = test.link.fillna("")
y = test.label.values
price_status = np.where(test.price.isna(), "not_stated", "stated")

rows = []
for i in range(len(test)):
    progress(f"Checking post {i + 1}/{len(test)} ({test.id[i]})")
    rows.append(real_flags(test.iloc[[i]], f26.all_flags, price_status=price_status[i]).iloc[0])
sem.save_cache()

X = pd.DataFrame(rows)[f26.FLAG_COLUMNS]
score = bundle["model"].predict_proba(X)[:, 1]
hard = (X[list(f26.HARD_STOPS)].max(axis=1) == 1).values
warning = ((score >= 0.4) | hard).astype(int)

pd.DataFrame({"id": test.id, "label": y, "v26_score": score.round(3), "hard_stop": hard.astype(int),
              "v26_warning": warning}).to_csv(OUT / "v26_blind_test_v3_1_predictions.csv", index=False)

m = metrics(y, warning)
print(f"v2.6 on {TEST.name}: {len(test)} posts ({int(y.sum())} scams, {int((1 - y).sum())} genuine)\n")
print(f"Scams caught:     {m['caught']} ({m['recall']:.0%})")
print(f"False alarms:     {m['false_alarms']} ({m['false_alarm_rate']:.0%})")
print(f"Precision:        {m['precision']:.0%}")
print(f"F1:               {m['F1']:.0%}")
print("\nPer-post results: outputs/v26_blind_test_v3_1_predictions.csv")
progress("Done.")
