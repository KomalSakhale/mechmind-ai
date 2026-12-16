"""Score two baselines on the AI4I test set: every real model must beat them."""

import pandas as pd

from mechmind.data.ai4i import load_ai4i, split_ai4i
from mechmind.evaluation import classification_summary
from mechmind.models.ai4i_rules import predict_by_rules

pd.set_option("display.width", 200)

train, test = split_ai4i(load_ai4i())
y_test = test["machine_failure"]

results = {
    "Always 'no failure'": classification_summary(y_test, [0] * len(test)),
    "Published rules": classification_summary(y_test, predict_by_rules(test)),
}

print(f"Test set: {len(test)} machines, {y_test.sum()} failures\n")
print(pd.DataFrame.from_dict(results, orient="index").round(3).to_string())