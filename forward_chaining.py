import sys

import matplotlib
matplotlib.use("Agg")  # saves charts to PNG files; works without a screen
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import train_test_split

GOAL = "income_high"
NUMERIC = ["age", "education.num", "hours.per.week", "capital.gain", "capital.loss"]

#1. Facts: each test works on a whole DataFrame at once (pandas + numpy) 
# sex, race and native.country are deliberately not used, to avoid biased rules.
FACT_TESTS = {
    "age_under_25":       lambda d: d["age"] < 25,
    "age_30_to_60":       lambda d: d["age"].between(30, 60),
    "edu_bachelors_plus": lambda d: d["education.num"] >= 13,
    "edu_advanced":       lambda d: d["education.num"] >= 15,
    "edu_mid":            lambda d: d["education.num"].between(9, 12),
    "married":            lambda d: d["marital.status"].isin(["Married-civ-spouse", "Married-AF-spouse"]),
    "job_exec_or_prof":   lambda d: d["occupation"].isin(["Exec-managerial", "Prof-specialty"]),
    "job_skilled":        lambda d: d["occupation"].isin(["Tech-support", "Protective-serv", "Sales", "Craft-repair"]),
    "self_employed_inc":  lambda d: d["workclass"] == "Self-emp-inc",
    "hours_full_time":    lambda d: d["hours.per.week"] >= 40,
    "hours_long":         lambda d: d["hours.per.week"] >= 50,
    "gain_very_high":     lambda d: d["capital.gain"] > 7000,
    "loss_in_band":       lambda d: (d["capital.loss"] > 1800) & (d["capital.loss"] <= 2000),
}

# 2. Knowledge base: (name, IF all of these, THEN this)
RULES = [
    ("R1",  ["edu_bachelors_plus"],                          "highly_educated"),
    ("R2",  ["job_exec_or_prof", "hours_full_time"],         "strong_career"),
    ("R3",  ["self_employed_inc", "hours_long"],             "strong_career"),
    ("R4",  ["married", "age_30_to_60"],                     "established"),
    ("R5",  ["job_skilled", "hours_long"],                   "hard_working_skilled"),
    ("R6",  ["gain_very_high"],                              GOAL),
    ("R7",  ["loss_in_band", "married"],                     GOAL),
    ("R8",  ["married", "highly_educated"],                  GOAL),
    ("R9",  ["established", "strong_career"],                GOAL),
    ("R10", ["established", "edu_mid", "hard_working_skilled"], GOAL),
    ("R11", ["edu_advanced", "hours_long"],                  GOAL),
]

def build_fact_table(df):
    return pd.DataFrame({name: np.asarray(test(df), dtype=bool) for name, test in FACT_TESTS.items()},
                        index=df.index)

def row_facts(fact_table, position):
    row = fact_table.iloc[position]
    return set(row.index[row.to_numpy()])

# 3. Forward chaining: start from facts, fire rules until nothing new
def forward_chain(initial_facts, rules=RULES):
    facts, trace = set(initial_facts), []
    changed = True
    while changed:
        changed = False
        for name, conditions, result in rules:
            if result not in facts and all(c in facts for c in conditions):
                facts.add(result)
                trace.append((name, f"{name}: IF {' AND '.join(conditions)} THEN {result}"))
                changed = True
    return facts, trace

# 4. Data tools
def open_dataset(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df = df.apply(lambda col: col.str.strip())
    df[NUMERIC] = df[NUMERIC].apply(pd.to_numeric)
    return df

def predict_all(df):
    fact_table = build_fact_table(df)
    fact_sets = [set(fact_table.columns[row]) for row in fact_table.to_numpy()]
    predicted, fired = [], pd.Series(0, index=[r[0] for r in RULES])
    for facts in fact_sets:
        all_facts, trace = forward_chain(facts)
        predicted.append(GOAL in all_facts)
        for name, _ in trace:
            fired[name] += 1
    return np.array(predicted), fired

def explain(df, position):
    fact_table = build_fact_table(df)
    facts = row_facts(fact_table, position)
    all_facts, trace = forward_chain(facts)
    print("\nStarting facts:", ", ".join(sorted(facts)) or "(none)")
    print("\n FORWARD CHAINING ")
    print("\n".join(t for _, t in trace) or "No rules fired.")
    print("Result:", ">50K" if GOAL in all_facts else "<=50K")
    if "income" in df.columns:
        print("\nActual income in dataset:", df["income"].iloc[position])

def report(actual, predicted, label):
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[False, True]).ravel()
    print(f"\n[{label}] Records: {len(actual)}")
    print(f"Accuracy:  {accuracy_score(actual, predicted):.2%}  "
          f"(always guessing <=50K: {1 - np.mean(actual):.2%})")
    print(f"Precision: {precision_score(actual, predicted, zero_division=0):.2%}")
    print(f"Recall:    {recall_score(actual, predicted, zero_division=0):.2%}")
    print(f"F1 score:  {f1_score(actual, predicted, zero_division=0):.2%}")
    print(f"Confusion matrix: TP={tp} FP={fp} TN={tn} FN={fn}")

def evaluate(df, out_prefix="forward"):
    actual = (df["income"] == ">50K").to_numpy()
    predicted, fired = predict_all(df)
    report(actual, predicted, "All records")

    # Same rules scored on a random 30% split. The rules were designed by looking at the
    # full file, so this is a consistency check, not a truly unseen test.
    idx = np.arange(len(df))
    _, test_idx = train_test_split(idx, test_size=0.3, random_state=42, stratify=actual)
    report(actual[test_idx], predicted[test_idx], "30% random split")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ConfusionMatrixDisplay.from_predictions(actual, predicted, display_labels=["<=50K", ">50K"],
                                            ax=axes[0], colorbar=False)
    axes[0].set_title("Forward chaining: confusion matrix")
    fired.plot.bar(ax=axes[1], color="steelblue")
    axes[1].set_title("Times each rule fired")
    axes[1].set_ylabel("Records")
    fig.tight_layout()
    path = f"{out_prefix}_results.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"\nChart saved to {path}")

def ask_user():
    text_prompts = {
        "marital.status": "Marital status (e.g. Married-civ-spouse, Never-married)",
        "occupation": "Occupation (e.g. Exec-managerial, Sales)",
        "workclass": "Workclass (e.g. Private, Self-emp-inc)",
    }
    int_prompts = {
        "age": "Age", "education.num": "Education level 1-16 (9=HS, 13=Bachelors, 14=Masters)",
        "hours.per.week": "Hours per week", "capital.gain": "Capital gain", "capital.loss": "Capital loss",
    }
    record = {key: input(f"{text}: ").strip() for key, text in text_prompts.items()}
    for key, text in int_prompts.items():
        value = input(f"{text}: ").strip()
        while not value.isdecimal():
            value = input(f"Please enter a whole number. {text}: ").strip()
        record[key] = int(value)
    return pd.DataFrame([record])

def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "adult.csv"
    try:
        df = open_dataset(path)
    except FileNotFoundError:
        sys.exit(f"Cannot find '{path}'. Put adult.csv in this folder or pass its path.")
    while True:
        print("\n1) Explain a dataset record  2) Enter a new person  3) Evaluate all records  4) Exit")
        choice = input("Choose: ").strip()
        if choice == "1":
            n = input(f"Record number (1-{len(df)}): ").strip()
            if n.isdecimal() and 1 <= int(n) <= len(df):
                explain(df, int(n) - 1)
            else:
                print("Invalid record number.")
        elif choice == "2":
            explain(ask_user(), 0)
        elif choice == "3":
            evaluate(df)
        elif choice == "4":
            break

if __name__ == "__main__":
    main()
