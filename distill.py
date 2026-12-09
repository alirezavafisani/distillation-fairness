import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from fairness import dpd, eod

SEED = 42
TRAIN_SIZE = 3000
TEST_SIZE = 2000
MAX_LEN = 128
BATCH = 8
LR = 5e-5
WEIGHT_DECAY = 0.01
TEACHER_EPOCHS = 2
STUDENT_EPOCHS = 3
ALPHA = 0.5
TEMPERATURES = [1, 2, 4, 10]
RESULTS = "results/results.json"
LOGITS = "results/teacher_logits.pt"

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_data():
    # The same 40,079 reviews the 2024 code used.
    path = hf_hub_download("arize-ai/movie_reviews_with_context_drift", "production.csv", repo_type="dataset")
    df = pd.read_csv(path)

    # Same input as 2024: age, gender as a number, then the review.
    gender = df["gender"].map({"female": "0", "male": "1", "other": "2"})
    df["input"] = df["age"].astype(str) + " " + gender + " " + df["text"]
    df["y"] = (df["label"] == "positive").astype(int)

    # One fixed shuffle, then a train part and a test part that never overlap.
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    return df[:TRAIN_SIZE], df[TRAIN_SIZE:TRAIN_SIZE + TEST_SIZE]


def tokenize(tokenizer, df):
    enc = tokenizer(list(df["input"]), padding="max_length", truncation=True,
                    max_length=MAX_LEN, return_tensors="pt")
    return enc["input_ids"], enc["attention_mask"], torch.tensor(df["y"].values)


def new_model(name):
    # Seeding first means every student starts from the very same classifier head.
    set_seed(SEED)
    return AutoModelForSequenceClassification.from_pretrained(name, num_labels=2).to(device)


def train(model, ids, mask, labels, epochs, teacher_logits=None, temperature=None):
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    order_seed = torch.Generator().manual_seed(SEED)
    model.train()
    for epoch in range(epochs):
        t0 = time.time()
        order = torch.randperm(len(labels), generator=order_seed)
        total = 0.0
        for start in range(0, len(order), BATCH):
            i = order[start:start + BATCH]
            logits = model(input_ids=ids[i].to(device), attention_mask=mask[i].to(device)).logits
            loss = F.cross_entropy(logits, labels[i].to(device))

            if teacher_logits is not None:
                # Same loss as 2024: half cross entropy, half KL to the teacher's soft labels.
                t = temperature
                soft_student = F.log_softmax(logits / t, dim=1)
                soft_teacher = F.softmax(teacher_logits[i].to(device) / t, dim=1)
                kd = F.kl_div(soft_student, soft_teacher, reduction="batchmean") * t * t
                loss = (1 - ALPHA) * loss + ALPHA * kd

            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(i)
        print(f"  epoch {epoch + 1}: train loss {total / len(labels):.4f}, {(time.time() - t0) / 60:.1f} min", flush=True)


@torch.no_grad()
def predict(model, ids, mask):
    model.eval()
    out = []
    for start in range(0, len(ids), 32):
        out.append(model(input_ids=ids[start:start + 32].to(device),
                         attention_mask=mask[start:start + 32].to(device)).logits.cpu())
    return torch.cat(out)


def score(model, ids, mask, labels, gender):
    preds = predict(model, ids, mask).argmax(dim=1).numpy()
    labels = labels.numpy()
    # Fairness between female and male reviewers. "other" has too few test reviews to measure.
    two = np.isin(gender, ["female", "male"])
    return {"accuracy": round(accuracy_score(labels, preds) * 100, 2),
            "f1": round(f1_score(labels, preds, average="weighted") * 100, 2),
            "dpd": dpd(preds[two], gender[two]),
            "eod": eod(labels[two], preds[two], gender[two])}


def save(results):
    with open(RESULTS, "w") as f:
        json.dump(results, f, indent=2)


def main():
    start = time.time()
    train_df, test_df = load_data()
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")  # DistilBERT uses the same vocabulary
    train_ids, train_mask, train_y = tokenize(tokenizer, train_df)
    test_ids, test_mask, test_y = tokenize(tokenizer, test_df)
    test_gender = test_df["gender"].values

    settings = {"seed": SEED, "train_size": TRAIN_SIZE, "test_size": TEST_SIZE,
                "max_tokens": MAX_LEN, "batch_size": BATCH, "learning_rate": LR,
                "weight_decay": WEIGHT_DECAY, "teacher_epochs": TEACHER_EPOCHS,
                "student_epochs": STUDENT_EPOCHS, "alpha": ALPHA, "device": str(device)}
    results = {"settings": settings, "teacher": None, "baseline": None, "students": []}

    # A stopped run picks up where it left off, if the settings did not change.
    if os.path.exists(LOGITS) and os.path.exists(RESULTS):
        with open(RESULTS) as f:
            saved = json.load(f)
        if saved["settings"] == settings:
            results = saved

    # 1. Fine tune the teacher on the labels, then keep its outputs on the training set.
    if results["teacher"] is None:
        print("teacher: BERT", flush=True)
        t0 = time.time()
        teacher = new_model("bert-base-uncased")
        train(teacher, train_ids, train_mask, train_y, TEACHER_EPOCHS)
        results["teacher"] = score(teacher, test_ids, test_mask, test_y, test_gender)
        results["teacher"]["minutes"] = round((time.time() - t0) / 60, 1)
        torch.save(predict(teacher, train_ids, train_mask), LOGITS)
        print("  test", results["teacher"], flush=True)
        del teacher
        if device.type == "mps":
            torch.mps.empty_cache()
        save(results)
    teacher_logits = torch.load(LOGITS)

    # 2. A student with no teacher, to compare against.
    if results["baseline"] is None:
        print("baseline: DistilBERT, no teacher", flush=True)
        t0 = time.time()
        student = new_model("distilbert-base-uncased")
        train(student, train_ids, train_mask, train_y, STUDENT_EPOCHS)
        results["baseline"] = score(student, test_ids, test_mask, test_y, test_gender)
        results["baseline"]["minutes"] = round((time.time() - t0) / 60, 1)
        print("  test", results["baseline"], flush=True)
        del student
        save(results)

    # 3. A fresh student for every temperature.
    done = [row["temperature"] for row in results["students"]]
    for t in [t for t in TEMPERATURES if t not in done]:
        print(f"student: DistilBERT, temperature {t}", flush=True)
        t0 = time.time()
        student = new_model("distilbert-base-uncased")
        train(student, train_ids, train_mask, train_y, STUDENT_EPOCHS, teacher_logits, t)
        row = {"temperature": t, **score(student, test_ids, test_mask, test_y, test_gender)}
        row["minutes"] = round((time.time() - t0) / 60, 1)
        results["students"].append(row)
        print("  test", row, flush=True)
        del student
        save(results)

    results["minutes_this_run"] = round((time.time() - start) / 60, 1)
    save(results)
    print(f"done in {results['minutes_this_run']} minutes")


if __name__ == "__main__":
    main()
