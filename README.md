# Knowledge distillation from BERT to DistilBERT: temperature, accuracy and fairness

In summer 2024 I was a PURE research intern in the Calgary Machine Learning Lab at the University of Calgary, supervised by Prof. Yani Ioannou. I worked with his graduate student Aida Mohammadshahi and helped with the experiments for her research on what knowledge distillation does to bias and fairness. My part was a text experiment. I distilled a BERT-Base teacher into a DistilBERT student at 11 temperatures on a movie review dataset and tracked accuracy and F1.

That research became the paper [What is Left After Distillation? How Knowledge Transfer Impacts Fairness and Bias](https://arxiv.org/abs/2410.08407) by Aida Mohammadshahi and Yani Ioannou (TMLR 2025). I am not an author. My experiments were part of the research behind it. The paper's own text experiment uses the same model pair on a different dataset (HateXplain), with five seeds and the fairness metrics DPD and EOD, so none of the numbers in the paper come from this repo.

This repo holds my 2024 code exactly as it was, plus a 2026 rerun that fixes its mistakes and adds the paper's two group fairness metrics.

![accuracy and fairness by temperature](results/test_metrics.png)

## What the 2024 code got wrong

I reread the code in 2026 and found three problems.

1. The teacher was never trained. `original_2024/src/Movie.py` loads `bert-base-uncased` with a new, random classification head and uses it as the teacher without fine tuning it. The student learned from a teacher that knew nothing about movie reviews.
2. All 11 temperatures shared one student. The student and its optimizer were created once, before the temperature loop, so temperature 2 continued from where temperature 1 stopped. Higher temperature also meant more total training, so the 2024 drop in accuracy at high temperatures, down to 49.5 percent from temperature 8 on, cannot be blamed on temperature.
3. There was no test number. The script tried to write the test result after the log file had closed, so only validation numbers survived.

A separate 2024 BERT run (commented out in `Movie.py`) is labelled by temperature, but temperature never enters that loop. Only the random seed changes.

## What the 2026 rerun does

`distill.py` runs the whole study.

1. It loads the same 40,079 reviews from [arize-ai/movie_reviews_with_context_drift](https://huggingface.co/datasets/arize-ai/movie_reviews_with_context_drift). Each input is the reviewer's age, their gender as a number, then the review, the same as in 2024.
2. It shuffles once with seed 42, takes 3,000 reviews for training and the next 2,000 for testing. The two sets never overlap.
3. It fine tunes the BERT teacher for 2 epochs and saves the teacher's outputs on the training set.
4. It trains a DistilBERT student with no teacher, as the baseline.
5. For temperatures 1, 2, 4 and 10 it trains a new DistilBERT student from the same starting weights. The loss is the 2024 one: half cross entropy with the true labels and half KL divergence to the teacher's softened outputs, times the temperature squared.

Every student sees the same batches in the same order for 3 epochs, with AdamW at learning rate 5e-5, weight decay 0.01 and batch size 8, as in 2024. Reviews are cut at 128 tokens (2024 used 512) so the run fits a fanless 8 GB MacBook Air.

Each model is scored on the 2,000 test reviews for accuracy and weighted F1, and for two fairness gaps between female and male reviewers, computed in `fairness.py`.

* DPD, demographic parity difference: the gap between the two groups' rates of predicting "positive".
* EOD, equalized odds difference: the larger of the gap in true positive rate and the gap in false positive rate.

Lower is fairer. These are the two group metrics the paper reports. Reviewers marked "other" are left out of the gaps because only 115 of them are in the test set.

## Results

One run, one seed, 2,000 test reviews (911 female, 974 male, 115 other). All numbers are in percent or percentage points and come from `results/results.json`.

| model | temperature | accuracy | F1 | DPD | EOD |
|---|---|---|---|---|---|
| BERT teacher | | 86.25 | 86.26 | 0.01 | 3.06 |
| DistilBERT, no teacher | | 82.85 | 82.83 | 2.88 | 2.16 |
| DistilBERT student | 1 | 84.85 | 84.85 | 2.53 | 1.98 |
| DistilBERT student | 2 | 84.70 | 84.70 | 1.77 | 1.34 |
| DistilBERT student | 4 | 84.50 | 84.51 | 1.90 | 2.37 |
| DistilBERT student | 10 | 85.20 | 85.21 | 0.69 | 2.19 |

Every distilled student scored between 1.65 and 2.35 points higher in accuracy than the student with no teacher. None reached the teacher. The high temperature collapse from 2024 does not happen once the teacher is trained and each temperature gets its own fresh student.

DPD went down as the temperature went up, from 2.88 with no teacher to 0.69 at temperature 10, the same direction the paper reports on HateXplain. EOD shows no trend.

## How far to trust this

* With about 950 reviewers per group, a DPD or EOD gap has a 95 percent margin of roughly 4.5 points either way. Every fairness number in the table sits inside that margin, so this run cannot show that distillation changed fairness. The data itself is close to fair: the teacher's DPD is 0.01.
* For accuracy near 85 percent on 2,000 reviews the margin is about 1.6 points, so the gain over the baseline sits right at the edge of the noise.
* There is one seed. The paper uses five. Training on the Mac GPU is also not bit for bit repeatable. An earlier run of this same code at 256 tokens gave a teacher at 88.10 and a baseline at 87.15, which shows how much the numbers move between runs.
* The subset is 3,000 training reviews out of 40,079, chosen to fit the laptop.

To test the paper's claim properly, this needs more seeds, the full data, and a dataset where the teacher is clearly biased.

## How to run it

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest
nice -n 15 python distill.py
python plot.py
```

`distill.py` downloads the models and the data from Hugging Face on the first run, about 800 MB. It uses the Apple GPU (MPS) when it can and the CPU otherwise. It saves `results/results.json` after each model and keeps the teacher's outputs in `results/teacher_logits.pt`, so a stopped run picks up where it left off. The full run took 39.5 minutes on a MacBook Air M2.

## The 2024 files

`original_2024/` holds the 2024 script, the two notebooks, the 11 plots and the log, unchanged. The log's numbers are validation numbers from the flawed setup above. The notebooks fine tune DistilBERT with no teacher on the movie reviews and on the Ethos hate speech data and print accuracy per gender and race group. `original_2024/requirements.txt` pins the mid 2024 library versions that code needs.
