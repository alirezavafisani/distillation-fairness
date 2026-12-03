# Knowledge distillation from BERT to DistilBERT across temperatures

A small student model can learn from a big teacher model. The teacher gives soft answers, and a
setting called temperature decides how soft they are. This study asks one question. When you
raise the temperature, what happens to the student?

This started as a summer 2024 PURE research award project at the University of Calgary, in the
Calgary Machine Learning Lab with Prof Yani Ioannou. A reread of the code in 2026 showed it did
not test what it was meant to test, so the study was run again the right way, on a smaller
scale. The 2024 code and its numbers stay unchanged in `original_2024/`.

![test accuracy by temperature](results/test_accuracy.png)

## What the 2024 code got wrong

**The teacher was never trained.** `original_2024/src/Movie.py` loads BERT straight from
`bert-base-uncased`, with a new classification head that starts random, and never fine tunes
it. The student was learning from a teacher that knew nothing about movie reviews.

**All eleven temperatures shared one student.** The student and its optimizer were made once,
before the loop over temperatures. Temperature 2 picked up where temperature 1 ended, which made
temperature 8 the 22nd to 24th epoch of one model. A higher temperature also meant
more training, and the 2024 table cannot tell the two apart. The drop in accuracy as the
temperature went up, and the collapse to one answer for every review from temperature 8 on,
cannot be pinned on temperature.

**There was no test number.** The script wrote the test result after the log file was already
closed, so only validation numbers survived.

## What the rerun does

`distill.py` runs the whole study.

1. It loads the same data as 2024, the 40,079 reviews in `production.csv` from
   [arize-ai/movie_reviews_with_context_drift](https://huggingface.co/datasets/arize-ai/movie_reviews_with_context_drift).
   Each input is the reviewer's age, their gender as a number, then the review, the same as
   2024.
2. It shuffles the reviews once with seed 42 and takes the first 3,000 for training and the next
   2,000 for testing. The two sets never overlap, and no model sees the test set until it is
   done training.
3. It fine tunes the BERT teacher on the 3,000 training reviews for 2 epochs, scores it on the
   test set, and saves its outputs on the training set.
4. It trains a DistilBERT student with no teacher, as the baseline.
5. For each temperature (1, 2, 4, 8 and 11) it trains a new DistilBERT student from the same
   starting weights, using the same loss as 2024: half cross entropy with the true labels and
   half KL divergence to the teacher's softened outputs, times the temperature squared.

Every student sees the same batches in the same order for 3 epochs, with AdamW at learning
rate 5e-5, weight decay 0.01 and batch size 8, the 2024 settings. Reviews are cut at 256 tokens
(2024 used 512) to fit the laptop. Then `plot.py` draws the chart above.

The subset is there because of the hardware. The rerun ran on a fanless MacBook Air M2 with
8 GB of memory, and at the measured speed the full 28,055 review training set would have taken
over five hours for the teacher alone.

## Results

Test accuracy and weighted F1 on the same 2,000 held out reviews, in percent. Numbers come from
`results/results.json`.

| model | temperature | test accuracy | test F1 | minutes to train |
|---|---|---|---|---|
| BERT teacher | | 88.10 | 88.09 | 35.8 |
| DistilBERT, no teacher | | 87.15 | 87.04 | 9.6 |
| DistilBERT student | 1 | 89.40 | 89.37 | 11.2 |
| DistilBERT student | 2 | 89.15 | 89.14 | 10.5 |
| DistilBERT student | 4 | 89.10 | 89.09 | 10.9 |
| DistilBERT student | 8 | 88.20 | 88.21 | 11.3 |
| DistilBERT student | 11 | 88.50 | 88.48 | 11.7 |

Every student that learned from the teacher scored higher than the student with no teacher. The
best was temperature 1, at 89.40 percent against 87.15 for the baseline, a gain of 2.25 points.
Accuracy slips a little at temperatures 8 and 11, but nothing collapses, and the weakest
distilled student (temperature 8) still scored 88.20. The students at temperatures 1, 2 and 4
also came out slightly ahead of the teacher itself, by 1.0 to 1.3 points, which is about the
size of the noise below.

**How far to trust this.** Each row is one run with one seed. With 2,000 test reviews, an
accuracy near 89 percent has a 95 percent margin of about 1.4 points either way, so read gaps of
about a point as noise. The 2.25 point gain at temperature 1 is clear of that, while the 1.05
point gain at temperature 8 is not. The 2024 story, that higher temperatures wreck the student,
does not hold up once the teacher is trained and every temperature gets its own fresh student.
Training on the Mac GPU is not bit for bit repeatable, so a rerun can move the last digit.

## How to rerun

```
python -m venv ~/.venvs/pure2024
source ~/.venvs/pure2024/bin/activate
pip install -r requirements.txt
nice -n 15 python distill.py
python plot.py
```

`distill.py` downloads the two models and the data from Hugging Face on its first run, about
800 MB. It uses the Apple GPU (MPS) when it can and the CPU otherwise. It saves no models, only
`results/results.json`, which it updates after each model so a stopped run keeps what it
finished. The whole run
took 102.5 minutes on the M2 Air, 35.8 of them for the teacher.

## The 2024 run, for the record

`original_2024/` holds the 2024 script, the two baseline notebooks, the eleven plots and the
log, exactly as they were. Its numbers are validation numbers from the flawed setup above. Best
validation accuracy went from 91.63 percent at temperature 1 down to 86.31 percent at
temperature 8, and from the third epoch at temperature 8 onward the student called every review
the same class and sat at 49.50 percent. The notebooks fine tune DistilBERT with no teacher
(92.76 percent best validation accuracy on movie reviews, trained on about nine times the data
the rerun used, so it does not compare with the 87.15 above) and run a fairness check on the Ethos
hate speech data. One notebook scores the movie review model on Ethos labels, which is a model
trained on one task checked on another. `original_2024/requirements.txt` pins the mid 2024
library versions that code needs.
