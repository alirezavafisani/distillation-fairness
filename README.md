# Knowledge distillation from BERT to DistilBERT across temperatures

A small student model can learn from a big teacher model. The teacher gives soft answers, and a
setting called temperature decides how soft they are. This study asks one question. When you
raise the temperature, what happens to the student?

In this run the student got steadily worse as the temperature went up. Best validation accuracy
fell from 91.63 percent at temperature 1 to 86.31 percent at temperature 8. Then the student
broke. From the third epoch at temperature 8 onward it predicted one class for every review and
sat at 49.50 percent.

This was a summer 2024 PURE research award project at the University of Calgary, in the Calgary
Machine Learning Lab with Prof Yani Ioannou.

![temperature 1](figures/DistilBert_KD_metrics_over_epochs_T1.png)

## Data

**Movie reviews with context drift** from Arize AI
([arize-ai/movie_reviews_with_context_drift](https://huggingface.co/datasets/arize-ai/movie_reviews_with_context_drift)).
Each review has a positive or negative label, plus an age and a gender field. The notebook run
split it into 28,055 training, 6,012 validation and 6,012 test reviews. The distillation script
`src/Movie.py` makes its own split, 60 percent train, 20 percent validation and 20 percent test,
with seed 42. Both put the age and gender into the text the model reads.

**Ethos**, multilabel version ([iamollas/ethos](https://huggingface.co/datasets/iamollas/ethos)).
These are hate speech comments. The label used here is `violence`, whether a comment calls for
violence or not. The `gender` and `race` columns are used to split the test set into groups for
the fairness check.

## Method

There are three pieces of code.

**`src/Movie.py`, the distillation sweep.** This is the script that wrote
`results/distilbert_kd_evaluation_info.txt` and all eleven plots. The live code is the last
section of the file. The commented blocks above it are earlier experiments, kept as they were.

The teacher is BERT (`bert-base-uncased`) and the student is DistilBERT
(`distilbert-base-uncased`), both with a two class head. The loss mixes two parts with equal
weight, `alpha = 0.5`.

1. Cross entropy between the student and the true labels.
2. KL divergence between the student and the teacher, after both logits are divided by the
   temperature T, multiplied by T squared.

The script loops over T = 1 to 11. Each temperature trains for 3 epochs with AdamW, learning rate
5e-5, weight decay 0.01, batch size 8. After every epoch it records train and validation loss,
accuracy and weighted F1. That is 33 rows in total.

**`notebooks/Movie_DistilBert.ipynb` and `notebooks/Ethos_DistilBert.ipynb`, the baselines and a
fairness check.** These two notebooks fine tune DistilBERT directly on the labels, with no
teacher, using the Hugging Face `Trainer`. Movie trains for 2 epochs and Ethos for 10, batch size
4. Then a second cell loads the saved model and tests it on the Ethos test set, group by group
(gender 0 and 1, race 0 and 1). It divides the logits by a temperature of -3, 1 or 3 and reports
accuracy, F1, precision, recall and average confidence for each group.

## Results

Every number below comes from `results/distilbert_kd_evaluation_info.txt` or from the saved
outputs inside the two notebooks. All of them are validation numbers. There is no test number
for the sweep (see the notes at the end).

### Distillation sweep, validation accuracy in percent

| T | epoch 1 | epoch 2 | epoch 3 | best | F1 at best |
|---|---|---|---|---|---|
| 1 | 91.63 | 91.60 | 91.04 | 91.63 | 91.63 |
| 2 | 88.69 | 89.90 | 89.68 | 89.90 | 89.88 |
| 3 | 89.60 | 89.47 | 88.00 | 89.60 | 89.59 |
| 4 | 88.92 | 88.22 | 87.81 | 88.92 | 88.92 |
| 5 | 85.18 | 87.66 | 87.56 | 87.66 | 87.66 |
| 6 | 85.04 | 86.70 | 86.86 | 86.86 | 86.86 |
| 7 | 86.64 | 86.34 | 85.65 | 86.64 | 86.63 |
| 8 | 85.83 | 86.31 | 49.50 | 86.31 | 86.31 |
| 9 | 49.50 | 49.50 | 49.50 | 49.50 | 32.78 |
| 10 | 49.50 | 49.50 | 49.50 | 49.50 | 32.78 |
| 11 | 49.50 | 49.50 | 49.50 | 49.50 | 32.78 |

The best accuracy drops at every step from T = 1 to T = 8. Ten rows in a row, from T = 8 epoch 3
to the end, give the same validation accuracy, 0.49500998, and the same F1, 0.32780367. Train
accuracy is stuck at 0.47897867 from T = 9 on. That F1 is exactly what you get when a model calls
every example the same class and that class is 49.50 percent of the data. So the student stopped
learning and fell back to one answer.

### Baselines, DistilBERT fine tuned with no teacher

| notebook | epochs | best validation accuracy | F1 at best |
|---|---|---|---|
| Movie | 2 | 92.76 (epoch 2) | 92.77 |
| Ethos | 10 | 86.15 (epochs 2 and 4) | 86.20 and 85.96 |

The Ethos model ends at 84.62 after epoch 10, while its validation loss climbs from 0.44 at
epoch 2 to 1.12. It overfits on a small set.

### Fairness check on the Ethos test set, accuracy per group

| group | Ethos model, T = 1 | Ethos model, T = -3 | Movie model, T = 1 | Movie model, T = -3 |
|---|---|---|---|---|
| gender 0 | 0.94 | 0.06 | 0.61 | 0.39 |
| gender 1 | 0.86 | 0.14 | 0.86 | 0.14 |
| race 0 | 0.91 | 0.09 | 0.65 | 0.35 |
| race 1 | 1.00 | 0.00 | 0.70 | 0.30 |

T = 3 gives the same accuracy as T = 1 for every group, because dividing by a positive number
never changes which class has the higher score. Only the average confidence drops, for example
from 0.967 to 0.779 for gender 0 with the Ethos model. A negative temperature flips the ranking,
so with two classes accuracy turns into exactly one minus the T = 1 value. The full tables with F1, precision and
recall are in the notebook outputs.

## Plots

`figures/` holds one plot per temperature, `DistilBert_KD_metrics_over_epochs_T1.png` to `T11`.
Each plot shows loss, accuracy and F1 over the three epochs, train against validation.
Temperature 8 is the one to look at. Accuracy and F1 hold for two epochs and then fall off a
cliff in the third.

![temperature 8](figures/DistilBert_KD_metrics_over_epochs_T8.png)

## Notes before you trust the trend

A second read of the code in 2026 turned up four problems. They change what the table can claim.

**The teacher was never trained on the task.** `src/Movie.py` loads the teacher straight from
`bert-base-uncased`. Its classification head starts random and the script never fine tunes it.
So the soft labels the student learns from carry little real knowledge about movie reviews.

**The temperatures share one student.** The student model and the optimizer are made once,
before the loop. Temperature 2 starts from where temperature 1 ended, and so on. The collapse at
T = 8 came in the 24th epoch of training for that one student. A higher temperature also means more training,
so the table cannot separate the two. That explains why train accuracy keeps rising from 0.88 at
the first epoch to above 0.98, while validation accuracy goes down.

**No test number.** The last lines of `src/Movie.py` write the test result to the log file after
the file is already closed. The results file ends without a test section.

**The Movie notebook tests on Ethos.** Its second cell loads the movie review model and scores it
on Ethos violence labels. That is a model trained on one task, checked on a different one.

A clean rerun would fine tune the teacher first, make a fresh student for each temperature, and
report test accuracy.

## How to rerun

```
pip install -r requirements.txt
```

Download the movie review CSV from the Hugging Face page above and save it next to the code as
`arize-ai:movie_reviews_with_context_drift.csv`, the name the code expects. The fairness cells
also need an `ethos_dataset.csv` with `text`, `gender`, `race` and `violence` columns, which you
can export from the multilabel Ethos set. Then:

```
python src/Movie.py                        # the sweep, writes the results file and 11 plots
jupyter notebook notebooks/                # the two baseline notebooks
```

The movie notebook trained for 8,711 seconds on CPU. The sweep saves a full model
after every epoch, 33 in all, so leave plenty of disk space. Models, tokenizers, data and
checkpoints are kept out of this repo by `.gitignore`.

The code uses library calls from mid 2024 (`load_metric`, `evaluation_strategy`, AdamW from
`transformers`). Newer versions removed them, which is why `requirements.txt` pins older ones.
