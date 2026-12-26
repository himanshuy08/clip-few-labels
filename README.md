# How many labelled photos does CLIP need?

**And how many wrong labels cancel the benefit?**

CLIP can classify photos from text descriptions alone, with no training photos
("zero-shot"). This project asks when it is worth labelling a few photos as well,
and what happens when some of those labels are wrong. The test case is satellite
photos of 10 types of land.

> **The methods here are not new.** This is a small evaluation study of existing
> ideas. CLIP is frozen, and only a small linear classifier is trained.

## Short answer

- **One correctly labelled photo per class is enough** to beat CLIP with no labels: 53.6%
  or 63.6%, depending on the classifier's starting point, against 47.5%.
- **Wrong labels hurt most when photos are few.** With 1 photo per class, 20% wrong labels
  cancels the benefit. With 8 or more, even 40% does not.

![Accuracy vs wrong labels](results/accuracy_vs_wrong_labels.png)

### At a glance

| | |
|---|---|
| **Task** | Few-shot classification with noisy labels |
| **Model** | CLIP ViT-B/32, frozen, plus a small linear classifier |
| **Compared** | Zero-shot, linear classifier from a random start, linear classifier started from CLIP's text features |
| **Data** | EuroSAT RGB: 27,000 satellite photos, 10 classes |
| **Hardware** | GTX 1650 Ti, 4 GB |

**Contents:** [Main results](#main-results) · [Method](#method) · [Limits](#limits) ·
[Run it](#run-it) · [Credits](#credits)

## Main results

Test accuracy on 5,000 photos. **Zero-shot CLIP scores 47.5%.** The other numbers are
the mean ± standard deviation over 5 seeds.

| Photos per class | Start | Correct labels | 20% wrong | 40% wrong |
|---|---|---|---|---|
| 1 | random | 53.6 ± 2.0 | 37.5 ± 2.6 | 29.6 ± 2.5 |
| 1 | CLIP | 63.6 ± 5.8 | 46.1 ± 6.6 | 36.5 ± 6.0 |
| 2 | random | 66.9 ± 3.5 | 50.5 ± 4.5 | 38.6 ± 3.0 |
| 2 | CLIP | 72.9 ± 3.4 | 56.1 ± 5.0 | 45.1 ± 2.5 |
| 4 | random | 74.8 ± 3.0 | 57.4 ± 5.1 | 41.8 ± 6.9 |
| 4 | CLIP | 77.3 ± 2.3 | 62.5 ± 3.7 | 49.1 ± 6.1 |
| 8 | random | 81.0 ± 0.8 | 67.7 ± 4.0 | 52.6 ± 3.7 |
| 8 | CLIP | 81.8 ± 0.7 | 70.6 ± 3.6 | 57.2 ± 3.3 |
| 16 | random | 86.1 ± 0.8 | 74.3 ± 2.7 | 58.3 ± 3.6 |
| 16 | CLIP | 85.9 ± 0.8 | 77.4 ± 2.2 | 65.2 ± 2.7 |

![Accuracy vs photos per class](results/accuracy_vs_photos.png)

### Where does each method first beat zero-shot?

Fewest photos per class, out of the values tested (1, 2, 4, 8, 16):

| Wrong labels | Random start: on average / in all 5 seeds | CLIP start: on average / in all 5 seeds |
|---|---|---|
| 0% | 1 / 1 | 1 / 1 |
| 20% | 2 / 4 | 2 / 2 |
| 40% | 8 / 8 | 4 / 8 |

### How many wrong labels cancel the benefit?

- **1 photo per class:** 20% wrong labels is already enough, for both methods.
- **2 photos per class:** 40% is enough for both methods. 20% is not.
- **4 photos per class:** 40% is enough for the random start. The CLIP start is only
  just above zero-shot on average (49.1%), and below it in 2 of 5 seeds.
- **8 or 16 photos per class:** even 40% wrong labels does not cancel the benefit.

### Does starting from CLIP's text help?

Yes, when photos are few: +10.0 points with 1 photo per class and correct labels. With
16 photos and correct labels there is no gain (-0.2 points).

With wrong labels, the CLIP start is ahead at every photo count. **But the start is not
the only reason.** Each method also has its own learning rate, and the CLIP start's is
lower. We gave both methods the CLIP start's settings and measured the gap again, on
the validation photos:

| 40% wrong labels | Gap with own settings | Gap with the same settings |
|---|---|---|
| 1 photo per class | +5.8 | +6.5 |
| 4 photos per class | +7.2 | +7.3 |
| 16 photos per class | +7.2 | +2.6 |

With few photos, the gain comes from the start. With 16 photos, most of it comes from
the gentler training. All values are in `results/settings_check.csv`.

### Which classes improve?

![Confusion matrix](results/confusion_matrix.png)

Zero-shot CLIP finds buildings easily but confuses types of farmland. It gets only 8%
of PermanentCrop and 13% of Pasture right. With 16 photos per class, these rise to 76%
and 82%.

## Method

1. **Split the data once.** 5,000 test photos (500 per class), 500 validation photos
   (50 per class), and 21,500 in the training pool. No photo is in two parts.
2. **Turn every photo into 512 numbers with CLIP,** scale them to length 1 and save
   them. CLIP then never needs to run again.
3. **Zero-shot.** Write 5 text prompts per class, such as "a satellite photo of
   forest.", and average their text features. The class whose text is most similar to
   the photo wins. The prompts were chosen before seeing any accuracy.
4. **Train two linear classifiers** on 1, 2, 4, 8 or 16 photos per class. They differ
   in their starting weights: tiny random numbers, or CLIP's text features (which means
   it starts out equal to zero-shot).
5. **Add wrong labels.** 20% or 40% of the training labels are changed to a random
   different class. Validation and test labels stay correct.
6. **Use 5 seeds.** Each seed picks different photos. Both methods always get the same
   photos and the same wrong labels.
7. **Choose the settings on validation photos,** once per method, using correct labels.
   They then stay fixed. The test photos are used only in the final step.

| Chosen settings | Learning rate | Weight decay |
|---|---|---|
| Random start | 0.003 | 10 |
| CLIP start | 0.0001 | 10 |

Both use AdamW for 300 steps on all the training photos at once.

## Limits

- **One dataset.** Results may differ for other kinds of photos.
- **One model,** CLIP ViT-B/32. Larger CLIP models may behave differently.
- **A clean validation set.** The settings were chosen with 500 correctly labelled
  photos. That is more than the 160 training photos we ever use, and someone with few or
  unreliable labels would not have it.
- **Random wrong labels.** Real mistakes are usually between similar classes, which may
  do more or less harm.
- **5 seeds.** Small differences between the methods may be chance.
- Nearby satellite photos can look alike. We found no identical files, but photos of the
  same area could still be in both the training pool and the test set.

## Run it

Tested with Python 3.10 on Windows, on a GTX 1650 Ti with 4 GB of memory.

```
git clone https://github.com/himanshuy08/clip-few-labels.git
cd clip-few-labels
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126
python data.py        # download EuroSAT (94 MB) and make the split
python features.py    # download CLIP (605 MB) and save the features
python train.py       # choose settings and train
python evaluate.py    # test accuracy, CSV and charts
```

After the downloads, everything takes about 5 minutes on this GPU.

| File | Purpose |
|---|---|
| `data.py` | Download the photos and make the split |
| `features.py` | Turn photos and text into CLIP features |
| `train.py` | Choose settings and train the classifiers (never uses the test photos) |
| `evaluate.py` | Final test accuracy, CSV and charts |
| `splits/split.json` | The saved split |
| `results/` | All results, tuning scores and charts |

## Credits

- **CLIP:** Radford et al., *Learning Transferable Visual Models From Natural Language
  Supervision*, ICML 2021. We use `openai/clip-vit-base-patch32`.
- **CoOp:** Zhou et al., *Learning to Prompt for Vision-Language Models*, IJCV 2022.
  A well-known study of CLIP with 1 to 16 photos per class.
- **CLAP:** Silva-Rodríguez et al., *A Closer Look at the Few-Shot Adaptation of Large
  Vision-Language Models*, CVPR 2024. Studies linear classifiers that start from CLIP's
  text features.
- **EuroSAT:** Helber et al., *EuroSAT: A Novel Dataset and Deep Learning Benchmark for
  Land Use and Land Cover Classification*, IEEE JSTARS 2019.
