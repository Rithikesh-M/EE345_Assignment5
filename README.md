# Power-System Fault Classification with Neural Networks

Classifies electrical faults on a three-phase transmission line from six instantaneous measurements (three line currents, three line voltages). The interesting part is the comparison of three ways to frame the same problem for a neural network: regression on the label bits, multi-label classification, and multi-class classification.

## Data

`classData.csv` (included), from [Kaggle: Electrical Fault Detection and Classification](https://www.kaggle.com/datasets/esathyaprakash/electrical-fault-detection-and-classification). 7,861 samples.

- Inputs: `Ia, Ib, Ic, Va, Vb, Vc`
- Label: four bits `[G, C, B, A]` indicating which phases and ground are involved, which map to six fault types:

| Class | Bits | Samples |
|---|---|---|
| No fault | 0000 | 2,365 |
| LG (single line to ground) | 1001 | 1,129 |
| LL (line to line) | 0011 | 1,004 |
| LLG (double line to ground) | 1011 | 1,134 |
| LLL (three phase) | 0111 | 1,096 |
| LLLG (three phase to ground) | 1111 | 1,133 |

## Setup shared by all models

70/30 stratified split (5,502 train / 2,359 test), `RobustScaler` fit on the training set. Every model is the same small MLP, 6 → 16 → 8 → output, with BatchNorm, dropout 0.25, Adam (lr 1e-3, weight decay 1e-4), batch size 256, 1,000 epochs.

## Three formulations

| # | Formulation | Output / loss | Test result |
|---|---|---|---|
| 1 | Regression on the 4 bits | 4 linear outputs, MSE, round and clamp to {0, 1} | bit-level macro F1 0.930 |
| 2 | Multi-label | 4 logits, `BCEWithLogitsLoss`, threshold 0.5 | bit-level macro F1 0.939 |
| 3 | Multi-class | 6 logits, cross-entropy | accuracy 81.4%, macro F1 0.775 |

Per-class test F1 for the multi-class model: No fault 0.97, LG 0.91, LL 0.92, LLG 0.91, LLL 0.53, LLLG 0.41. Almost all of the error is LLL vs. LLLG confusion; the other four classes are separated cleanly.

Observations from the confusion matrices:

- In formulations 1 and 2, the ground bit `G` is by far the hardest to predict (F1 0.83–0.84 vs. ≥ 0.95 for the phase bits). This is the same LLL/LLLG ambiguity seen from a different angle.
- Predicting bits independently produces label patterns that correspond to no physical fault (for example `0100` or `1000`). The multi-class formulation rules those out by construction, which is why it is the preferred framing even though the bit-level scores look higher on paper.

## Extension: fault vs. no fault

Collapsing all fault types into one class and reusing the multi-class setup gives a binary detector with **98.8% test accuracy**: every no-fault sample is caught (recall 1.00) and 98.3% of faults are flagged, with zero false alarms.

## Running it

```bash
pip install -r requirements.txt
jupyter notebook fault_classification_dnn.ipynb
```

All five models train in a few minutes on CPU.

## Layout

```
fault_classification_dnn.ipynb   data prep, the three formulations, discussion, binary extension
classData.csv                    dataset
requirements.txt
```
