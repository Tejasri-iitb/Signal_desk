# The Signal Desk: arXiv Abstract Classifier

Epoch Zero Bootcamp, NLP Track, Capstone (Advanced).

## What I built
A system that reads a research abstract and predicts its primary arXiv category
(cs.AI, cs.CL, cs.CV, cs.LG). I collected the data myself, trained three models
(TF-IDF + Logistic Regression, LSTM, fine-tuned DistilBERT), compared them on
Macro-F1, and stress-tested them on a later-period test set.

## Data sources
- arXiv API via the `arxiv` Python package (https://arxiv.org). Thank you to arXiv
  for use of its open access interoperability.
- Main dataset: 2,000 abstracts (500 per class), mostly 2024 to 2025. cs.AI returned
  too few papers, so extra cs.AI papers from 2022 to 2023 were added. This means cs.AI
  covers a longer time span than the other classes.
- Shifted test set: 200 abstracts (50 per class) from Jan to Nov 2026.
- Only titles, abstracts, dates and categories were collected. No personal data.
- Split: 70/15/15 stratified, seed 42 (1,400 / 300 / 300).

## Results (Macro-F1)
| Model | Original test | Shifted test | Drop |
| TF-IDF + Logistic Regression | 0.756 | 0.676 | 0.080 |
| DistilBERT | 0.703 | 0.661 | 0.042 |
| LSTM (5 epochs) | 0.574 | 0.485 | 0.089 |

![results](results.png)

## Stress test
The LSTM dropped the most (0.574 to 0.485), then TF-IDF (0.756 to 0.676); DistilBERT
dropped the least (0.703 to 0.661). A likely reason is that the LSTM and TF-IDF only
know words from the training vocabulary, so newer 2026 terms are unknown to them, while
DistilBERT's pretrained subword tokens can still represent unseen terms. TF-IDF still
scores highest on the shifted set in absolute terms. With only 200 shifted texts,
differences of a few points are within noise. The LSTM was trained for only 5 epochs and
is likely undertrained.

## Error analysis
The best model on the original test set is TF-IDF + Logistic Regression. The 10 wrong
predictions with my reasons are in the notebook (section 9). 
<!-- add one sentence here about the main error pattern -->

## Bonus: "I don't know" option
Using DistilBERT on the shifted test set:
| Threshold | Coverage | Macro-precision (answered) |
| 0.0 (never abstain) | 100% | 0.680 |
| 0.7 | 71.5% | 0.752 |
| 0.8 | 57.0% | 0.831 |
| 0.9 | 34.0% | 0.639 |

Abstaining at 0.7 raises precision from 0.680 to 0.752 at 71.5% coverage. At 0.9 only about
68 texts remain, so the estimate is noisy.

## Live demo
- Model on the Hugging Face Hub: https://huggingface.co/TejasriVanaparthi/signal-desk-distilbert
- Hugging Face now requires a paid plan to host Gradio Spaces (my attempt returned
  `402 Payment Required`), so the demo runs from the
  notebook / `app.py` with a Gradio share link. Screenshots are in `demo/`.
- DistilBERT is the model deployed in the demo. It is the required Transformer model,
  though TF-IDF scored higher on this small dataset.

## How to run
1. `pip install -r requirements.txt`
2. Open the notebook in Google Colab with a GPU runtime and run all cells
   (data collection from arXiv takes about 15 minutes).
3. To launch the demo: `python app.py`
