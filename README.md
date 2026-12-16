# IMDb Sentiment Classification: Comparative Deep Learning Evaluation

**Sarah Nicole Saenz | Graduate academic project | October 2026**

## Objective
I compared three neural-network architectures for binary text sentiment classification, examining performance on an untouched test set and the trade-offs between predictive accuracy, model complexity, and generalization.

## Results
| Model | Test accuracy | Test loss | ROC AUC | Training time | Trainable parameters |
|---|---:|---:|---:|---:|---:|
| Standard LSTM | 85.22% | 0.3412 | 0.9293 | 29.00 s | 1,034,753 |
| Stacked BiLSTM | 86.72% | 0.3172 | 0.9407 | 28.85 s | 804,993 |
| Multi-ConvNet | **88.14%** | **0.2772** | **0.9542** | 71.73 s | 1,001,601 |

The Multi-ConvNet led the independent test benchmark by 2.92 percentage points over the standard LSTM and 1.42 points over the stacked BiLSTM. The stacked BiLSTM had the fewest trainable parameters.

## Experimental design
- 50,000 labeled IMDb movie reviews supplied through the Keras dataset loader.
- Fixed training/validation split (seed 42): 20,000 training, 5,000 validation; the original 25,000-test-review split remained untouched until evaluation.
- Consistent vocabulary (10,000 tokens), sequence length (200), embedding dimensions (64), batch size (128), and maximum epochs (4).
- Adam optimizer / binary cross-entropy loss; early stopping on validation loss (patience 2, restore best weights).
- Independent evaluation using accuracy, loss and ROC AUC.

## What the training curves reveal
![Multi-ConvNet training and validation accuracy](multiconvnet-training-accuracy.png)

![Multi-ConvNet training and validation loss](multiconvnet-training-loss.png)

Multi-ConvNet validation accuracy peaked at 88.84% in epoch 2; training accuracy reached 96.76% by the last epoch, while validation accuracy declined to 87.76%. Validation loss increased from 0.2708 to 0.3602. Early stopping restored the epoch-2 checkpoint selected by validation loss, not the final epoch's weights.

![Multi-ConvNet predicted probability distribution](multiconvnet-prediction-distribution.png)

## Recommendation and business relevance
I would select Multi-ConvNet for this specific dataset because it achieved the best independent test metrics. A more compact BiLSTM remains a reasonable alternative if model size or operational constraints are important. Sentiment classification can support customer feedback analysis and voice-of-customer workflows, but this study does not demonstrate performance on actual business feedback or production deployment.

## Limitations
Each model was run once. Training times are observed Colab run times, not a controlled latency benchmark. Differences between models should be tested using multiple seeds and additional datasets; prediction confidence is not the same as accuracy. Saved outputs are preserved from the original experiment; the notebooks have not been re-run for this publication package.

## Files
- [Standard LSTM](lstm.ipynb)
- [Stacked bidirectional LSTM](stacked-bilstm.ipynb)
- [Multi-ConvNet](multiconvnet.ipynb)

Run notebooks in Jupyter or Colab with Keras and its supported backend (the original experiment used a Colab GPU), NumPy, scikit-learn, and Matplotlib. The original environment versions were not captured, so dependency compatibility and exact repeatability have not been verified. Use the Keras dataset loader rather than redistributing the entire dataset.

## Attribution
Architecture starter notebooks were adapted from [Deep Learning Illustrated](https://github.com/the-deep-learners/deep-learning-illustrated), the companion repository by Jon Krohn, Grant Beyleveld, and Aglaé Bassens, distributed under the MIT license. The original license is included. The comparative experiment, evaluation, interpretation, and project documentation reflect my academic work; the architectures and starter code are not claimed as entirely original.

Before making the repository public, confirm your course's policy on publishing adapted assignment work. No instructor handout, original assignment questions, raw reviews, or model weights are included.
