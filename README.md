# IMDB Dense Neural Network Sentiment Classifier

This repository contains a CS478 deep learning notebook that builds a dense neural network for binary sentiment classification using the IMDB movie review dataset. The project uses Keras to preprocess review text, train an embedding based neural network, evaluate predictions with validation accuracy and ROC AUC, and compare a baseline model with an attempted improved model.

## Project Overview

The project demonstrates how text can be represented numerically for neural network classification. The notebook loads the IMDB review dataset, restricts the vocabulary to the most frequent words, pads reviews to a fixed length, trains a dense neural network with an embedding layer, and evaluates how well the model predicts positive or negative movie reviews.

The notebook also inspects individual predictions, identifies true positives, true negatives, and false positives, and visualizes the prediction distribution and ROC curve.

## Dataset

The project uses the Keras IMDB movie review dataset.

```text
Training reviews: 25,000
Validation reviews: 25,000
Task: Binary sentiment classification
Labels: 0 for negative review, 1 for positive review
Vocabulary size used: 5,000 words
Words skipped: Top 50 most frequent words
Maximum review length: 100 tokens
Padding and truncation: Pre
```

## Preprocessing

The notebook prepares the review data by:

- Loading tokenized IMDB reviews from Keras
- Restricting reviews to the 5,000 most common words
- Skipping the 50 most frequent words
- Creating a word index and reverse word index
- Decoding example reviews back into readable text
- Padding and truncating each review to 100 tokens
- Using binary labels for sentiment classification

## Baseline Model

The baseline model uses an embedding layer followed by a dense classifier.

```text
Embedding dimension: 64
Vocabulary size: 5,000
Input length: 100
Flatten layer
Dense layer: 64 units, ReLU activation
Dropout: 0.5
Output layer: 1 unit, sigmoid activation
Loss function: Binary cross entropy
Optimizer: Adam
Epochs: 4
Batch size: 128
```

## Baseline Model Summary

```text
Embedding parameters: 320,000
Dense parameters: 409,664
Output parameters: 65
Total parameters: 729,729
Trainable parameters: 729,729
```

## Baseline Results

The baseline model achieved its best validation accuracy after the first epoch.

```text
Best base epoch: 1
Best base validation accuracy: 84.80 percent
ROC AUC: 92.76
```

Training accuracy continued to rise after the first epoch, but validation performance decreased, showing overfitting.

## Prediction Analysis

The notebook analyzes model predictions by:

- Plotting a prediction probability histogram
- Drawing a threshold line at 0.5
- Computing ROC AUC
- Plotting the ROC curve
- Creating a DataFrame of predicted probabilities and true labels
- Listing confident true positives
- Listing confident true negatives
- Listing confident false positives
- Decoding a false positive review for manual inspection

## Improved Model Attempt

The notebook also tests a larger model with modified hyperparameters.

```text
Embedding dimension: 128
Dense layer size: 128
Dropout: 0.3
Learning rate: 0.0005
Epochs: 8
Batch size: 64
Early stopping: Enabled
Best model checkpoint: Enabled
```

## Improved Model Results

The improved model did not outperform the baseline model.

```text
Base best validation accuracy: 84.80 percent
Improved best validation accuracy: 84.58 percent
Improved ROC AUC: 92.57
```

This comparison is useful because it shows that increasing model size does not always improve validation performance. The baseline model performed slightly better on this run.

## Key Takeaways

- Embedding layers can convert tokenized text into trainable vector representations.
- Dense neural networks can perform binary sentiment classification on movie reviews.
- Validation accuracy and ROC AUC provide different views of model performance.
- The baseline model showed overfitting after the first epoch.
- The attempted improved model did not outperform the baseline, making the baseline the stronger result for this notebook.
- Prediction histograms and ROC curves help evaluate classifier confidence and threshold behavior.

## Technologies Used

- Python
- Keras
- TensorFlow backend
- pandas
- Matplotlib
- scikit-learn
- Jupyter Notebook
- Google Colab

## Repository Structure

```text
.
├── Jason_Stys_CS478_01_CA11_NLP_Dense.ipynb
├── Jason Stys CS478-01 CA11 NLP Dense.pdf
├── README.md
└── requirements.txt
```

Optional generated folders after running the notebook:

```text
model_output/
├── dense_base/
└── dense_improved/
```

## How to Run

Clone the repository.

```bash
git clone https://github.com/your-username/imdb-dense-sentiment-classifier.git
cd imdb-dense-sentiment-classifier
```

Install the required packages.

```bash
pip install tensorflow keras pandas matplotlib scikit-learn notebook
```

Launch Jupyter Notebook.

```bash
jupyter notebook
```

Open the notebook file and run all cells from top to bottom.

## Skills Demonstrated

- Natural language processing with tokenized text
- IMDB sentiment classification
- Keras dataset loading
- Sequence padding and truncation
- Word index decoding
- Embedding layer design
- Dense neural network classification
- Dropout regularization
- Model checkpointing
- Early stopping
- ROC AUC evaluation
- ROC curve visualization
- Prediction error inspection
- Jupyter Notebook workflow

## Possible Future Improvements

- Add an LSTM or GRU model for sequence aware text classification
- Compare the dense model against a 1D convolutional text model
- Use pretrained word embeddings
- Tune vocabulary size and maximum review length
- Add confusion matrix and precision recall analysis
- Use validation loss for early stopping instead of validation accuracy
- Save the final selected model for reuse
