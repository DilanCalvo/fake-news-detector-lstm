# Fake News Detector 

A deep learning project that uses Recurrent Neural Networks (LSTM) to classify news articles as **real** or **fake**.

## Project Overview

This project implements a binary text classifier using Natural Language Processing (NLP) and Long Short-Term Memory (LSTM) networks. It's designed as a beginner-friendly guided project to learn about:

- Text preprocessing and tokenization
- Word embeddings
- LSTM architecture
- Binary classification for text data

## Features

- **High Accuracy**: Achieves ~99% accuracy on test data
- **Real-time Prediction**: Classify any news article as fake or real
- **Comprehensive Preprocessing**: Includes text cleaning, tokenization, and stopword removal
- **Visualizations**: Word clouds and training metrics
- **Reusable Model**: Save and load trained models for future use

## Technologies Used

- **Python 3.11+**
- **TensorFlow/Keras**: Deep learning framework
- **NLTK**: Natural language processing
- **Pandas**: Data manipulation
- **Matplotlib/Seaborn**: Data visualization
- **Scikit-learn**: Model evaluation

## Dataset

The project uses two datasets:
- `TrueNews.csv`: 23,486 verified real news articles
- `FakeNews.csv`: 21,427 confirmed fake news articles

Each article contains:
- Title
- Text content
- Subject/topic
- Publication date

## Getting Started

### Prerequisites

```bash
pip install -r requirements.txt
```

### Installation

1. Clone the repository
2. Install dependencies (see above)
3. Download NLTK data:
```python
import nltk
nltk.download('punkt')
nltk.download('punkt_tab')
```


### Running the Project

1. Open the Jupyter notebook:
```bash
jupyter notebook FakeNewsDetector.ipynb
```

2. Run all cells in order
3. The model will train and save to `my_model.h5`

**Note: Due to size limitations, the file `my_model.h5` will be created at the end of the training.**

## Model Architecture

```
Embedding Layer (128 dimensions)
    ↓
LSTM Layer (128 units, dropout=0.2)
    ↓
Dense Layer (64 neurons, ReLU)
    ↓
Output Layer (1 neuron, Sigmoid)
```

## How It Works

1. **Data Loading**: Load and combine real and fake news datasets
2. **Preprocessing**: Clean text (remove punctuation, lowercase, remove stopwords)
3. **Tokenization**: Convert text to numerical sequences
4. **Padding**: Make all sequences the same length
5. **Training**: Train LSTM model on 80% of data
6. **Evaluation**: Test on remaining 20% of unseen data
7. **Prediction**: Classify new articles

## Performance Metrics

- **Accuracy**: ~99.87%
- **Precision**: ~99.87%
- **Recall**: ~99.87%
- **F1-Score**: ~0.9987

## Usage Example

```python
# Define a news article
news = {
    "title": "Breaking News: Example Title",
    "text": "This is the full article text..."
}

# Get prediction
is_fake = predict(news)
# Output: Prediction: FAKE (Prob. fake = 0.9823)
```

## Project Structure

```
fake-news-detector/
├── FakeNewsDetector.ipynb  # Main notebook
├── dataSets/
│   ├── TrueNews.csv                    # Real news dataset
│   └── FakeNews.csv                    # Fake news dataset
├── my_model.h5                         # Saved trained model
└── README.md                           # This file
```

## Key Learning Points

- **RNNs remember context**: Unlike traditional neural networks, LSTMs can remember information from earlier in the sequence
- **Preprocessing is crucial**: Clean data leads to better model performance
- **Validation matters**: Always test on unseen data to check for overfitting
- **Embeddings learn meaning**: The embedding layer learns that similar words have similar representations

## Limitations

- Model performance depends on training data quality
- May struggle with new types of fake news not seen during training
- Does not verify factual accuracy, only detects patterns
- Should be combined with human fact-checking for best results

## Resources

- [Understanding LSTM Networks](http://colah.github.io/posts/2015-08-Understanding-LSTMs/)
- [Text Preprocessing Guide](https://www.nltk.org/)
- [Keras Documentation](https://keras.io/)

## Author

Created as a guided project from Coursera for learning NLP and RNNs.

## License

This project is for educational purposes.

## Acknowledgments

- Dataset providers for the real and fake news collections
- Coursera for the guided project structure
- TensorFlow/Keras team for the excellent deep learning framework

