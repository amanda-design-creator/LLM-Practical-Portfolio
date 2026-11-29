# Lab 01 – Machine Learning: Sentiment Analysis

## 1. Laboratory Session

**Module:** PUSL3205 – Large Language Models and Generative AI  
**Laboratory:** 01 – Machine Learning  
**Topic:** Sentiment Analysis Using Traditional Machine Learning  
**Programming Language:** Python

This practical focused on applying Natural Language Processing (NLP) and machine learning techniques to classify text based on its sentiment.

The task involved working with movie reviews and developing models to identify whether a review expressed a positive or negative opinion. Different machine learning and deep learning approaches were explored and compared using the same dataset.

## 2. Objective

The main objective of this practical was to understand how text data can be processed and used to train machine learning models for sentiment classification.

The practical aimed to:

- Load and explore a labelled sentiment dataset.
- Perform text preprocessing to prepare the reviews for analysis.
- Identify patterns and frequently occurring words in positive and negative reviews.
- Convert text into numerical representations using Bag of Words and tokenisation.
- Train traditional machine learning and deep learning models.
- Evaluate and compare model performance using different classification metrics.
- Test the trained models using new reviews.

## 3. Tasks and Implementation

### 3.1 Loading and Exploring the Dataset

I used the IMDb movie review dataset from the UCI Sentiment Labelled Sentences collection. It contains 748 reviews labelled as either positive or negative.

The dataset distribution was:

| Sentiment | Number of Reviews |
|---|---:|
| Positive (1) | 386 |
| Negative (0) | 362 |
| **Total** | **748** |

The dataset was loaded and explored using Pandas. Functions such as `head()`, `info()`, `shape` and `value_counts()` were used to inspect the reviews, understand the dataset structure and check the distribution of sentiment labels.

The dataset was originally introduced in the research paper *From Group to Individual Labels using Deep Features* by Kotzias et al. (2015).

### 3.2 Text Preprocessing

Before training the models, I performed text preprocessing to clean the reviews and make them suitable for analysis.

The preprocessing steps included:

- Converting all text into lowercase.
- Removing punctuation and unnecessary characters.
- Removing extra spaces.
- Removing stopwords using NLTK.

I also made sure to preserve important negation words because words such as "not" can change the meaning and sentiment of a sentence.

The original and processed text were compared to understand the changes made during cleaning.

### 3.3 Converting Text into Numerical Representations

Since machine learning models cannot directly process raw text, the reviews were converted into numerical representations.

Two approaches were used:

**Bag of Words (BoW)**

The `CountVectorizer` implementation from Scikit-learn was used to convert the reviews into numerical features. This representation was used for the Logistic Regression and SVM models.

**Tokenisation and Padding**

For the LSTM and CNN models, the Keras Tokenizer was used to convert words into numerical sequences. Padding was then applied to make the sequences the same length so they could be processed by the neural networks.

### 3.4 Splitting the Dataset

The dataset was divided into training and testing sets using an 80:20 split.

| Dataset | Number of Reviews |
|---|---:|
| Training data | 598 |
| Testing data | 150 |
| **Total** | **748** |

The training data was used to train the models, while the testing data was kept for evaluating their performance on unseen reviews.

### 3.5 Building the Models

Four models were implemented and tested during this practical.

1. **Logistic Regression:** A traditional machine learning classifier used to predict sentiment based on the numerical text features.
2. **Support Vector Machine (SVM):** A classifier that identifies a decision boundary to separate positive and negative reviews.
3. **Long Short-Term Memory (LSTM):** A type of recurrent neural network that can learn patterns from sequences of words.
4. **Convolutional Neural Network (CNN):** A deep learning model that uses convolutional layers to identify useful patterns in text.

Logistic Regression and SVM were used as the traditional machine learning approaches, while LSTM and CNN were explored as additional deep learning experiments.

### 3.6 Evaluating the Models

The models were evaluated using four classification metrics:

- **Accuracy:** Measures the overall percentage of correct predictions.
- **Precision:** Measures how many of the positive predictions were actually positive.
- **Recall:** Measures how many of the actual positive reviews were correctly identified.
- **F1-score:** Combines precision and recall into a single performance measure.

Classification reports and confusion matrices were also used to examine the predictions and understand the performance of each model.

## 4. Results and Evidence

### 4.1 Model Performance

The following table shows the evaluation results obtained from the four models using the test dataset.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 75.33% | 73.81% | 80.52% | 77.02% |
| SVM | 71.33% | 71.25% | 74.03% | 72.61% |
| LSTM | 75.33% | 73.26% | 81.82% | 77.30% |
| CNN | 75.33% | 75.64% | 76.62% | 76.13% |

The results show that LSTM achieved the highest F1-score of **77.30%**, while Logistic Regression achieved a very similar score of **77.02%**.

Among the traditional machine learning models, Logistic Regression performed better than SVM across all four reported metrics.

### 4.2 Screenshots and Evidence

The following screenshots provide evidence of the main implementation steps and results obtained during the practical.

#### Dataset Exploration

**Dataset Preview**

Shows examples of the movie reviews and their sentiment labels.

![Dataset Preview](screenshots/01A-dataset-preview.png)

**Dataset Information**

Shows the dataset structure, number of records and sentiment distribution.

![Dataset Information](screenshots/01B-dataset-information.png)

#### Text Preprocessing

**Basic Text Cleaning**

Shows the initial text cleaning process.

![Basic Text Cleaning](screenshots/02A-basic-text-cleaning.png)

**Final Text Preprocessing**

Shows the processed text after applying the cleaning steps.

![Final Text Preprocessing](screenshots/02B-final-text-preprocessing.png)

#### Traditional Machine Learning Models

**Logistic Regression Results**

Shows the evaluation results of the Logistic Regression model.

![Logistic Regression Results](screenshots/03A-logistic-regression-results.png)

**SVM Results**

Shows the evaluation results of the Support Vector Machine model.

![SVM Results](screenshots/03B-svm-results.png)

#### Deep Learning Models

**LSTM Results**

Shows the performance of the LSTM model.

![LSTM Results](screenshots/04A-lstm-results.png)

**CNN Results**

Shows the performance of the CNN model.

![CNN Results](screenshots/04B-cnn-results.png)

#### Model Comparison and Predictions

**Model Performance Comparison**

Compares the evaluation metrics of all four models.

![Model Performance Comparison](screenshots/05-model-performance-comparison.png)

**New Sentence Predictions**

Shows the sentiment predictions made by the trained models using new sentences.

![New Sentence Predictions](screenshots/06-new-sentence-predictions.png)

## 5. Observations

After comparing the four models, I made the following observations:

- Logistic Regression, LSTM and CNN achieved the same accuracy of 75.33%.
- CNN achieved the highest precision of 75.64%.
- LSTM achieved the highest recall of 81.82% and the highest F1-score of 77.30%.
- SVM recorded the lowest accuracy of 71.33%.

I also tested the models using a new movie review:

*"The movie was excellent and I really enjoyed it."*

All four models predicted the review as positive.

One important observation was that a more complex model does not always perform better than a traditional machine learning model. Logistic Regression achieved results close to those of the LSTM and CNN models, despite using a simpler approach.

The results also showed that model performance depends on the dataset and the way text is represented. The relatively small dataset may have limited how well the models could learn more complex language patterns.

## 6. Learning Outcomes

Through this practical, I gained a better understanding of how Natural Language Processing and machine learning techniques can be used for sentiment analysis.

I learned how to:

- Load and explore a labelled text dataset using Pandas.
- Clean and prepare text data using Python and NLTK.
- Understand the importance of text preprocessing.
- Convert text into numerical features using Bag of Words.
- Apply tokenisation and padding for neural network models.
- Build traditional machine learning models using Scikit-learn.
- Develop LSTM and CNN models using TensorFlow and Keras.
- Evaluate classification models using accuracy, precision, recall and F1-score.
- Compare different models and interpret their results.
- Use trained models to predict the sentiment of new reviews.

Overall, this practical helped me understand the complete process of developing a basic sentiment analysis system, from preparing the text data to training, evaluating and testing different models.

## Dataset Reference

Kotzias, D., Denil, M., de Freitas, N. and Smyth, P. (2015). *From Group to Individual Labels using Deep Features*. Proceedings of the 21st ACM SIGKDD International Conference on Knowledge Discovery and Data Mining.