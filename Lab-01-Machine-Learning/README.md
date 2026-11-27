# Lab 01 – Machine Learning: Sentiment Analysis

## 1. Laboratory Session

**Module:** PUSL3205 – Large Language Models and Generative AI  
**Lab:** 01 – Machine Learning  
**Topic:** Sentiment Analysis

## 2. Objective

The aim of this practical was to learn how machine learning and deep learning models can be used to identify the sentiment of text.

I used movie reviews to build models that can classify a review as either positive or negative. I also compared the performance of different models to see how they performed on the same dataset.

## 3. Tasks and Implementation

### 3.1 Loading and Exploring the Dataset

I used the IMDb movie review dataset, which contains 748 reviews labelled as positive or negative.

- Positive reviews: 386
- Negative reviews: 362

The dataset was created for the research paper *From Group to Individual Labels using Deep Features* by Kotzias et al. (2015).

I used Pandas to load and explore the dataset. I used `head()`, `info()`, `shape` and `value_counts()` to view the reviews, check the dataset information and understand the distribution of the labels.

### 3.2 Text Preprocessing

Before training the models, I cleaned the review text to make it easier to work with.

The preprocessing steps included:

- Converting text to lowercase.
- Removing punctuation and unnecessary characters.
- Removing extra spaces.
- Removing stopwords using NLTK.

I also made sure to keep important negation words because they can change the meaning of a sentence.

### 3.3 Converting Text into Numbers

Since machine learning models cannot directly understand text, I converted the reviews into numerical data.

I used:

- **Bag of Words:** CountVectorizer was used to convert the reviews into numerical features for Logistic Regression and SVM.
- **Tokenisation:** The Keras Tokenizer converted words into numerical sequences for the LSTM and CNN models.
- **Padding:** I used padding to make all sequences the same length.

### 3.4 Splitting the Dataset

I divided the dataset into training and testing data using an 80:20 split.

- Training data: 598 reviews
- Testing data: 150 reviews

The training data was used to train the models, while the testing data was used to evaluate their performance.

### 3.5 Building the Models

I implemented four models:

1. **Logistic Regression** – A traditional machine learning model used to classify reviews based on their text features.
2. **Support Vector Machine (SVM)** – Another traditional machine learning model used for sentiment classification.
3. **LSTM** – A deep learning model that can learn from the order of words in a sentence.
4. **CNN** – A deep learning model that identifies patterns in text using convolutional layers.

### 3.6 Evaluating the Models

I used the following metrics to check how well each model performed:

- Accuracy
- Precision
- Recall
- F1-score

I also used classification reports and confusion matrices to get a better understanding of the predictions.

## 4. Results and Evidence

### 4.1 Model Performance

The table below shows the results obtained from the four models.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 75.33% | 73.81% | 80.52% | 77.02% |
| SVM | 71.33% | 71.25% | 74.03% | 72.61% |
| LSTM | 75.33% | 73.26% | 81.82% | 77.30% |
| CNN | 75.33% | 75.64% | 76.62% | 76.13% |

### 4.2 Screenshots

The following screenshots show the main steps I completed and the results obtained during this practical.

**Dataset Exploration**

![Dataset Preview](screenshots/01A-dataset-preview.png)

![Dataset Information](screenshots/01B-dataset-information.png)

**Text Preprocessing**

![Basic Text Cleaning](screenshots/02A-basic-text-cleaning.png)

![Final Text Preprocessing](screenshots/02B-final-text-preprocessing.png)

**Traditional Machine Learning Results**

![Logistic Regression Results](screenshots/03A-logistic-regression-results.png)

![SVM Results](screenshots/03B-svm-results.png)

**Deep Learning Results**

![LSTM Results](screenshots/04A-lstm-results.png)

![CNN Results](screenshots/04B-cnn-results.png)

**Model Comparison and Predictions**

![Model Performance Comparison](screenshots/05-model-performance-comparison.png)

![New Sentence Predictions](screenshots/06-new-sentence-predictions.png)

## 5. Observations

After comparing the four models, I noticed that:

- Logistic Regression, LSTM and CNN achieved the same accuracy of 75.33%.
- CNN had the highest precision of 75.64%.
- LSTM achieved the highest recall of 81.82% and F1-score of 77.30%.
- SVM had the lowest accuracy of 71.33%.

I also tested the models using a new movie review: *"The movie was excellent and I really enjoyed it."*

All four models predicted the review as positive.

The results showed that a more complex model does not always perform better than a traditional machine learning model.

## 6. Learning Outcomes

Through this practical, I learned how to:

- Load and explore a text dataset using Pandas.
- Clean and prepare text using Python and NLTK.
- Convert text into numerical data using Bag of Words and tokenisation.
- Build machine learning models using Scikit-learn.
- Build deep learning models using TensorFlow and Keras.
- Evaluate models using different performance metrics.
- Compare the results of different models.
- Use trained models to predict the sentiment of new reviews.

Overall, this practical helped me understand how different machine learning and deep learning models can be used for sentiment analysis.

## Dataset Reference

Kotzias, D., Denil, M., de Freitas, N. and Smyth, P. (2015). *From Group to Individual Labels using Deep Features*. Proceedings of the 21st ACM SIGKDD International Conference on Knowledge Discovery and Data Mining.
