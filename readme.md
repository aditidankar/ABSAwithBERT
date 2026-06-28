# Aspect-Based Sentiment Analysis (ABSA) using DistilBERT

## 📌 Project Overview
This project implements **Aspect-Based Sentiment Analysis (ABSA)**, a fine-grained sentiment analysis task. Unlike standard sentiment analysis, ABSA identifies the sentiment (Positive, Neutral, or Negative) expressed towards a specific **aspect** within a review. 

The implementation leverages a pre-trained **DistilBERT** model as a core transformer layer and explores three distinct architectural heads to evaluate the trade-offs between contextual depth, computational efficiency, and sequential modeling.

## 📂 Dataset

This project uses the MAMS-ATSA (Multi-Aspect Multi-Sentiment) dataset, which is specifically designed for ABSA to ensure that each sentence contains at least two different aspects with different sentiment polarities.

## 🚀 Key Technical Features
- **Transformer Integration:** Integrated HuggingFace’s `DistilBERT` as a trainable neural network layer.
- **Contextual Input Engineering:** Developed a preprocessing pipeline to concatenate review text and aspect terms using the `[SEP]` token, allowing the model to attend to the relationship between the context and the target.
- **Comparative Architecture Study:** Implemented and benchmarked three different model architectures:
    - **Model 1:** Full Sequence Classification (Fine-tuning DistilBERT's `[CLS]` token).
    - **Model 2:** Neural Bag of Words (Global Average Pooling across all token embeddings).
    - **Model 3:** Sequential Modeling (LSTM layer on top of BERT embeddings).
- **Masked Pooling:** Implemented a custom `GlobalAveragePooling1DMasked` layer to ensure padding tokens did not influence the sentence representation.

## 🛠 Tech Stack
- **Framework:** PyTorch
- **Transformers:** HuggingFace Transformers Library
- **Model:** DistilBERT (`distilbert-base-uncased`)
- **Language:** Python 3.11
- **Tools:** TQDM, NumPy

## 📊 Methodology & Results

### 1. The Challenge
Given a sentence like: *"The decor is not special, but the food is amazing."*
- **Aspect "decor":** Negative
- **Aspect "food":** Positive
The model must distinguish these based on the same input sentence but different target aspects.

### 2. Model Comparison & Benchmarks
The models were trained on the MAMS-ATSA dataset for 5 epochs using an Adam optimizer with a learning rate of $5 \times 10^{-5}$.

| Architecture | Test Accuracy | Characteristics |
| :--- | :--- | :--- |
| **Model 1: Full Sequence** | **82.93%** | Highest accuracy; leverages complete transformer contextualization. |
| **Model 2: Neural Bag of Words** | 81.81% | High efficiency; uses unweighted average of embeddings. |
| **Model 3: LSTM-BERT** | 82.11% | Captures sequential relationships; adds complexity without significant accuracy gain over Model 1. |

### 3. Key Findings
- **Fine-tuning vs. Pooling:** Model 1 outperformed Model 2, proving that the fine-grained interactions captured by BERT’s self-attention layers are superior to simple unweighted averaging for complex tasks like ABSA.
- **Sequential Constraints:** Adding an LSTM on top of BERT (Model 3) provided marginal improvement over simple pooling but did not exceed the performance of the full sequence classifier, suggesting that DistilBERT's internal attention is already highly capable of modeling necessary dependencies.

## ⚙️ Installation & Usage

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/absa-distilbert.git
   ```

2.  Install dependencies:
    ```bash
    pip install torch transformers numpy tqdm matplotlib
    ```

3. Execution:
    Run the Aspect_Based_Sentiment_BERT.ipynb notebook to see the data preprocessing, training logs, and final evaluation.


---
This project was developed as part of advanced studies in Neural Networks and Natural Language Processing (EECS7001P) at Queen Mary University of London.