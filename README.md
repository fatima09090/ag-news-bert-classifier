# Fine-Tuning BERT for AG News Text Classification

## Overview

This project explores the application of pre-trained transformer models, specifically `bert-base-uncased`, for **text classification** in the news domain. Using the AG News dataset, the study investigates how fine-tuning BERT on headline and description data impacts classification performance across four categories: World, Sports, Business, and Science/Technology.

---

## Dataset

**AG News Dataset** ([Kaggle](https://www.kaggle.com/datasets/amananandrai/ag-news-classification-dataset)):

- Contains **120,000 training samples** and **7,600 test samples**.  
- Each sample has:
  - `title` – news headline  
  - `description` – short article summary  
  - `label` – category (1–4, converted to 0–3 for modeling)  

**Preprocessing steps:**

- Concatenation of title and description into a single text input  
- Tokenization using `BertTokenizerFast` with max sequence length 128  
- Conversion to PyTorch tensors for input to BERT

---

## Methodology

1. **Model Selection:** `bert-base-uncased` pre-trained transformer.  
2. **Fine-Tuning:**  
   - Optimizer: AdamW  
   - Learning rate: 2e-5  
   - Batch size: 16  
   - Epochs: 2  
3. **Loss Function:** Cross-Entropy for single-label classification  
4. **Evaluation Metrics:** Accuracy and weighted F1-score  
5. **Training Infrastructure:** Google Colab GPU (Tesla T4/A100)

---

## Results

| Metric          | Score       |
|-----------------|------------|
| Accuracy        | 0.946      |
| Weighted F1     | 0.946      |
| Training Epochs | 2          |

**Observation:** Fine-tuning a transformer on domain-specific news data yields high classification accuracy with minimal preprocessing, demonstrating the robustness of contextual embeddings in capturing semantic features of short text.





