# SemantiX – LLM Embedding Studio

## Semantic Text Analysis and Topic Discovery Using Pretrained LLM Embeddings

**Course:** Generative AI  
**Project Topic #10:** Text Classification, Clustering, and Topic Modeling Using Embeddings from Pretrained LLMs

---

## 1. Project Overview

SemantiX is a CPU-efficient Semantic Text Analysis Framework that uses pretrained transformer-based language models to understand, classify, cluster, and discover topics from textual data.

Traditional Natural Language Processing (NLP) techniques such as Bag-of-Words (BoW) and TF-IDF rely primarily on keyword overlap. These methods may fail to recognize semantic similarities between sentences containing different words with similar meanings.

This project addresses this limitation using pretrained transformer embedding models:

- `all-MiniLM-L6-v2`
- `paraphrase-MiniLM-L3-v2`

Each text document is converted into a dense, L2-normalized, 384-dimensional vector using transformer-based contextual representations and mean pooling. Cosine similarity is used to measure semantic relationships between documents.

The framework integrates four major tasks:

### Semantic Similarity Analysis

Compares the semantic meaning of sentences using pretrained embeddings and traditional TF-IDF representations.

### Module 1 – Supervised Text Classification

Classifies documents into five categories:

- Sports
- Technology
- Finance
- Politics
- Healthcare

Classification algorithms:

- Logistic Regression
- Calibrated Linear SVM
- Random Forest

### Module 2 – Unsupervised Text Clustering

Automatically groups semantically similar documents without requiring predefined labels using K-Means clustering.

Evaluation techniques:

- Elbow Method
- Silhouette Score
- Adjusted Rand Index (ARI)
- Normalized Mutual Information (NMI)

### Module 3 – Automated Topic Discovery

Extracts meaningful topics, representative keywords, and exemplar documents from semantic clusters using the BERTopic Class-based TF-IDF (c-TF-IDF) formulation.

Dimensionality reduction and visualization techniques:

- Principal Component Analysis (PCA)
- t-Distributed Stochastic Neighbor Embedding (t-SNE)

---

## 2. Key Features

- Pretrained transformer-based text embeddings
- 384-dimensional semantic vector representations
- Semantic similarity analysis using cosine similarity
- Multi-class text classification
- Unsupervised K-Means clustering
- Automated topic and keyword discovery
- Interactive PCA and t-SNE visualizations
- Classification and clustering performance evaluation
- Embedding and projection caching
- Interactive Streamlit dashboard
- CPU-efficient execution

---

## 3. Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| NLP and Embeddings | Sentence Transformers, MiniLM |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Classification | Logistic Regression, Linear SVM, Random Forest |
| Clustering | K-Means |
| Topic Modeling | Class-based TF-IDF |
| Dimensionality Reduction | PCA, t-SNE |
| Web Dashboard | Streamlit |
| Model Storage | Joblib |
| Version Control | Git, GitHub |

---

## 4. Project Directory Structure

```text
SemantiX-LLM-Embedding-Studio/
│
├── data/
│   ├── dataset.csv
│   ├── embeddings_cache.npz
│   └── projections_cache.npz
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── embeddings.py
│   ├── models.py
│   └── topic_visualizer.py
│
├── outputs/
│   ├── figures/
│   └── results/
│
├── docs/
│   ├── Project_Report_5Pages.md
│   ├── Presentation_Slides.md
│   └── Viva_Guide_and_Demo.md
│
├── run_experiments.py
├── app.py
├── requirements.txt
└── README.md
```

### File Descriptions

| File | Description |
|---|---|
| `dataset.csv` | Contains 1,000 preprocessed documents across five balanced categories |
| `data_loader.py` | Dataset preparation, preprocessing, and train-test splitting |
| `embeddings.py` | Embedding generation, caching, and semantic similarity analysis |
| `models.py` | Text classification, clustering, and performance evaluation |
| `topic_visualizer.py` | Topic discovery, dimensionality reduction, and visualization |
| `run_experiments.py` | Executes the complete experimental pipeline |
| `app.py` | Interactive Streamlit web application |
| `requirements.txt` | Required Python dependencies |
| `outputs/` | Generated visualizations, evaluation results, and saved pipeline |
| `docs/` | Academic report, presentation, and viva preparation materials |

---

## 5. System Workflow

```text
Input Text Documents
        |
        v
Dataset Preprocessing
        |
        v
Pretrained Transformer Model
        |
        v
384-Dimensional Text Embeddings
        |
        v
L2 Normalization
        |
        +--------------------------+
        |            |             |
        v            v             v
 Classification   Clustering   Topic Discovery
        |            |             |
        v            v             v
 Predictions      Groups        Keywords
        |            |             |
        +--------------------------+
                     |
                     v
         Evaluation & Visualization
                     |
                     v
          Streamlit Web Dashboard
```

---

## 6. Installation and Setup

### Prerequisites

Ensure the following software is installed:

- Python
- Git
- pip

### Step 1: Clone the Repository

Open PowerShell, Command Prompt, or Terminal and run:

```bash
git clone https://github.com/Uttham68/SemantiX-LLM-Embedding-Studio.git
```

Navigate to the project directory:

```bash
cd SemantiX-LLM-Embedding-Studio
```

### Step 2: Create a Virtual Environment (Recommended)

```bash
python -m venv venv
```

Activate the virtual environment on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

For Linux or macOS:

```bash
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the Experimental Pipeline

```bash
python run_experiments.py
```

This script performs the following operations:

- Builds or loads the dataset
- Generates and caches 384-dimensional text embeddings
- Trains classification models
- Performs K-Means clustering
- Extracts topics and representative keywords
- Evaluates model performance
- Generates seven visualization figures
- Saves experimental results

Generated figures are stored in:

```text
outputs/figures/
```

Experimental results are stored in:

```text
outputs/results/
```

An internet connection may be required during the first execution to download the pretrained embedding models.

### Step 5: Launch the Streamlit Dashboard

```bash
python -m streamlit run app.py
```

Open the following URL in your browser:

```text
http://localhost:8501
```

---

## 7. Interactive Dashboard

The Streamlit application provides five interactive sections.

### Home and Semantic Basics

- Dataset overview
- Live sentence similarity comparison
- Comparison between pretrained embeddings and TF-IDF

### Module 1 – Text Classification

- Real-time text classification
- Prediction confidence scores
- Top three semantically similar corpus documents

### Module 2 – Text Clustering

- Interactive K-Means clustering
- Adjustable number of clusters from 2 to 10
- PCA and t-SNE visualizations

### Module 3 – Topic Discovery

- Automatic topic extraction
- Representative topic keywords
- Sub-topic identification
- Representative documents

### Evaluation and Experiments

- Classification performance metrics
- Confusion matrices
- Clustering evaluation
- Comparative benchmark results
- Performance visualization

---

## 8. Sample Input and Output

### Example 1 – Semantic Similarity

**Text A:**

Artificial intelligence is transforming healthcare.

**Text B:**

Machine learning is improving medical diagnosis.

**Text C:**

India won the cricket championship.

Illustrative results:

| Comparison | Similarity |
|---|---|
| TF-IDF: Text A and Text B | Approximately 0 with stop-word removal |
| LLM Embeddings: Text A and Text B | Approximately 0.66 or higher |
| LLM Embeddings: Text A and Text C | Less than 0.10 |

Pretrained embeddings can recognize contextual relationships even when sentences use different vocabulary.

### Example 2 – Text Classification

| Input Text | Predicted Category |
|---|---|
| India defeated Australia in the final match. | Sports |
| New artificial intelligence technology was released. | Technology |
| The stock market recorded a significant increase. | Finance |

Prediction confidence depends on the trained model and input text.

---

## 9. Performance Evaluation

### Classification Metrics

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

### Clustering Metrics

- Silhouette Score
- Adjusted Rand Index (ARI)
- Normalized Mutual Information (NMI)
- Elbow Method

### Topic Modeling Metrics

- Topic Diversity
- Semantic Coherence

### Visualization Techniques

- PCA scatter plots
- t-SNE scatter plots
- Confusion matrices
- Comparative performance graphs
- Cluster visualization
- Topic keyword visualization

---

## 10. Individual Contributions

This project was developed collaboratively by a team of five members.

| Member | Assigned Module | Technical Responsibilities |
|---|---|---|
| Member 1 | Dataset and Preprocessing | Dataset curation, text preprocessing, stratified train-test splitting, and corpus analysis |
| Member 2 | Pretrained Embeddings and Similarity | MiniLM integration, embedding generation, mean pooling, L2 normalization, caching, and similarity analysis |
| Member 3 | Classification and Clustering | Logistic Regression, Linear SVM, Random Forest, K-Means clustering, and performance evaluation |
| Member 4 | Topic Discovery and Visualization | Class-based TF-IDF, topic discovery, PCA, t-SNE, semantic coherence, and visualization |
| Member 5 | Integration, UI and Documentation | Streamlit dashboard, experimental pipeline, system testing, academic report, presentation, and viva preparation |

---

## 11. Applications

- Semantic document analysis
- Automated document categorization
- News article classification
- Text similarity detection
- Customer feedback analysis
- Research document organization
- Information retrieval
- Automated topic discovery

---

## 12. Future Enhancements

- Support for larger and multilingual datasets
- Integration of additional pretrained embedding models
- Real-time document processing
- Advanced semantic search capabilities
- Additional clustering algorithms
- Improved topic discovery techniques
- Cloud-based deployment

---

## 13. Conclusion

SemantiX demonstrates how pretrained transformer-based embeddings can improve traditional NLP tasks by capturing contextual and semantic relationships between text documents.

The framework combines supervised classification, unsupervised clustering, semantic similarity analysis, and automated topic discovery within a unified and interactive application.

By integrating pretrained language models with lightweight machine learning algorithms, the system provides a practical and computationally efficient approach to semantic text analysis without requiring expensive GPU resources.

---

## Contributors

View all project contributors on GitHub:

[Project Contributors](https://github.com/Uttham68/SemantiX-LLM-Embedding-Studio/graphs/contributors)

---

Developed as part of the Generative AI Course Project.

