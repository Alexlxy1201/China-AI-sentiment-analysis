# China AI Sentiment Analysis

一个分析全球公众对中国人工智能发展的舆情、叙事和信任差异的 NLP 研究项目。项目使用 Jupyter Notebook 完成文本清洗、VADER 辅助标注、探索性分析、TF-IDF 特征工程、传统机器学习与 Transformer 实验，并从时间、平台、关键词和地域维度可视化情绪分布。

> NLP · Sentiment Analysis · SVM · RoBERTa · Data Visualization

## Research Pipeline

```mermaid
flowchart LR
    Raw["Public Text Data"] --> Clean["Cleaning & Normalization"]
    Clean --> Label["VADER-assisted Labeling"]
    Label --> EDA["EDA & Balance Audit"]
    EDA --> TFIDF["TF-IDF Features"]
    TFIDF --> ML["SVM / KNN / Naive Bayes"]
    EDA --> Transformer["RoBERTa Experiments"]
    ML --> Visual["Time / Platform / Topic / Geography"]
    Transformer --> Visual
```

## Notebooks

| Notebook | Scope |
| --- | --- |
| `data_cleaning_sentiment (1).ipynb` | 数据清洗、初始情绪分析与基础分类实验 |
| `Data Labeling.ipynb` | VADER 标注与类别平衡 |
| `EDA.ipynb` | 缺失值、唯一值、文本和类别分布分析 |
| `Model_trainning.ipynb` | TF-IDF、SVM、KNN、NB 与 Transformer 训练评估 |
| `Visualisation_result.ipynb` | 时间、平台、关键词、词云和地域可视化 |

## Methods

- 文本标准化、停用词处理与词干化。
- VADER 规则标注与正/负/中性类别平衡。
- TF-IDF + SVM 网格搜索，以及 KNN/Naive Bayes 基线。
- RoBERTa sequence classification 实验。
- Accuracy、F1、classification report 和 confusion matrix。
- 时间趋势、平台差异、关键词与地域情绪可视化。

## Environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install pandas numpy matplotlib seaborn scikit-learn nltk vaderSentiment \
  wordcloud spacy tqdm torch transformers jupyter
jupyter lab
```

## Data Note

公开仓库只展示研究 Notebook，不包含原始文本数据或训练权重。复现时需要使用具有合法来源和适当匿名化处理的数据，并根据 Notebook 中的文件名调整输入路径。

## Responsible Interpretation

情绪分类结果受样本来源、平台人群、语言差异、时间窗口和标注方法影响。项目输出用于研究公众叙事与模型行为，不应被解释为对国家、群体或个人态度的绝对衡量。
