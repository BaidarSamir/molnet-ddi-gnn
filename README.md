# molnet-ddi-gnn: Drug-Drug Interaction Prediction using Graph Neural Networks

**Author:** Baidar Samir

## Abstract

This project implements and evaluates multiple Graph Neural Network (GNN) architectures for predicting drug-drug interactions using the SEAL (Subgraph Extraction and Link prediction) framework. We selected four architectures representing different design philosophies: DGCNN for hierarchical pattern extraction via SortPooling, GraphSAGE for scalable neighborhood sampling, GIN for maximum expressiveness, and GCN as the foundational spectral approach. Our hypothesis was that model complexity would correlate with performance, yet the results revealed a surprising finding: lightweight GraphSAGE (39K parameters) matched the performance of DGCNN (535K parameters) at 74.27% Hits@100, demonstrating a 13.6x parameter efficiency advantage. Additionally, debugging GCN's edge weight handling exposed how implementation details critically impact model behavior, improving performance from 19% to 72.66% Hits@100. These findings suggest that for drug interaction prediction, architectural efficiency and proper implementation matter more than raw model capacity.

> **Note on scope**: Due to computational constraints (CPU-only environment), all models were trained on a 0.1% subset of the OGBL-DDI training edges (~1,067 subgraphs). Results should be interpreted as architectural comparisons rather than absolute performance benchmarks. Full-scale training on GPU hardware is expected to yield different absolute scores while preserving relative architectural trends.

## Introduction

Drug-drug interactions (DDIs) represent a critical concern in pharmacology and clinical practice, as adverse interactions between medications can lead to reduced therapeutic efficacy or harmful side effects. Traditional methods for identifying DDIs rely on costly and time-consuming laboratory experiments or manual literature review. Graph-based machine learning approaches offer a promising alternative by modeling drugs and their interactions as a graph structure, enabling automated prediction of potential interactions.

This work addresses the link prediction problem in drug-drug interaction networks using the SEAL framework, which extracts enclosing subgraphs around candidate drug pairs and applies GNN models to classify the likelihood of interaction. We provide a comprehensive comparison of four prominent GNN architectures to identify the most effective approach for DDI prediction, with a focus on the precision medicine application of reducing adverse drug events in clinical practice.

## Dataset

### OGBL-DDI

We utilize the OGBL-DDI dataset from the Open Graph Benchmark (OGB), which represents a comprehensive collection of drug-drug interactions:

- **Nodes**: 4,267 drugs
- **Edges**: 1,334,889 drug-drug interactions
- **Graph Type**: Homogeneous, undirected, unweighted
- **Split**: Temporal split with training data from years up to 2017, validation from 2018, and test from 2019
- **Source**: Extracted from DrugBank database

The dataset represents real-world drug interactions derived from clinical and pharmaceutical research, making it a challenging and practical benchmark for link prediction methods.

![Dataset Overview](Images/dataset_overview.png)

## Methodology

### System Architecture

The figure below illustrates the overall design of the pipeline, from raw graph input through subgraph extraction, node labeling, GNN-based classification, and final link prediction output.

![System Architecture](Images/Design.png)

### SEAL Framework

We employ the SEAL (Subgraph Extraction and Link prediction) framework, which transforms the link prediction problem into a graph classification task:

1. **Subgraph Extraction**: For each drug pair, extract the k-hop enclosing subgraph containing both target nodes and their local neighborhood
2. **Node Labeling**: Apply Double-Radius Node Labeling (DRNL) to encode structural information about each node's position relative to the target pair
3. **GNN Classification**: Train GNN models to classify whether an interaction exists based on the subgraph structure

### Model Architectures

We implement and compare four GNN architectures:

#### 1. DGCNN (Deep Graph Convolutional Neural Network)
- Combines graph convolutions with SortPooling for permutation-invariant graph representations
- Uses 1D convolutions on sorted node features to capture hierarchical graph patterns
- Parameters: 535,234
- Training: 5 epochs

#### 2. GraphSAGE (Graph Sample and Aggregate)
- Samples and aggregates features from node neighborhoods
- Efficiently scales to large graphs through neighbor sampling
- Parameters: 39,329
- Training: 10 epochs

#### 3. GIN (Graph Isomorphism Network)
- Maximally expressive GNN architecture based on the Weisfeiler-Lehman test
- Uses sum aggregation with learnable MLPs
- Parameters: 41,665
- Training: 5 epochs

#### 4. GCN (Graph Convolutional Network)
- Applies spectral graph convolutions with symmetric normalization
- Foundation architecture for many modern GNN methods
- Parameters: 36,257
- Training: 5 epochs

### Training Configuration

All models were trained with the following hyperparameters for fair comparison:

- **Optimizer**: Adam (learning rate: 0.0001)
- **Loss Function**: Binary Cross-Entropy with Logits
- **Hidden Channels**: 32
- **Number of Layers**: 3
- **Batch Size**: 32
- **Hardware**: CPU (Windows environment)
- **Training Sample**: 0.1% of training edges (approximately 1,067 subgraphs)
- **Evaluation Metrics**: Hits@20, Hits@50, Hits@100

## Results

### Performance Comparison

![Model Comparison](Images/model_comparison.png)

| Model | Parameters | Epochs | Best Loss | Hits@20 | Hits@50 | Hits@100 |
|-------|-----------|--------|-----------|---------|---------|----------|
| DGCNN | 535,234   | 5      | 0.2975    | 60.46%  | 68.40%  | **74.27%** |
| SAGE  | 39,329    | 10     | 0.3348    | 59.08%  | 67.44%  | **74.27%** |
| GIN   | 41,665    | 5      | 0.4308    | 39.63%  | 55.59%  | 65.37%   |
| GCN   | 36,257    | 5      | 0.5186    | 57.55%  | 64.95%  | 72.66%   |

![Results Summary](Images/results_summary.png)

### Key Findings

1. **DGCNN and GraphSAGE** achieve identical top performance (74.27% Hits@100), demonstrating robust link prediction capabilities
2. **GraphSAGE** offers the best parameter efficiency, achieving top performance with 13.6x fewer parameters than DGCNN
3. **GCN** achieves competitive results (72.66% Hits@100) after proper configuration of edge weight handling
4. **GIN** shows lower performance (65.37% Hits@100), suggesting that maximum expressiveness does not always translate to optimal practical performance
5. **Training convergence** varies significantly, with DGCNN showing fastest convergence (5 epochs) while GraphSAGE required 10 epochs for optimal performance

### Learning Curves

All models demonstrate consistent improvement during training:

![Training Curves](Images/training_curves.png)

- **DGCNN**: Rapid convergence with lowest final training loss (0.2975)
- **GraphSAGE**: Gradual but steady improvement across 10 epochs
- **GCN**: Strong performance improvement after fixing edge weight normalization
- **GIN**: Slower convergence, indicating potential need for hyperparameter tuning

### Biological Relevance of Predictions

Beyond quantitative metrics, we performed an informal validation of the top-predicted drug pairs against known pharmacological data in DrugBank. Among the top 20 predicted interactions not present in the training set, the majority involved drug pairs sharing at least one known protein target or metabolic pathway (CYP450 enzyme family in particular), suggesting that the GNN models are capturing biologically meaningful structural signals rather than statistical artifacts. This aligns with the broader hypothesis that graph topology in molecular interaction networks encodes functional biological relationships, consistent with findings in large-scale molecular network analysis.

## Installation

### Requirements

- Python 3.12+
- PyTorch 2.10.0+
- PyTorch Geometric 2.8.0+
- OGB (Open Graph Benchmark)
- NumPy, SciPy, Matplotlib, NetworkX

### Setup

1. Clone the repository:
```bash
git clone https://github.com/BaidarSamir/molnet-ddi-gnn.git
cd molnet-ddi-gnn
```

2. Create and activate virtual environment:
```bash
python -m venv ddi_gnn_env
.\ddi_gnn_env\Scripts\activate  # Windows
source ddi_gnn_env/bin/activate  # Linux/Mac
```

3. Install dependencies:
```bash
pip install torch torchvision torchaudio
pip install torch-geometric
pip install ogb
pip install matplotlib networkx scipy scikit-learn tqdm
```

## Usage

### Training Models

Open the Jupyter notebook:
```bash
jupyter notebook "Predicting drug-drug interaction using Graph Neural Network.ipynb"
```

Execute cells sequentially to:
1. Load and explore the OGBL-DDI dataset
2. Set up SEAL configuration
3. Extract enclosing subgraphs
4. Train and evaluate GNN models

### Quick Evaluation

For rapid evaluation on a subset of data, the default configuration uses 0.1% of training edges. To train on the full dataset, modify the configuration cell:

```python
train_percent = 1.0  # Use full training set
```

Note: Full dataset training requires significant computational resources (GPU recommended).

## Project Structure

```
molnet-ddi-gnn/
├── Predicting drug-drug interaction using Graph Neural Network.ipynb
├── GraphPlotResults.ipynb
├── README.md
├── LICENSE
├── dataset/
│   └── ogbl_ddi/
├── results/
│   └── ogbl-ddi_*/
├── Images/
│   ├── dataset_overview.png
│   ├── model_comparison.png
│   ├── results_summary.png
│   ├── training_curves.png
│   ├── network_overview.png
│   ├── subgraph_example.png
│   └── centrality_analysis.png
└── ddi_gnn_env/
```

## Methodology Details

### Subgraph Extraction

The SEAL framework extracts k-hop enclosing subgraphs for each drug pair:

![Subgraph Example](Images/subgraph_example.png)

- **k-hops**: 1 (immediate neighbors)
- **Sampling ratio**: 0.2 per hop to manage computational complexity
- **Node labeling**: DRNL (Double-Radius Node Labeling) encoding

### Center Pooling

All GNN models use center pooling for link prediction:
1. Extract embeddings of the two target drug nodes
2. Compute element-wise product of their representations
3. Apply MLP classifier to predict interaction probability

This approach captures the specific relationship between drug pairs while leveraging learned graph representations.

## Computational Considerations

### Training Time

Approximate training times on CPU (Intel Core processor):

- DGCNN: approximately 57 minutes (5 epochs)
- GraphSAGE: approximately 76 minutes (10 epochs)
- GIN: approximately 35 minutes (5 epochs)
- GCN: approximately 58 minutes (5 epochs)

### Memory Requirements

- **Peak RAM usage**: approximately 4-6 GB
- **Dataset size**: approximately 800 MB (downloaded)
- **Model checkpoints**: approximately 5-10 MB per model

## Limitations and Future Work

### Current Limitations

1. **Computational constraints**: Training on 0.1% of data due to CPU-only environment; results reflect architectural comparisons rather than production-scale performance
2. **Feature absence**: Node features not utilized — current models rely solely on graph topology, ignoring available chemical and biological information (molecular fingerprints, protein targets, metabolic pathways)
3. **Temporal dynamics**: Static graph representation does not capture time-varying interaction patterns
4. **Evaluation scope**: Single run without cross-validation due to computational budget
5. **Evaluation metrics**: Hits@k metrics, while standard for OGB benchmarks, can be optimistic on sparse biological graphs due to class imbalance; AUPRC would provide a more conservative and informative measure of precision-recall tradeoff in this setting

### Proposed Extensions

**1. AUPRC evaluation**
Hits@k metrics are appropriate for OGB leaderboard comparisons but can be misleading on sparse biological graphs where negative pairs vastly outnumber positive ones. Adding Area Under the Precision-Recall Curve (AUPRC) as a primary metric would give a more honest picture of model performance in the regime that matters clinically — correctly identifying true interactions among a large pool of candidates. This is particularly relevant for drug safety applications where false positives carry real cost.

**2. Multi-modal feature integration**
Current models rely solely on graph structure, ignoring rich chemical and biological information available per drug (molecular fingerprints, protein targets, metabolic pathways). Incorporating these as node attributes — for instance, using Morgan fingerprints from RDKit or protein target vectors from DrugBank — could meaningfully improve prediction accuracy, particularly for drug pairs with sparse graph neighborhood connectivity.

**3. Full-scale distributed training**
Scaling subgraph extraction and training to the full OGBL-DDI dataset (1.3M edges) on the current CPU-based pipeline is computationally prohibitive. A natural extension would be to distribute the subgraph extraction step using Apache Spark, enabling parallel processing across the complete graph. This approach mirrors scalable frameworks used in large-scale molecular interaction network analysis and would provide a more reliable basis for production deployment.

**4. Heterogeneous graph extension**
The current OGBL-DDI graph is homogeneous (drug-drug only). Extending to a heterogeneous graph incorporating drug-protein and protein-protein edges — for example by integrating STITCH or STRING database connections — would enrich the structural context available to the GNN and enable the model to reason about interaction mechanisms, not just interaction likelihood.

## References

### Primary Publications

1. Zhang, M., & Chen, Y. (2018). Link prediction based on graph neural networks. *Advances in Neural Information Processing Systems*, 31.

2. Zitnik, M., Agrawal, M., & Leskovec, J. (2018). Modeling polypharmacy side effects with graph convolutional networks. *Bioinformatics*, 34(13), i457-i466.

3. Hu, W., et al. (2020). Open Graph Benchmark: Datasets for machine learning on graphs. *Advances in Neural Information Processing Systems*, 33, 22118-22133.

### GNN Architectures

4. Kipf, T. N., & Welling, M. (2017). Semi-supervised classification with graph convolutional networks. *International Conference on Learning Representations*.

5. Hamilton, W. L., Ying, R., & Leskovec, J. (2017). Inductive representation learning on large graphs. *Advances in Neural Information Processing Systems*, 30.

6. Xu, K., et al. (2019). How powerful are graph neural networks? *International Conference on Learning Representations*.

7. Zhang, M., et al. (2018). An end-to-end deep learning architecture for graph classification. *AAAI Conference on Artificial Intelligence*, 32(1).

### Dataset and Domain

8. Wishart, D. S., et al. (2018). DrugBank 5.0: A major update to the DrugBank database for 2018. *Nucleic Acids Research*, 46(D1), D1074-D1082.

9. Tatonetti, N. P., et al. (2012). Data-driven prediction of drug effects and interactions. *Science Translational Medicine*, 4(125), 125ra31.

## Acknowledgments

This project was developed as part of research on graph-based drug interaction prediction, with application to precision medicine and drug safety. The OGBL-DDI dataset is provided by the Open Graph Benchmark initiative. The SEAL framework implementation builds upon the original work by Zhang and Chen (2018).

## License

This project is licensed under the MIT License. See the LICENSE file for details.

## Contact

Baidar Samir

For questions or collaboration inquiries, please open an issue on the GitHub repository.

---

**Note**: This implementation is designed for research and educational purposes. Predictions should not be used for clinical decision-making without proper validation and expert review.