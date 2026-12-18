# GPT-2 from Scratch with BPE Tokenization and Grouped Query Attention

<div align="center">

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=25&pause=1000&color=36BCF7&center=true&vCenter=true&width=850&lines=GPT-2+Language+Model+from+Scratch;Custom+Byte-Level+BPE+Tokenizer;Grouped+Query+Attention+(GQA);Trained+on+Tiny+Shakespeare" alt="Animated project introduction" />

<br/>

**A small GPT-2-style language model implemented and trained from scratch using PyTorch.**

<br/>

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Tokenizer](https://img.shields.io/badge/Tokenizer-Custom_BPE-8A2BE2?style=for-the-badge)
![Attention](https://img.shields.io/badge/Attention-GQA-0A9396?style=for-the-badge)
![Tests](https://img.shields.io/badge/Tests-25_Passing-success?style=for-the-badge)

<br/>

<img src="https://skillicons.dev/icons?i=python,pytorch,git,github,vscode" alt="Technology icons" />

</div>

---

## About the Project

This project implements a small GPT-2-style decoder-only Transformer from scratch using Python and PyTorch.

The model is trained on the Tiny Shakespeare dataset and uses a custom byte-level Byte Pair Encoding (BPE) tokenizer and Grouped Query Attention (GQA).

The main goal is to understand how the components of a GPT-style language model work together, from tokenization and attention to training and text generation.

**The model does not use pretrained GPT-2 weights. All model parameters are initialized and trained from scratch.**

## Features

- Custom byte-level BPE tokenizer
- Custom Grouped Query Attention implementation
- GPT-2-style decoder-only Transformer
- Causal self-attention masking
- Pre-LayerNorm architecture
- Residual connections
- GELU feed-forward network
- Token and positional embeddings
- Tied token embeddings and language-model output weights
- Training and validation loss tracking
- Model checkpoint saving
- Continued training from checkpoints
- Temperature-based text generation
- Top-k sampling
- Automated component tests with pytest

## Model Architecture

| Component | Configuration |
|---|---|
| Architecture | Decoder-only Transformer |
| Transformer layers | 4 |
| Embedding dimension | 256 |
| Query heads | 8 |
| Key/Value heads | 2 |
| Head dimension | 32 |
| BPE vocabulary size | 512 |
| Training context length | 128 |
| Batch size | 8 |
| Activation | GELU |
| Optimizer | AdamW |
| Learning rate | 0.0003 |
| Training iterations | 5,000 |

### Grouped Query Attention

The model uses Grouped Query Attention instead of standard multi-head attention.

- Query heads: 8
- Key heads: 2
- Value heads: 2
- Query heads per key/value group: 4

Each key/value head is shared by four query heads. This reduces the number of key/value heads while maintaining multiple query heads.

### BPE Tokenizer

A custom byte-level BPE tokenizer converts the Shakespeare text into tokens.

| Property | Value |
|---|---:|
| Initial byte vocabulary | 256 |
| Learned merges | 256 |
| Final vocabulary | 512 |
| Training split | 90% |
| Validation split | 10% |

The tokenizer supports:

- Training on text
- Encoding text into token IDs
- Decoding token IDs into text
- Saving tokenizer vocabulary and merge information
- Loading a previously trained tokenizer

The tokenizer is trained only on the training portion of the dataset to avoid validation-data leakage.

## Dataset

**Tiny Shakespeare**

Dataset source:

[Karpathy - Tiny Shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt)

| Dataset statistic | Value |
|---|---:|
| Total characters | 1,115,394 |
| Training characters | 1,003,854 |
| Validation characters | 111,540 |
| Training tokens | 627,274 |
| Validation tokens | 71,139 |

The dataset is divided chronologically into training and validation portions.

## Training Results

The model was initially trained for 1,000 iterations and then continued for another 4,000 iterations.

| Metric | Result |
|---|---:|
| Initial training loss | 6.3098 |
| Initial validation loss | 6.3110 |
| Best validation loss | 2.3972 |
| Final training loss | 2.1986 |
| Final validation loss | 2.4540 |
| Total training iterations | 5,000 |

### Training Loss Visualization

<div align="center">

<img src="outputs/loss_curve.png" width="85%" alt="Initial training and validation loss curve" />

*Initial training run*

<img src="outputs/loss_curve_continued.png" width="85%" alt="Continued training and validation loss curve" />

*Continued training run*

</div>

The best validation checkpoint is saved separately from the final checkpoint.

## Text Generation

The trained model can generate text from a starting prompt.

Example prompt:

```text
ROMEO:
```

Generation supports:

- Temperature sampling
- Top-k filtering
- Custom prompts
- Configurable generation length
- Random seed selection
- Different model checkpoints

Generated samples are saved in:

```text
outputs/generated_shakespeare_improved.txt
```

**Current limitation:** The model has learned some patterns from the training data, but generated text is still inconsistent. It can contain incoherent sentences, malformed words, and grammatical errors.

## Project Structure

```text
gpt2-shakespeare-bpe-gqa/
│
├── data/
│   └── input.txt
│
├── tokenizer/
│   ├── bpe_tokenizer.py
│   └── bpe_tokenizer.json
│
├── model/
│   ├── attention.py
│   ├── transformer_block.py
│   └── gpt2.py
│
├── tests/
│   ├── conftest.py
│   ├── test_attention.py
│   ├── test_transformer_block.py
│   ├── test_gpt2.py
│   └── test_tokenizer.py
│
├── checkpoints/
│   ├── best_model.pt
│   ├── final_model.pt
│   ├── continued_best_model.pt
│   └── continued_final_model.pt
│
├── outputs/
│   ├── training_history.csv
│   ├── continued_training_history.csv
│   ├── loss_curve.png
│   ├── loss_curve_continued.png
│   ├── generated_shakespeare.txt
│   ├── generated_shakespeare_improved.txt
│   └── generation_comparison.txt
│
├── train.py
├── train_resume.py
├── generate.py
├── plot_training.py
├── pytest.ini
├── requirements.txt
└── README.md
```

## Installation and Usage

### 1. Open the project

```bash
cd ~/projects/gpt2-shakespeare-bpe-gqa
```

### 2. Activate the Conda environment

```bash
conda activate niai-ml
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Download the dataset

```bash
mkdir -p data
curl -fL "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt" -o data/input.txt
```

### 5. Train the model

```bash
python train.py
```

### 6. Continue training

```bash
python train_resume.py
```

### 7. Generate text

```bash
python generate.py
```

The generation script also supports custom arguments:

```bash
python generate.py --prompt "ROMEO:" --max-new-tokens 300
```

### 8. Generate training graphs

Initial training:

```bash
python plot_training.py
```

Continued training:

```bash
python plot_training.py --history outputs/continued_training_history.csv --output outputs/loss_curve_continued.png
```

### 9. Run tests

```bash
python -m pytest
```

The test suite contains 25 tests covering:

- BPE tokenizer functionality
- Attention shapes and causal masking
- Gradient propagation
- Transformer block behavior
- GPT-2 forward pass and loss
- Weight tying
- Text generation
- Checkpoint-related model behavior

## Technologies

<div align="center">

<img src="https://skillicons.dev/icons?i=python,pytorch,numpy,git,github,vscode" alt="Project technologies" />

</div>

- **Python:** Main programming language
- **PyTorch:** Model implementation and training
- **NumPy:** Numerical operations
- **Pandas:** Training history analysis
- **Matplotlib:** Loss visualization
- **pytest:** Automated testing

## Limitations

- The model is small compared with modern production language models.
- Training uses a limited Shakespeare dataset.
- Training was performed on CPU.
- Generated text is not consistently coherent.
- The model has not been evaluated on general-purpose language benchmarks.

## Future Improvements

- Experiment with larger BPE vocabularies.
- Increase the model context length.
- Improve training efficiency.
- Experiment with different learning-rate schedules.
- Compare GQA with standard multi-head attention.
- Improve text-generation quality.
- Evaluate the model using additional language-model metrics.

## Learning Outcomes

Through this project, I gained practical experience with:

- Building a byte-level BPE tokenizer.
- Understanding Transformer decoder architecture.
- Implementing causal self-attention.
- Understanding and implementing Grouped Query Attention.
- Training a GPT-2-style model from scratch.
- Saving and restoring model checkpoints.
- Generating text using sampling strategies.
- Testing deep-learning components with pytest.
- Tracking and visualizing training performance.

---

<div align="center">

**GPT-2 from Scratch | BPE Tokenization | Grouped Query Attention**

*Built with Python and PyTorch*

</div>
