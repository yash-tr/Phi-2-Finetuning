# QLoRA Fine-Tuning of Phi-2 for Domain-Specific Question Answering

## Overview

This project demonstrates parameter-efficient fine-tuning of Microsoft's **Phi-2** large language model using **QLoRA (Quantized Low-Rank Adaptation)**.

The objective is to adapt Phi-2 to a custom question-answering dataset while significantly reducing GPU memory requirements through 8-bit quantization and Low-Rank Adaptation (LoRA).

The project includes:

* Dataset preprocessing
* Prompt formatting
* QLoRA configuration
* Parameter-efficient fine-tuning
* Experiment tracking with Weights & Biases
* Model evaluation
* Interactive deployment using Gradio

---

## Motivation

Fine-tuning modern Large Language Models (LLMs) traditionally requires:

* Large GPU clusters
* Significant memory resources
* Long training times

QLoRA enables efficient adaptation by:

* Quantizing the base model
* Training only a small set of adapter weights
* Preserving most of the original model knowledge
* Reducing hardware requirements

This project explores how Phi-2 can be specialized for domain-specific question answering using a lightweight fine-tuning pipeline.

---

## Model

### Base Model

```text
microsoft/phi-2
```

Phi-2 is a compact language model developed by Microsoft that offers strong reasoning and language understanding capabilities despite its relatively small parameter count.

### Fine-Tuning Strategy

The notebook uses:

* 8-bit Quantization
* LoRA Adapters
* PEFT Framework
* Hugging Face Transformers
* Accelerate

---

## Architecture

```mermaid
flowchart TB

    A["Custom QA Dataset"]
    B["Prompt Formatting"]

    C["Tokenizer"]

    D["Phi-2 Base Model (8-bit)"]

    E["LoRA Adapters"]

    F["QLoRA Training"]

    G["Fine-Tuned Phi-2"]

    H["Inference"]

    I["Gradio Interface"]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    G --> H
    H --> I
```

---

## Dataset Format

The model is trained using JSONL files.

Example:

```json
{
  "input": "What are the laws in India regarding drug use?",
  "output": "India has strict laws against drug use under the Narcotic Drugs and Psychotropic Substances Act."
}
```

Training data:

```text
notes.jsonl
```

Validation data:

```text
notes_validation.jsonl
```

---

## Prompt Engineering

Each example is transformed into the following instruction format:

```text
### Question:
{input}

### Answer:
{output}
```

Example:

```text
### Question:
What are the laws in India regarding drug use?

### Answer:
India has strict laws against drug use and trafficking...
```

This structure helps the model learn instruction-following behavior.

---

## Quantization Strategy

The base Phi-2 model is loaded in:

```python
load_in_8bit=True
```

Benefits:

* Lower memory consumption
* Faster loading
* Reduced GPU requirements
* Efficient fine-tuning

---

## LoRA Configuration

The project fine-tunes only a subset of parameters.

Configuration:

```python
r = 32
lora_alpha = 64
lora_dropout = 0.05
```

Target modules:

```python
Wqkv
fc1
fc2
```

This dramatically reduces the number of trainable parameters while maintaining strong performance.

---

## Fine-Tuning Pipeline

```mermaid
flowchart LR

    A["Raw Dataset"]
    B["Prompt Formatting"]
    C["Tokenization"]
    D["Padding & Truncation"]
    E["QLoRA Training"]
    F["Checkpoint Saving"]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
```

---

## Training Configuration

The notebook uses Hugging Face Trainer for optimization.

Key settings include:

```python
per_device_train_batch_size = 2
gradient_accumulation_steps = 1
warmup_steps = 1
```

Training automatically supports:

* Single GPU
* Multi-GPU
* Accelerate
* FSDP integration

---

## Experiment Tracking

The project integrates:

```text
Weights & Biases (WandB)
```

Tracked metrics include:

* Training Loss
* Validation Loss
* Learning Rate
* Checkpoints
* Training Progress

This enables reproducible experimentation and model comparison.

---

## Evaluation

Before and after fine-tuning, the model is tested on custom prompts.

Example:

```text
Input:
What are the laws in India regarding drug use?

Output:
Generated answer from Phi-2
```

The notebook compares:

* Base Phi-2
* Fine-Tuned Phi-2

to measure adaptation quality.

---

## Inference Pipeline

```mermaid
flowchart LR

    A["User Question"]
    B["Tokenizer"]
    C["Fine-Tuned Phi-2"]
    D["Generated Response"]

    A --> B
    B --> C
    C --> D
```

---

## Interactive Deployment

The notebook includes a Gradio interface for real-time interaction.

Features:

* User-friendly UI
* Live inference
* Custom prompts
* Fast response generation

Architecture:

```mermaid
flowchart LR

    User --> Gradio
    Gradio --> Phi2
    Phi2 --> GeneratedAnswer
    GeneratedAnswer --> User
```

---

## Technologies Used

### Deep Learning

* PyTorch
* Hugging Face Transformers
* PEFT
* Accelerate

### Fine-Tuning

* QLoRA
* LoRA
* 8-bit Quantization

### Experiment Tracking

* Weights & Biases

### Deployment

* Gradio

---

## Installation

Install dependencies:

```bash
pip install transformers
pip install peft
pip install accelerate
pip install bitsandbytes
pip install datasets
pip install einops
pip install wandb
pip install gradio
```

---

## Running the Project

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open:

```text
QLorA_Finetuning_on_phi_2.ipynb
```

Run all cells sequentially.

---

## Repository Structure

```text
.
├── QLorA_Finetuning_on_phi_2.ipynb
├── notes.jsonl
├── notes_validation.jsonl
├── checkpoints/
├── outputs/
└── README.md
```

---

## Learning Outcomes

This project demonstrates:

* Parameter-Efficient Fine-Tuning (PEFT)
* Quantized LLM Training
* LoRA Adapter Training
* Hugging Face Ecosystem
* Experiment Tracking
* LLM Deployment
* Instruction Tuning

---

## Future Improvements

Potential extensions include:

* 4-bit QLoRA
* Phi-3 Fine-Tuning
* Llama 3 Fine-Tuning
* Retrieval-Augmented Generation (RAG)
* Reinforcement Learning from Human Feedback (RLHF)
* Multi-turn Conversational Training
* Domain-Specific Knowledge Grounding

---

## Author

**Yash Tripathi**

Machine Learning Engineer | LLM Researcher

Areas of Interest:

* Large Language Models
* Efficient Fine-Tuning
* AI Agents
* Generative AI
* Applied NLP
