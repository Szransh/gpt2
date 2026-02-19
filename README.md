# 🧠 Tiny GPT-2 Trainer — Minimal PyTorch Implementation

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red)
![CUDA](https://img.shields.io/badge/CUDA-Optional-green)
![License](https://img.shields.io/badge/license-Educational-lightgrey)

A clean, **minimal GPT-2 style language model trainer** built from scratch using PyTorch.

This project focuses on **clarity, correctness, and performance** — without heavy frameworks — while still supporting modern transformer training features such as Flash Attention and gradient accumulation.

---

# ✨ Features

✅ GPT-2 (124M-style) architecture
✅ Flash Attention via `scaled_dot_product_attention`
✅ Gradient accumulation for large effective batch sizes
✅ Fused AdamW optimizer (CUDA)
✅ Automatic Tiny Shakespeare download + tokenization
✅ Checkpoint saving (`best_model.pt`)
✅ Inference / text generation mode
✅ Minimal, readable codebase

---

# 🧱 Model Architecture

| Component      | Details                  |
| -------------- | ------------------------ |
| Layers         | 12 Transformer Blocks    |
| Heads          | 12 Attention Heads       |
| Embedding Size | 768                      |
| Context Length | 1024 Tokens              |
| Vocab Size     | 50,257 (GPT-2 tokenizer) |
| Parameters     | ~124M                    |

### Transformer Block

```
LayerNorm → Self-Attention → Residual
LayerNorm → MLP (GELU) → Residual
```

Attention uses PyTorch SDPA:

```
scaled_dot_product_attention(..., is_causal=True)
```

which automatically selects Flash Attention on CUDA GPUs.

---

# 📊 Training Flow

```
Tiny Shakespeare Text
        ↓
GPT-2 BPE Tokenization
        ↓
Binary Dataset (.bin)
        ↓
Micro-Batch Training
        ↓
Gradient Accumulation
        ↓
Optimizer Step
```

---

# 📦 Installation

```bash
git clone <your-repo>
cd <repo>
pip install -r requirements.txt
```

Requirements:

* Python 3.10+
* PyTorch 2.x
* CUDA recommended (optional)

---

# 🚀 Training

Start training:

```bash
python train.py
```

The script will automatically:

1. Download Tiny Shakespeare
2. Tokenize using GPT-2 tokenizer
3. Train a GPT-2 style model
4. Save best checkpoint

Example log:

```
Tokens per update: 32768 | Accumulation steps: 8
step   10 | loss 3.72 | 1180ms
```

---

# ⚙️ Gradient Accumulation

Large batch sizes are simulated via accumulation:

```
effective_tokens_per_update =
    batch_size × block_size × grad_accum_steps
```

This improves:

* GPU utilization
* training stability
* convergence speed

---

# 🔮 Inference / Generation

Generate text from a saved checkpoint:

```bash
python train.py --inference_only
```

Default prompt:

```
KING:
```

Example output:

```
KING:
My lord, I pray thee speak more softly...
```

---

# 📈 Performance Notes

| Feature               | Benefit                        |
| --------------------- | ------------------------------ |
| Flash Attention       | Faster training + lower memory |
| Fused AdamW           | Reduced optimizer overhead     |
| Gradient Accumulation | Larger effective batch size    |

On CUDA GPUs, SDPA automatically switches to optimized kernels.

---

# 🗂️ Project Structure

```
train.py
 ├── Dataset downloader
 ├── GPT transformer model
 ├── Flash attention implementation
 ├── Training loop
 └── Inference mode
```

---

# 🎯 Design Goals

This project intentionally avoids large frameworks.

Goals:

* Minimal code size
* Educational clarity
* Production-style architecture
* Easy modification & experimentation

---

# 🧪 Recommended Experiments

Try modifying:

* `block_size` → longer context
* `total_batch_size` → better convergence
* `temperature` in generation → different creativity levels

---

# 📜 License

Educational / experimental use.

---

⭐ If you found this useful, consider starring the repository!
