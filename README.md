# Transformer-in-C
# Transformer from Scratch in C

A from-scratch implementation of a Transformer architecture using pure C, built to understand and implement the internal mechanics of modern language models without relying on deep learning frameworks.

## Overview

The project focuses on implementing the fundamental building blocks of a Transformer, from tokenization and embeddings to attention mechanisms and neural network operations.

### Implemented Components

- **Custom BPE Tokenizer:** Trained a 5,000-token vocabulary on a corpus of 27,631 documents, with custom encoding, decoding, saving and loading functionality.
- **Matrix Engine:** Custom matrix operations including multiplication, addition, subtraction, transposition and scalar multiplication.
- **Token Embeddings:** Learnable token embeddings with positional encodings.
- **Multi-Head Attention:** Query, Key and Value projections with multiple attention heads.
- **Neural Network Components:** Layer Normalization, residual connections and GELU-based Feed Forward Networks.
- **Optimization:** Adam optimizer implementation.

## Tech Stack

- C
- Standard C libraries
- Custom matrix and tokenizer implementations

## Objective

The primary goal is to understand the mathematical and computational foundations of Transformers by building their components manually in C, rather than treating them as black-box libraries.

This is an ongoing learning and implementation project, with further development focused on completing the architecture, training pipeline and text generation.

## To run it:
- **Step 1:** to run the tokeniser:
-        gcc main.c bpe.c -o tokenizer.exe -O2 -std=c11
-       .\tokenizer.exe
- **Step 2:** to run the transformer:
-       gcc -O3 -march=native transformer.c bpe.c -o transformer -lm
-       .\transformer.exe
