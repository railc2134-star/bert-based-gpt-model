Tiny Transformer Decoder

This project is a simplified Transformer-based language model built from scratch using PyTorch.

It is designed to learn basic sequence generation using a synthetic greeting dataset.

Overview

The model is a multi-layer Transformer decoder trained to predict token sequences in a next-token prediction setup.

The dataset consists of simple greeting-response pairs formatted as token sequences.

Dataset

The dataset is synthetically generated using common greetings and responses such as:
- Hello
- Hi
- Hey
- Greetings

Each training sample contains a simple input-output conversational pair.

Preprocessing

- Text is tokenized using bert-base-uncased tokenizer
- Input sequences are padded to a fixed length of 128 tokens
- Training uses teacher forcing with shifted sequences

Model Architecture

The model consists of:

- Token embedding layer
- Learnable positional embeddings
- Stack of Transformer decoder blocks
- Multi-head self-attention layers
- Feedforward neural networks with GELU activation
- Layer normalization
- Final linear projection to vocabulary size

Training

The model is trained using cross entropy loss for next-token prediction.

Training uses:
- Mini-batch gradient descent
- Adam optimizer

Generation

After training, the model predicts the next token in a sequence by:
- Encoding input text
- Running it through the Transformer stack
- Selecting the highest probability token

Limitations

This model is highly simplified and has important limitations:

- Dataset is synthetic and very small
- No real-world language complexity
- No proper sentence structure learning
- No long-term coherence
- Greedy decoding only (no sampling strategies)

This project is for educational purposes only and is not a production language model.
