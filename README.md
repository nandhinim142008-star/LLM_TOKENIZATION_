<<<<<<< HEAD
# LLM Tokenization

## Project Description

This project demonstrates text tokenization using BERT and GPT-2 tokenizers.

## Tokenizers Used

- BERT (`bert-base-uncased`) - WordPiece tokenization
- GPT-2 (`gpt2`) - Byte-Level BPE tokenization

## Project Workflow

Text → Tokens → Token IDs → Decoded Text

## Outputs

- `comparison.csv` - BERT and GPT-2 token comparison
- `token_ids.csv` - Tokens and corresponding token IDs
- `vocabulary.txt` - BERT and GPT-2 vocabulary mappings

## Results

- BERT vocabulary size: 30,522
- GPT-2 vocabulary size: 50,257
- BERT tokens for the sample text: 21
- GPT-2 tokens for the sample text: 23

## Technologies

- Python
- Pandas
- Hugging Face Transformers
- PyTorch

