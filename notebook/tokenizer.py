import pandas as pd
from transformers import AutoTokenizer

df = pd.read_csv("../dataset/clean_text.csv")

print(df)

texts = df["Clean_Text"].dropna().tolist()

print("Number of texts:", len(texts))

text = texts[0]

print("Original Text:")
print(text)

bert = AutoTokenizer.from_pretrained(
    "bert-base-uncased"
)

print("BERT tokenizer loaded")

tokens = bert.tokenize(text)

print("Tokens:")
print(tokens)

token_ids = bert.convert_tokens_to_ids(tokens)

print("Token IDs:")
print(token_ids)

bert_ids = bert.encode(
    text,
    add_special_tokens=True
)
print("BERT TOKEN IDS WITH SPECIAL TOKENS:")
print(bert_ids)

bert_decode = bert.decode(bert_ids)

print("BERT DECODED TEXT:")
print(bert_decode)

gpt2 = AutoTokenizer.from_pretrained("gpt2")

print("GPT-2 tokenizer loaded")

gpt2_tokens = gpt2.tokenize(text)

print("GPT-2 TOKENS:")
print(gpt2_tokens) 

gpt2_ids = gpt2.encode(
    text,
    add_special_tokens=False
)

print("GPT-2 TOKEN IDS:")
print(gpt2_ids)

gpt2_decode = gpt2.decode(gpt2_ids)

print("GPT-2 DECODED TEXT:")
print(gpt2_decode)

print("\nOriginal:", text)

print("\nBERT TOKENS:")
print(tokens)

print("\nGPT-2 TOKENS:")
print(gpt2_tokens)

print("\nBERT TOKEN COUNT:", len(tokens))
print("GPT-2 TOKEN COUNT:", len(gpt2_tokens))

results = []

for text in texts:
    b_tokens = bert.tokenize(text)
    g_tokens = gpt2.tokenize(text)

    results.append({
        "Original Text": text,
        "BERT Tokens": " ".join(b_tokens),
        "GPT-2 Tokens": " ".join(g_tokens),
        "BERT Count": len(b_tokens),
        "GPT-2 Count": len(g_tokens)
    })

comparison = pd.DataFrame(results)

print("\nCOMPARISON TABLE:")
print(comparison)

comparison.to_csv(
    "../dataset/comparison.csv",
    index=False
)

print("comparison.csv created")

token_rows = []

for text in texts:
    b_tokens = bert.tokenize(text)
    b_ids = bert.convert_tokens_to_ids(b_tokens)

    g_tokens = gpt2.tokenize(text)
    g_ids = gpt2.convert_tokens_to_ids(g_tokens)

    token_rows.append({
        "Original Text": text,
        "BERT Tokens": " ".join(b_tokens),
        "BERT Token IDs": str(b_ids),
        "GPT-2 Tokens": " ".join(g_tokens),
        "GPT-2 Token IDs": str(g_ids)
    })

token_ids = pd.DataFrame(token_rows)

token_ids.to_csv(
    "../dataset/token_ids.csv",
    index=False
)

print("token_ids.csv created")

bert_vocab = bert.get_vocab()
gpt2_vocab = gpt2.get_vocab()

with open(
    "../dataset/vocabulary.txt",
    "w",
    encoding="utf-8"
) as f:

    f.write("===== BERT VOCABULARY =====\n")

    for token, token_id in bert_vocab.items():
        f.write(f"{token} : {token_id}\n")

    f.write("\n===== GPT-2 VOCABULARY =====\n")

    for token, token_id in gpt2_vocab.items():
        f.write(f"{token} : {token_id}\n")

print("vocabulary.txt created")

print("BERT vocabulary size:", bert.vocab_size)
print("GPT-2 vocabulary size:", gpt2.vocab_size)

print(
    "BERT tokens in dataset:",
    comparison["BERT Count"].sum()
)

print(
    "GPT-2 tokens in dataset:",
    comparison["GPT-2 Count"].sum()
)

print(
    "Highest BERT count:",
    comparison["BERT Count"].max()
)

print(
    "Highest GPT-2 count:",
    comparison["GPT-2 Count"].max()
)