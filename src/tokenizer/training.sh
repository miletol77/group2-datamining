#!/usr/bin/env bash

# Train Tokenizer on Arxiv dataset
nohup uv run python run_tokenizer.py --vocab_size 10000 &

#Train Tokenizer on Tiny Stories
nohup uv run python run_tokenize.py --train Tinistories.txt --vocab_size 10000 &

