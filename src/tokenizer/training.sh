#!/usr/bin/env bash

nohup bash -c ‘
    uv run python run_tokenizer.py --vocab_size 10000 --is_arxiv 1 &&
    uv run python run_tokenize.py --train Tinistories.txt --vocab_size 10000 --is_arxiv 0
' > tokenizer_training.log 2>&1 &

