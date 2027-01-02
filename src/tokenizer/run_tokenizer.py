from tokenizer_opt2 import train_bpe, Tokenizer

import argparse


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--vocab_size", required=True)
    ap.add_argument("--special_tokens", required=False)
    args = ap.parse_args()

    if args.special_tokens is None:
        args.special_tokens = ["<|endoftext|>"]
    else:
        args.special_tokens = [args.special_tokens]

    vocab, merges = train_bpe(args.train, int(args.vocab_size), args.special_tokens)

    Tokenizer(vocab, merges).to_file("../vocab.json", "../merges.txt")


