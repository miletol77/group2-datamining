from itertools import count

import regex
import io
import json
from collections import Counter, defaultdict
from typing import Iterator
from functools import partial
from concurrent.futures import ProcessPoolExecutor

PAT = regex.compile(
        r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+"""
        r"""| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    )

def split_on_special(corpus, special_tokens, keep_special=False):
    if not special_tokens:
        return [corpus]
    sorted_special_tokens = sorted(special_tokens, key=len, reverse=True)
    pattern = "|".join(regex.escape(tok) for tok in sorted_special_tokens)
    if keep_special:
        pattern = f"({pattern})"
    return regex.split(pattern, corpus)


def get_file_chunks(file_path, chunk_size):
    with open(file_path, "r", encoding="utf-8") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            rest = f.readline()
            yield chunk + rest


def pretoks_in_chunk(chunk, special_tokens):
    counts = Counter()
    segment = split_on_special(chunk, special_tokens, keep_special=False)
    for seg in segment:
        for m in PAT.finditer(seg):
            counts[m.group(0).encode("utf-8")] += 1

    return counts


def cnt_corpus_pretokens(input_path, special_tokens):
    total_cnts = Counter()
    worker = partial(pretoks_in_chunk, special_tokens=special_tokens)

    with ProcessPoolExecutor() as executor:
        for chunks in executor.map(worker, get_file_chunks(input_path, 20 * 1024 * 1024)):
            total_cnts.update(chunks)

    return total_cnts


class Tokenizer:

    def __init__(self, vocab, merges, special_tokens=None):
        self.vocab = vocab
        self.special_tokens = special_tokens or []
        self.merges = merges
        self.token_to_id = {
            token_bytes: token_id
            for token_id, token_bytes in vocab.items()
        }
        self.rank = {pair: i for i, pair in enumerate(self.merges)}

    @classmethod
    def from_files(cls, vocab_path, merges_path, special_tokens=None):
        with open(vocab_path, "r", encoding="utf-8") as file:
            vocab_json = json.load(file)

        vocab = {
            int(token_id): bytes(token_bytes)
            for token_id, token_bytes in vocab_json.items()
        }

        merges = []
        with open(merges_path, "r", encoding="utf-8") as file:
            for line in file:
                left, right = line.strip().split(",")
                merges.append((bytes.fromhex(left), bytes.fromhex(right)))

        return cls(vocab, merges, special_tokens)


    def to_file(self, vocab_path, merges_path):
        vocab_json = {
            str(token_id): list(token_bytes)
            for token_id, token_bytes in self.vocab.items()
        }

        with open(vocab_path, "w", encoding="utf-8") as file:
            json.dump(vocab_json, file)

        with open(merges_path, "w", encoding="utf-8") as file:
            for left, right in self.merges:
                file.write(f"{left.hex()}, {right.hex()}\n")


    def encode(self, text) -> list[int]:
        ids = []
        #rank = {pair: i for i, pair in enumerate(self.merges)}
        chunks = split_on_special(text, self.special_tokens, keep_special=True)

        for chunk in chunks:
            if chunk in self.special_tokens:
                ids.append(self.token_to_id[chunk.encode("utf-8")])
                continue

            for pre in regex.findall(PAT, chunk):
                toks = [bytes([b]) for b in pre.encode()]
                while len(toks) > 1:
                    min_rank = float("inf")
                    min_idx = -1
                    for i in range(len(toks) - 1):
                        p = (toks[i], toks[i + 1])
                        r = self.rank.get(p)
                        if r is not None and r < min_rank:
                            min_rank = r
                            min_idx = i
                    if min_idx == -1:
                        break
                    toks = toks[:min_idx] + [toks[min_idx] + toks[min_idx + 1]] + toks[min_idx + 2:]
                ids.extend(self.token_to_id[t] for t in toks)
        return ids


    def encode_iterable(self, iterable) -> Iterator[int]:
        for elem in iterable:
            yield from self.encode(elem)


    def decode(self, ids) -> str:
        raw = b"".join(self.vocab[i] for i in ids)
        return raw.decode("utf-8", errors="replace")


def merge(tokens, pair):
    new_seq = []
    i = 0
    while i < len(tokens):
        if i + 1 < len(tokens) and (tokens[i], tokens[i + 1]) == pair:
            new_seq.append(tokens[i] + tokens[i + 1])
            i += 2
        else:
            new_seq.append(tokens[i])
            i += 1
    return new_seq


def count_pretokens(pretokens):
    counts = Counter()
    for segment in pretokens:
        for pretoken in segment:
            counts[pretoken.encode("utf-8")] += 1
    return counts


def train_bpe(input_path, vocab_size, special_tokens):
    vocab = {i: bytes([i]) for i in range(256)}
    special_tokens = special_tokens or []

    vocab.update({
        256 + i: token.encode("utf-8")
        for i, token in enumerate(special_tokens)
    })

    counts = cnt_corpus_pretokens(input_path, special_tokens)

    seqs = {w: tuple(bytes([b]) for b in w) for w in counts}

    pairs = Counter()
    pair_to_words = defaultdict(set)

    for w, seq in seqs.items():
        c = counts[w]
        for a, b in zip(seq, seq[1:]):
            pairs[(a, b)] += c
            pair_to_words[(a, b)].add(w)

    merges = []
    while len(vocab) < vocab_size:
        if not pairs:
            break

        best = max(pairs, key=lambda p: (pairs[p], p))
        merges.append(best)
        vocab[len(vocab)] = best[0] + best[1]

        words_to_update = list(pair_to_words.pop(best, ()))
        del pairs[best]

        for w in words_to_update:
            seq_old = seqs[w]
            seq_new = tuple(merge(list(seq_old), best))
            if seq_new == seq_old:
                continue

            seqs[w] = seq_new
            c = counts[w]

            old_pairs = Counter(zip(seq_old, seq_old[1:]))
            new_pairs = Counter(zip(seq_new, seq_new[1:]))

            for p, old_cnt in old_pairs.items():
                new_cnt = new_pairs.get(p, 0)
                if old_cnt > new_cnt:
                    diff = (old_cnt - new_cnt) * c
                    pairs[p] -= diff
                    if pairs[p] <= 0:
                        pairs.pop(p, None)
                    if new_cnt == 0:
                        pair_to_words[p].discard(w)

            for p, new_cnt in new_pairs.items():
                old_cnt = old_pairs.get(p, 0)
                if new_cnt > old_cnt:
                    diff = (new_cnt - old_cnt) * c
                    pairs[p] += diff
                    pair_to_words[p].add(w)

    return vocab, merges

