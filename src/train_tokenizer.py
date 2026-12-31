from collections import Counter, defaultdict
import regex
import heapq

class ReversedBytes: # turn min-heap to max heap by reversing
    __slots__ = ("data",)

    def __init__(self, data: bytes):
        self.data = data

    def __lt__(self, other):
        return self.data > other.data

    def __eq__(self, other):
        return (
            isinstance(other, ReversedBytes)
            and self.data == other.data
        )

def train_bpe(corpus, vocab_size, specials):
    vocab = {i: bytes([i]) for i in range(256)}

    for i, token in enumerate(specials, start = 256):
        vocab[i] = token.encode("utf-8")

    chunks = split_special_tokens(corpus, specials) # split on special tokens first
    counts = Counter()

    PAT = (r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+""" 
           r"""| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")

    # count pretokens, excluding special tokens
    for chunk in chunks:
        if chunk in specials:
            continue
        pretokens = regex.findall(PAT, chunk)
        counts.update(pretokens)

    seqs = {w: tuple(bytes([b]) for b in w.encode())
            for w in counts}
    
    merges = [] # list[tuple[bytes, bytes]]

    pairs = Counter()
    pair_wrd = defaultdict(set)

    for w, seq in seqs.items():
        for a, b in zip(seq, seq[1:]):
            pairs[(a, b)] += counts[w]
            pair_wrd[(a, b)].add(w)

    def make_heap_entry(pair):
        freq = pairs[pair]
        return (-freq, 
                (ReversedBytes(pair[0]), ReversedBytes(pair[1])),
                pair,
                )
    
    heap = [ 
        make_heap_entry(pair)
        for pair in pairs 
        if pairs[pair] > 0 
    ]

    heapq.heapify(heap)

    valid_pairs = {
        pair for pair in pairs 
        if pairs[pair] > 0
    }

    while len(vocab) < vocab_size:
        best = None

        while heap: # find most freq valid pair
            neq_freq, lex, pair = heapq.heappop(heap)

            if pair not in valid_pairs: 
                continue

            current_freq = pairs.get(pair, 0)

            if current_freq <=0:
                valid_pairs.discard(pair) 
                continue 

            if current_freq != -neq_freq:
                continue

            best = pair
            break

        if best is None: 
            break

        
        merges.append(best)
        vocab[len(vocab)] = best[0] + best[1]

        affected = list(pair_wrd[best])
        changed = set()

        for w in affected:
            old_seq = seqs[w]

            for a, b in zip(old_seq, old_seq[1:]):
                pair = (a, b)
                pairs[pair] -= counts[w] # remove old pair freq
                pair_wrd[pair].discard(w)
                changed.add(pair)

            new_seq = tuple(merge(old_seq, best))
            seqs[w] = new_seq

            for a, b in zip(new_seq, new_seq[1:]):
                pair = (a, b)
                pairs[pair] += counts[w]
                pair_wrd[pair].add(w)
                changed.add(pair)

        for pair in changed:  # update all changed pairs
            if pairs[pair] > 0:
                valid_pairs.add(pair)
                heapq.heappush(heap, make_heap_entry(pair))
            else:
                valid_pairs.discard(pair)

        if len(heap) > 3 * len(valid_pairs):
            heap = [
                make_heap_entry(pair)
                for pair in valid_pairs
            ]

            heapq.heapify(heap)
    return vocab, merges

def count_pretokens(corpus):
    PAT = (r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+"""
        r"""| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
    
    pretokens = regex.findall(PAT, corpus)
    counts = Counter(pretokens)
    return counts

def merge(toks, pair):
    result = []
    idx = 0 
    while idx < len(toks):
        # check if next two token match the pair
        if idx + 1 < len(toks) and toks[idx] == pair[0] and toks[idx + 1] == pair[1]:
            result.append(toks[idx] + toks[idx + 1])
            idx += 2
        else: # skip to next one
            result.append(toks[idx])
            idx += 1
    return result

def split_special_tokens(text, special_tokens):
    if not special_tokens:
        return [text]
    pattern = "(" + "|".join(
        regex.escape(token) for token in sorted(special_tokens, key=len, reverse=True)
    ) + ")"
    return [part for part in regex.split(pattern, text) if part]