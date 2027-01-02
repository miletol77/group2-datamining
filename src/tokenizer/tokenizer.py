import regex
import json


class Tokenizer:

    def __init__(self, vocab, merges, special_tokens=None):
        self.vocab = vocab
        self.merges = merges
        self.merge_ranks = {pair: i for i, pair in enumerate(merges)}
        self.special_tokens = special_tokens or []
        self.token_to_id = {token: idx for idx, token in vocab.items()}
        self.special = {
            s: self.token_to_id[s.encode("utf-8")]
            for s in self.special_tokens
        }

    @classmethod
    def from_files(cls, vocab_path, merges_path, special_tokens=None):
        import json
        import base64

        with open(vocab_path, "r", encoding="utf-8") as f:
            raw_vocab = json.load(f) # reads vocab

        vocab = { # convert IDs to int and tokens to byte
            int(i): base64.b64decode(token)
            for i, token in raw_vocab.items()
        } 

        with open(merges_path, "r", encoding="utf-8") as f:
            raw_merges = json.load(f)

        merges = [(base64.b64decode(a), base64.b64decode(b))for a, b in raw_merges] # convert to bytes

        return cls(vocab, merges, special_tokens)
            
    def encode(self, text):
        ids = []
        PAT = (r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+"""
               r"""| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
        
        for chunk in self.split_special_tokens(text):
            if chunk in self.special:
                ids.append(self.special[chunk]); continue
            for pre in regex.findall(PAT,chunk):
                toks = [bytes([b]) for b in pre.encode()]

                while True:
                    candidates = [ # finds adjacent pairs with learned merge rules 
                        pair for pair in zip(toks, toks[1:])
                        if pair in self.merge_ranks
                    ] 

                    if not candidates:
                        break

                    best = min(candidates, key=self.merge_ranks.get) # chooses the pair learned earliest
                    toks = self.merge(toks, best)
                ids.extend(self.token_to_id[t] for t in toks)
        return ids

    def decode(self, ids):
        raw = b"".join(self.vocab[i] for i in ids)
        return raw.decode("utf-8", errors="replace")

    def encode_iterable(self, iterable):
        for text in iterable:
            yield from self.encode(text)
            
    def split_special_tokens(self, text):
        if not self.special_tokens:
            return [text]

        pattern = "(" + "|".join(
            regex.escape(token)
            for token in sorted(self.special_tokens, key=len, reverse=True)
        ) + ")"

        return [part for part in regex.split(pattern, text) if part]
    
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