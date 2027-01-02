import argparse
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from ogb.nodeproppred import PygNodePropPredDataset
from torch_geometric.utils import degree, to_undirected
from tokenizer_opt2 import Tokenizer, train_bpe

TITLEABS_URL = "https://snap.stanford.edu/ogb/data/misc/ogbn_arxiv/titleabs.tsv.gz"


def summarize(arr: np.ndarray) -> dict:
    qs = np.quantile(arr, [0.25, 0.50, 0.75, 0.95, 0.99])
    return {
        "min": float(arr.min()),
        "median": float(np.median(arr)),
        "mean": float(arr.mean()),
        "max": float(arr.max()),
        "quantiles": {"p25": float(qs[0]), "p50": float(qs[1]), "p75": float(qs[2]), "p95": float(qs[3]), "p99": float(qs[4])},
    }


def prepare_arxiv(data_root: Path) -> tuple[list[str], Path, dict]:
    dataset = PygNodePropPredDataset(name="ogbn-arxiv", root=str(data_root))
    data = dataset[0]
    split = dataset.get_idx_split()

    map_path = data_root / "ogbn_arxiv" / "mapping" / "nodeidx2paperid.csv.gz"
    titleabs_path = data_root / "ogbn_arxiv" / "titleabs.tsv.gz"
    if not titleabs_path.exists():
        urllib.request.urlretrieve(TITLEABS_URL, titleabs_path)

    node_map = pd.read_csv(map_path, compression="gzip")
    titleabs = pd.read_csv(titleabs_path, sep="\t", header=None, names=["paper id", "title", "abstract"], compression="gzip")

    node_map["paper id"] = pd.to_numeric(node_map["paper id"], errors="coerce").astype("Int64")
    titleabs["paper id"] = pd.to_numeric(titleabs["paper id"], errors="coerce").astype("Int64")
    titleabs = titleabs.dropna(subset=["paper id"])    

    merged = node_map.merge(titleabs, on="paper id", how="left").sort_values("node idx")

    texts = [f"{t}. {a}" for t, a in zip(merged["title"].fillna(""), merged["abstract"].fillna(""))]

    corpus_path = data_root / "arxiv_texts.txt"
    corpus_path.write_text("\n".join(f"{t}<|endoftext|>" for t in texts), encoding="utf-8")

    undir_ei = to_undirected(data.edge_index, num_nodes=data.num_nodes)
    deg_dir = degree(data.edge_index[0], num_nodes=data.num_nodes).numpy()
    deg_undir = degree(undir_ei[0], num_nodes=data.num_nodes).numpy()
    wlen = np.array([len(t.split()) for t in texts])
    labels = data.y.squeeze().numpy()

    stats = {
        "num_nodes": int(data.num_nodes),
        "num_edges_directed": int(data.edge_index.size(1)),
        "num_edges_undirected": int(undir_ei.size(1)),
        "splits": {k: int(len(v)) for k, v in split.items()},
        "class_counts": {str(i): int(c) for i, c in enumerate(np.bincount(labels))},
        "degree_directed_out": summarize(deg_dir),
        "degree_undirected": summarize(deg_undir),
        "word_length": summarize(wlen),
    }
    return texts, corpus_path, stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--train", required=False)
    ap.add_argument("--vocab_size", type=int, default=10000)
    ap.add_argument("--special_tokens", nargs="*", default=["<|endoftext|>"])
    ap.add_argument("--is_arxiv", type=int, default=0, required=True)
    args = ap.parse_args()

    # 1. Load ogbn-arxiv, compute metrics, and write corpus txt
    texts, default_corpus, dataset_stats = prepare_arxiv(Path(args.data_root))
    train_path = args.train or str(default_corpus)

    # 2. Train tokenizer
    t0 = time.perf_counter()
    vocab, merges = train_bpe(train_path, args.vocab_size, args.special_tokens)
    train_sec = time.perf_counter() - t0

    tok = Tokenizer(vocab, merges, args.special_tokens)

    # 3. Compute tokenizer metrics on node texts
    t1 = time.perf_counter()
    total_bytes = sum(len(t.encode("utf-8")) for t in texts)
    tok_lens = [len(tok.encode(t)) for t in texts]
    encode_sec = time.perf_counter() - t1

    results = {
        "dataset": dataset_stats,
        "arxiv_bpe_10k": {
            "vocab_size": len(vocab),
            "total_bytes": total_bytes,
            "total_tokens": sum(tok_lens),
            "bytes_per_token": total_bytes / sum(tok_lens),
            "share_gt_ctx_256": sum(l > 256 for l in tok_lens) / len(tok_lens),
            "share_gt_ctx_512": sum(l > 512 for l in tok_lens) / len(tok_lens),
        },
        "run_info": {"train_wall_clock_sec": train_sec, "encode_wall_clock_sec": encode_sec},
    }
    
    res_name = ""
    if args.is_arxiv == 0:
        tok.to_file("../tiny_vocab.json", "../tiny_merges.txt")
        res_name = "results/tiny_task1a_stats.json"
    else:
        tok.to_file("../arxiv_vocab.json", "../arxiv_merges.txt")
        res_name = "results/arxiv_task1a_stats.json"


    out = Path(res_name)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))

