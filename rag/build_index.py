#!/usr/bin/env python3
"""
CyberStand RAG Step 1 & 2: 文档切块（Chunking） + 本地向量化建库（Embedding）

故意不用黑盒向量数据库，直接把向量存成 numpy 矩阵 (embeddings.npy) + 元数据 (chunks.json)，
让你能一眼看清 RAG 建库的每一步在干什么：
  1. 读取清洗脱敏后的 rag_corpus.jsonl
  2. 把过长会话按“轮次 + 字符上限”滑动切块（防止超出 Embedding 模型的 512 token 上限被截断）
  3. 用本地中文向量模型（默认 BAAI/bge-small-zh-v1.5，Apple Silicon MPS 加速）计算 L2 归一化向量
  4. 保存到 output/rag_index/（已在 .gitignore 中，全程纯本地离线）
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = ROOT_DIR / "output" / "rag_corpus.jsonl"
DEFAULT_INDEX_DIR = ROOT_DIR / "output" / "rag_index"
DEFAULT_MODEL = "BAAI/bge-small-zh-v1.5"


def format_rounds_text(contact: str, rounds: list[tuple[str, str]]) -> str:
    """将若干轮对话拼成适合 Embedding 与 Prompt 注入的纯文本块。"""
    lines = [f"[聊天对象: {contact}]"] if contact else []
    for u, a in rounds:
        u_flat = u.replace("\n", " / ")
        a_flat = a.replace("\n", " / ")
        lines.append(f"对方: {u_flat}")
        lines.append(f"我: {a_flat}")
    return "\n".join(lines)


def build_chunks(
    corpus_path: Path,
    max_chunk_chars: int = 380,
    max_chunk_rounds: int = 6,
    overlap_rounds: int = 1,
    min_chunk_chars: int = 18,
) -> list[dict]:
    """
    核心原理 —— 为什么一定要 Chunking（切块）？
    1. 中文小型 Embedding 模型（如 bge-small-zh-v1.5）最大上下文只有 512 tokens（约 400~450 字），
       超过部分会被静默截断，导致后面的聊天记忆完全搜不到。
    2. 按“对话轮次”切块而不是按固定字数硬截，能保证每一块都是完整的问答语境。
    3. 相邻块保留 1 轮重叠，防止某个话题刚好跨在切分边界上被拆散。
    """
    chunks: list[dict] = []
    chunk_id = 0

    with corpus_path.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            contact = obj.get("contact_remark", "")
            msgs = [m for m in obj.get("messages", []) if m.get("role") in ("user", "assistant")]

            # 组装成 (user, assistant) 轮次对
            rounds: list[tuple[str, str]] = []
            i = 0
            while i + 1 < len(msgs):
                if msgs[i]["role"] == "user" and msgs[i + 1]["role"] == "assistant":
                    rounds.append((msgs[i]["content"].strip(), msgs[i + 1]["content"].strip()))
                    i += 2
                else:
                    i += 1
            if not rounds:
                continue

            # 按字符上限与轮数上限做滑动切块
            start = 0
            n = len(rounds)
            while start < n:
                cur_rounds: list[tuple[str, str]] = []
                cur_chars = 0
                end = start
                while end < n and len(cur_rounds) < max_chunk_rounds:
                    u, a = rounds[end]
                    r_len = len(u) + len(a) + 8
                    if cur_rounds and (cur_chars + r_len > max_chunk_chars):
                        break
                    cur_rounds.append((u, a))
                    cur_chars += r_len
                    end += 1

                text = format_rounds_text(contact, cur_rounds)
                # 过滤极短无信息量的碎块（既省索引又减少检索噪声）
                pure_content_len = sum(len(u) + len(a) for u, a in cur_rounds)
                if pure_content_len >= min_chunk_chars:
                    chunks.append(
                        {
                            "chunk_id": chunk_id,
                            "source_line": line_idx,
                            "contact": contact,
                            "rounds": len(cur_rounds),
                            "text": text,
                            # 单独存一份本人的回复片段，方便后续分析或构造 few-shot
                            "self_replies": [a for _, a in cur_rounds],
                        }
                    )
                    chunk_id += 1

                if end >= n:
                    break
                step = max(1, len(cur_rounds) - overlap_rounds)
                start += step

    return chunks


def main() -> int:
    parser = argparse.ArgumentParser(description="CyberStand RAG: 切块并构建本地向量索引")
    parser.add_argument("-i", "--input", default=str(DEFAULT_INPUT), help="输入脱敏后的 rag_corpus.jsonl")
    parser.add_argument("-o", "--index-dir", default=str(DEFAULT_INDEX_DIR), help="向量索引输出目录")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="本地 HuggingFace SentenceTransformer 模型名")
    parser.add_argument("--max-chars", type=int, default=380, help="单个知识块最大字符数（适配 512 token 窗口）")
    parser.add_argument("--max-rounds", type=int, default=6, help="单个知识块最大对话轮数")
    parser.add_argument("--overlap", type=int, default=1, help="相邻知识块重叠轮数")
    parser.add_argument("--min-chars", type=int, default=18, help="忽略低于该字数的极短碎块")
    parser.add_argument("--batch-size", type=int, default=64, help="向量编码批大小")
    args = parser.parse_args()

    input_path = Path(args.input)
    index_dir = Path(args.index_dir)
    if not input_path.is_file():
        raise FileNotFoundError(f"找不到输入语料: {input_path}")

    t0 = time.time()
    print(f"[Step 1] 正在切块: {input_path}")
    chunks = build_chunks(
        input_path,
        max_chunk_chars=args.max_chars,
        max_chunk_rounds=args.max_rounds,
        overlap_rounds=args.overlap,
        min_chunk_chars=args.min_chars,
    )
    avg_len = sum(len(c["text"]) for c in chunks) / max(1, len(chunks))
    print(f"[Step 1] 切块完成: 共 {len(chunks)} 个检索块（平均 {avg_len:.1f} 字/块）")

    print(f"[Step 2] 正在加载本地 Embedding 模型: {args.model}")
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(args.model)
    print(f"[Step 2] 运行设备: {model.device}，开始计算向量...")

    texts = [c["text"] for c in chunks]
    # normalize_embeddings=True -> 每个向量长度都是 1，后续算“余弦相似度”只需一次点积 (embeddings @ q)！
    embeddings = model.encode(
        texts,
        batch_size=args.batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    index_dir.mkdir(parents=True, exist_ok=True)
    np.save(index_dir / "embeddings.npy", embeddings)
    (index_dir / "chunks.json").write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    meta = {
        "model": args.model,
        "num_chunks": len(chunks),
        "embedding_dim": int(embeddings.shape[1]),
        "source_file": str(input_path),
        "max_chars": args.max_chars,
        "max_rounds": args.max_rounds,
        "overlap": args.overlap,
    }
    (index_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    elapsed = time.time() - t0
    print(
        f"\n[DONE] 本地向量索引构建完成（耗时 {elapsed:.1f}s）\n"
        f"  - 向量矩阵: {index_dir / 'embeddings.npy'}  shape={embeddings.shape}\n"
        f"  - 文本块表: {index_dir / 'chunks.json'}  count={len(chunks)}\n"
        f"  - 索引元信息: {index_dir / 'meta.json'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
