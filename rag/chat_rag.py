#!/usr/bin/env python3
"""
CyberStand RAG Step 3 & 4: 向量检索（Retrieval） + DeepSeek 赛博分身生成（Generation）

核心亮点（方便你边用边学原理）：
  - 纯 numpy 矩阵点积实现余弦相似度检索（20 行透明实现，毫秒级召回）
  - 支持 BGE 中文查询指令前缀，显著提升短句查询召回准确率
  - 支持 `--search-only "一句话"`：不花 API 额度，直接调试查看召回了哪几段历史记忆与相似度分数
  - 支持 `--debug`：每轮聊天实时打印召回的 Top-K 记忆片段和相似度，直观感受 RAG 如何影响回复
  - 兼容 DeepSeek API（默认 https://api.deepseek.com，模型 deepseek-chat），也支持任意 OpenAI 兼容接口
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_INDEX_DIR = ROOT_DIR / "output" / "rag_index"

# BGE 中文检索官方推荐查询前缀（仅加在 Query 上，不加在文档块上）
BGE_ZH_QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："

SYSTEM_PROMPT_TEMPLATE = """你正在微信上和朋友日常聊天。你的身份就是【历史聊天样例】中的“回复者本人”，当前给你发消息的 `user` 是你的微信好友。

【身份与人称规则（务必遵守）】
- 你就是本人，第一人称用“我”，称呼当前发消息的好友用“你”。
- 下方【参考片段】里，`好友:` 是过去别人说的话，`本人的真实回复:` 是你本人过去亲口打出来的回复。

【风格与记忆规则】
1. 语气还原：仔细模仿 `本人的真实回复:` 里的用词、口癖、吐槽方式、emoji 习惯和简短的回复长度，不要变成油腻撒娇体、也不要变成礼貌客服腔。
2. 记忆运用：如果参考片段标记为「强相关记忆」，可自然融入其中的真实经历或观点；如果只是「弱相关语气参考」，说明历史上没聊过这事，不要硬编经历，直接按你的性格自然接话。
3. 严禁破功：不要提“历史记录”“参考片段”“作为AI”等词，不要用 Markdown 标题或编号列表。

【输出格式硬约束】
- 只输出你要发给好友的纯聊天内容本身。
- 严禁在回复开头或中间加上 `我:`、`本人:`、`分身:`、`回复:` 等任何角色标签前缀！
- 如需像微信一样连发两三句，直接用换行分开即可，不要加任何前缀，也不要用 ` / ` 拼接。

{retrieved_context}
"""


class LocalVectorRetriever:
    """极简透明的本地余弦相似度检索器（基于 numpy 点积）。"""

    def __init__(self, index_dir: Path) -> None:
        self.index_dir = index_dir
        meta_path = index_dir / "meta.json"
        emb_path = index_dir / "embeddings.npy"
        chunks_path = index_dir / "chunks.json"

        if not (meta_path.is_file() and emb_path.is_file() and chunks_path.is_file()):
            raise FileNotFoundError(
                f"索引不完整或不存在: {index_dir}\n"
                f"请先运行: .venv/bin/python rag/build_index.py"
            )

        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.embeddings: np.ndarray = np.load(emb_path)  # shape: (N, D), 已 L2 归一化
        self.chunks: list[dict] = json.loads(chunks_path.read_text(encoding="utf-8"))

        from sentence_transformers import SentenceTransformer

        self.model_name: str = self.meta["model"]
        self.model = SentenceTransformer(self.model_name)

    def search(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.35,
        contact_filter: str = "",
    ) -> list[tuple[float, dict]]:
        """
        核心数学原理：
        因为所有文档向量 E (N×D) 和查询向量 q (D,) 都做过 L2 归一化（长度为 1），
        余弦相似度 cos(E_i, q) 就严格等于向量点积 scores = E @ q！
        """
        q_text = query.strip()
        if "bge" in self.model_name.lower() and "zh" in self.model_name.lower():
            q_text = BGE_ZH_QUERY_INSTRUCTION + q_text

        q_vec = self.model.encode(
            [q_text],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )[0].astype(np.float32)

        scores = self.embeddings @ q_vec  # 一次矩阵向量乘法，毫秒级算完几千条相似度

        # 按相似度从高到低排序
        sorted_indices = np.argsort(scores)[::-1]
        results: list[tuple[float, dict]] = []
        for idx in sorted_indices:
            score = float(scores[idx])
            if score < min_score and len(results) >= 1:
                break
            chunk = self.chunks[int(idx)]
            if contact_filter and contact_filter not in chunk.get("contact", ""):
                continue
            results.append((score, chunk))
            if len(results) >= top_k:
                break
        return results


def _reformat_chunk_for_prompt(raw_text: str) -> str:
    """将索引里的 '对方:/我:' 转为明确无歧义的标签，防止大模型把 '我:' 原样抄进回复。"""
    out_lines: list[str] = []
    for line in raw_text.splitlines():
        if line.startswith("对方: "):
            out_lines.append("好友: " + line[4:].replace(" / ", "\n  "))
        elif line.startswith("我: "):
            out_lines.append("本人的真实回复: " + line[3:].replace(" / ", "\n  "))
        else:
            out_lines.append(line)
    return "\n".join(out_lines)


def _strip_role_prefix(text: str) -> str:
    """兜底清洗：防止模型偶尔吐出 '我:' / '本人:' 等角色标签并污染多轮 history。"""
    import re

    prefix_re = re.compile(r"^\s*(?:我|本人|分身|本人的真实回复|assistant)\s*[:：]\s*")
    cleaned_lines = [prefix_re.sub("", ln) for ln in text.splitlines()]
    return "\n".join(cleaned_lines).strip()


def format_retrieved_context(hits: list[tuple[float, dict]]) -> str:
    if not hits:
        return "【参考片段】\n（本轮未召回相关历史记录，请保持日常口语化、简短自然的风格回复好友）"
    blocks = ["【历史聊天样例（仅供模仿语气与提取记忆，严禁复制其中的角色标签）】"]
    for rank, (score, chunk) in enumerate(hits, start=1):
        tag = "强相关记忆 + 语气参考" if score >= 0.55 else "弱相关（仅参考语气，勿硬套事实）"
        body = _reformat_chunk_for_prompt(chunk["text"])
        blocks.append(f"<example id=\"{rank}\" relevance=\"{tag}\" score=\"{score:.3f}\">\n{body}\n</example>")
    return "\n\n".join(blocks)


def print_debug_hits(hits: list[tuple[float, dict]]) -> None:
    print("\n\033[90m================ [RAG 召回透视] ================\033[0m")
    if not hits:
        print("\033[90m(无命中片段)\033[0m")
    for rank, (score, chunk) in enumerate(hits, start=1):
        preview = chunk["text"].replace("\n", " | ")
        if len(preview) > 160:
            preview = preview[:160] + "..."
        print(f"\033[90m#{rank} [score={score:.3f}] {preview}\033[0m")
    print("\033[90m================================================\033[0m")


def main() -> int:
    parser = argparse.ArgumentParser(description="CyberStand RAG: 检索调试 & DeepSeek 赛博分身对话")
    parser.add_argument("--index-dir", default=str(DEFAULT_INDEX_DIR), help="本地向量索引目录")
    parser.add_argument("--top-k", type=int, default=5, help="每轮召回的历史片段数量")
    parser.add_argument("--min-score", type=float, default=0.35, help="最低余弦相似度阈值")
    parser.add_argument("--contact", default="", help="可选：按联系人备注名筛选检索范围（模拟对特定人的语气）")
    parser.add_argument("--search-only", default="", help="仅测试本地向量检索（不调 API），传入一句测试问题")
    parser.add_argument("--debug", action="store_true", help="对话时打印每轮召回的记忆片段和相似度")
    parser.add_argument("--base-url", default=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"), help="OpenAI 兼容 API Base URL")
    parser.add_argument("--model", default=os.environ.get("DEEPSEEK_MODEL", "deepseek-chat"), help="对话模型名（DeepSeek 默认 deepseek-chat）")
    parser.add_argument("--temperature", type=float, default=0.8, help="采样温度（0.7~0.9 更有聊天活人感）")
    parser.add_argument("--history-turns", type=int, default=6, help="保留最近几轮对话上下文")
    args = parser.parse_args()

    print(f"[INFO] 正在加载本地向量索引: {args.index_dir}")
    retriever = LocalVectorRetriever(Path(args.index_dir))
    print(f"[INFO] 索引就绪: {len(retriever.chunks)} 个记忆块 | 向量模型: {retriever.model_name}")

    # 模式 1：纯检索调试（零 API 消耗）
    if args.search_only:
        hits = retriever.search(
            args.search_only,
            top_k=args.top_k,
            min_score=args.min_score,
            contact_filter=args.contact,
        )
        print(f"\n查询: {args.search_only}\n")
        print(format_retrieved_context(hits))
        return 0

    # 模式 2：连接 DeepSeek 交互式聊天
    api_key = os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print(
            "\n[ERROR] 未检测到环境变量 DEEPSEEK_API_KEY。\n"
            "请先在终端运行：\n"
            "  export DEEPSEEK_API_KEY='sk-你的密钥'\n"
            "然后再重新启动本脚本。",
            file=sys.stderr,
        )
        return 1

    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=args.base_url)
    history: list[dict[str, str]] = []

    print(
        f"\n[READY] 赛博分身已上线（底座: {args.model} | Top-K={args.top_k} | Debug={'开' if args.debug else '关'}）\n"
        "输入内容开始聊天；输入 /debug 开关召回透视，输入 /clear 清空当前会话，输入 /exit 退出。\n"
    )

    debug_mode = args.debug
    while True:
        try:
            user_input = input("好友(你): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n拜拜！")
            break

        if not user_input:
            continue
        if user_input in {"/exit", "/quit", "exit", "quit"}:
            print("拜拜！")
            break
        if user_input == "/clear":
            history.clear()
            print("[INFO] 已清空当前多轮对话上下文。")
            continue
        if user_input == "/debug":
            debug_mode = not debug_mode
            print(f"[INFO] 召回透视已{'开启' if debug_mode else '关闭'}。")
            continue

        # 多轮检索增强：如果当前问题太短（如“后来呢？”），拼上上一句 user 提问一起检索
        retrieval_query = user_input
        if len(user_input) <= 10 and history:
            prev_users = [m["content"] for m in history if m["role"] == "user"]
            if prev_users:
                retrieval_query = prev_users[-1] + " " + user_input

        hits = retriever.search(
            retrieval_query,
            top_k=args.top_k,
            min_score=args.min_score,
            contact_filter=args.contact,
        )
        if debug_mode:
            print_debug_hits(hits)

        system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
            retrieved_context=format_retrieved_context(hits)
        )
        recent_history = history[-(args.history_turns * 2) :]
        messages = [{"role": "system", "content": system_prompt}] + recent_history + [
            {"role": "user", "content": user_input}
        ]

        try:
            resp = client.chat.completions.create(
                model=args.model,
                messages=messages,
                temperature=args.temperature,
                stream=True,
            )
            print("分身: ", end="", flush=True)
            reply_parts: list[str] = []
            for chunk in resp:
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    print(delta, end="", flush=True)
                    reply_parts.append(delta)
            print("\n")
            reply = _strip_role_prefix("".join(reply_parts).strip())
            if reply:
                history.append({"role": "user", "content": user_input})
                history.append({"role": "assistant", "content": reply})
        except Exception as exc:
            print(f"\n[ERROR] API 调用失败: {exc}\n", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
