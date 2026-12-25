"""Unit tests for CyberStand corpus cleaner (100% synthetic test fixtures)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from cleaner.config import CleanerConfig
from cleaner.io_utils import SessionRecord, load_sessions, write_records
from cleaner.pipeline import CleaningPipeline
from cleaner.rules import RuleEngine


class TestRuleEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = CleanerConfig()
        self.engine = RuleEngine(
            self.cfg,
            sensitive_literals={"张三丰": "朋友甲", "张三": "朋友乙", "阳光花园": "某小区"},
            sensitive_regexes=[(r"(?<!\d)209\d{5}(?!\d)", "[学号]")],
        )

    def test_longest_match_sensitive_words_and_regex(self) -> None:
        res = self.engine.clean_message("assistant", "今天和张三丰还有张三去阳光花园吃饭，学号20912345")
        self.assertFalse(res.dropped)
        self.assertEqual(res.text, "今天和朋友甲还有朋友乙去某小区吃饭，学号[学号]")

    def test_secrets_and_proxy_redaction(self) -> None:
        fake_jwt = "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIwMDAwMDAwMDAwIn0.fakeSignatureExample123456"
        res_jwt = self.engine.clean_message("user", fake_jwt)
        self.assertTrue(res_jwt.dropped)

        res_proxy = self.engine.clean_message(
            "assistant",
            "vless://00000000-0000-0000-0000-000000000000@example.com:443?encryption=none&flow=xtls-rprx-vision",
        )
        self.assertTrue(res_proxy.dropped)

        res_key = self.engine.clean_message(
            "user",
            "我把测试key发你\nsb_publishable_FakeTestKey000000000000000000",
        )
        self.assertFalse(res_key.dropped)
        self.assertEqual(res_key.text, "我把测试key发你")
        self.assertNotIn("sb_publishable_", res_key.text)

        res_pwd = self.engine.clean_message(
            "assistant",
            "用我的测试账号吧\n[邮箱]\nAa1Bb2Cc3Dd4Ee5Ff6Gg\n上面账号下面密码\n密码9988",
        )
        self.assertFalse(res_pwd.dropped)
        self.assertNotIn("Aa1Bb2Cc3Dd4Ee5Ff6Gg", res_pwd.text)
        self.assertNotIn("9988", res_pwd.text)

        # Bare "复制" in normal chat should NOT be stripped as share code
        res_normal_copy = self.engine.clean_message("user", "这个终端窗口不能直接复制粘贴\n好在是博物馆复制品")
        self.assertFalse(res_normal_copy.dropped)
        self.assertEqual(res_normal_copy.text, "这个终端窗口不能直接复制粘贴\n好在是博物馆复制品")

        # URL with secret param should be completely removed without leftover placeholder text
        res_url_ph = self.engine.clean_message(
            "user",
            "这个订阅链接还能用\nhttps://example.com/api/subscribe?token=deadbeef00112233445566778899aabb",
        )
        self.assertFalse(res_url_ph.dropped)
        self.assertEqual(res_url_ph.text, "这个订阅链接还能用")
        self.assertNotIn("已脱敏", res_url_ph.text)

    def test_share_code_and_courier_line_stripping(self) -> None:
        msg = "刚看了活动价\n大概一千五左右\n【淘宝】https://e.tb.cn/h.FakeCode123456?tk=AbCdEfGhIjK CZ123 「示例商品」"
        res = self.engine.clean_message("user", msg)
        self.assertFalse(res.dropped)
        self.assertEqual(res.text, "刚看了活动价\n大概一千五左右")

        msg2 = "哦对了东西寄好了\nSF1234567890123\n周末应该就能到"
        res2 = self.engine.clean_message("assistant", msg2)
        self.assertFalse(res2.dropped)
        self.assertEqual(res2.text, "哦对了东西寄好了\n周末应该就能到")

    def test_pure_url_vs_mixed_url(self) -> None:
        pure = self.engine.clean_message("assistant", "https://example.org/docs")
        self.assertTrue(pure.dropped)
        self.assertEqual(pure.drop_reason, "pure_url")

        mixed = self.engine.clean_message(
            "assistant",
            "https://example.org/form?lang=zh\n直接在这个页面提交就行\n不用再单独发邮件",
        )
        self.assertFalse(mixed.dropped)
        self.assertEqual(mixed.text, "直接在这个页面提交就行\n不用再单独发邮件")

    def test_markdown_ai_and_code_dropped(self) -> None:
        md = (
            "### 1. 进展总结\n"
            "**已确认：该模块在接口响应中没有返回**，并且 **时间为 17:00**：\n"
            "| 检查项 | 结果 |\n| --- | --- |\n| 状态 | 失败 |\n"
            "- 第一条结论非常长用于测试\n- 第二条结论非常长用于测试\n- 第三条结论非常长用于测试"
        )
        res_md = self.engine.clean_message("user", md)
        self.assertTrue(res_md.dropped)
        self.assertEqual(res_md.drop_reason, "markdown_ai_paste")

        code = "def solve(x):\n    return x * 2\n" + "    # padding comment line\n" * 6
        res_code = self.engine.clean_message("user", code)
        self.assertTrue(res_code.dropped)
        self.assertEqual(res_code.drop_reason, "code_or_error_log")

    def test_repetition_compression_saves_real_chat(self) -> None:
        msg = "这家店今天居然没开门\n" + "[流泪]" * 60
        res = self.engine.clean_message("user", msg)
        self.assertFalse(res.dropped)
        self.assertEqual(res.text, "这家店今天居然没开门\n[流泪][流泪][流泪]")

        msg2 = "这样啊\n" + "好想放假" * 50
        res2 = self.engine.clean_message("assistant", msg2)
        self.assertFalse(res2.dropped)
        self.assertEqual(res2.text, "这样啊\n好想放假好想放假好想放假")

    def test_filler_detection(self) -> None:
        for f in ("嗯", "好的", "OK", "哈哈哈哈哈哈", "？", "1", "66666", "[流泪]", "😂", "嗯\n好的"):
            self.assertTrue(self.engine.is_filler(f), f"Expected filler: {f}")
        for nf in ("今天晚上去吃拉面吧", "我觉得这个方案不太行", "你等我十分钟马上下来"):
            self.assertFalse(self.engine.is_filler(nf), f"Expected non-filler: {nf}")


class TestPipelineAndIO(unittest.TestCase):
    def test_split_on_dirty_and_strict_alternation(self) -> None:
        cfg = CleanerConfig(enable_filler_downsampling=False, enable_sliding_window=False)
        pipe = CleaningPipeline(cfg, sensitive_literals={}, sensitive_regexes=[])
        sess = SessionRecord(
            session_id=0,
            contact_remark="测试朋友",
            messages=[
                {"role": "user", "content": "晚上吃什么比较合适"},
                {"role": "assistant", "content": "我觉得去吃寿喜烧不错"},
                {"role": "assistant", "content": "而且离地铁站很近"},
                {"role": "user", "content": "https://pure-link.example.com/abc"},  # dropped -> splits session!
                {"role": "assistant", "content": "这个网页打不开啊"},  # orphaned assistant -> trimmed!
                {"role": "user", "content": "明天几点出发去机场"},
                {"role": "assistant", "content": "大概八点半出门差不多"},
            ],
        )
        res = pipe.run([sess])
        self.assertEqual(len(res.cleaned_sessions), 2)
        self.assertEqual(len(res.cleaned_sessions[0].messages), 2)
        self.assertIn("而且离地铁站很近", res.cleaned_sessions[0].messages[1]["content"])
        self.assertEqual(res.cleaned_sessions[1].messages[0]["content"], "明天几点出发去机场")
        for s in res.cleaned_sessions:
            roles = [m["role"] for m in s.messages]
            self.assertEqual(roles, ["user", "assistant"] * (len(roles) // 2))

    def test_low_info_drop_and_filler_downsampling(self) -> None:
        cfg = CleanerConfig(filler_keep_rate=0.1, seed=42, deduplicate=False)
        pipe = CleaningPipeline(cfg, sensitive_literals={}, sensitive_regexes=[])

        sessions = []
        # 10 pure low-info sessions -> all dropped
        for i in range(10):
            sessions.append(
                SessionRecord(
                    session_id=i,
                    contact_remark="朋友",
                    messages=[
                        {"role": "user", "content": f"到了{i}"},
                        {"role": "assistant", "content": "好的"},
                    ],
                )
            )
        # 100 filler-heavy sessions -> ~10% kept
        for i in range(100):
            sessions.append(
                SessionRecord(
                    session_id=100 + i,
                    contact_remark="朋友",
                    messages=[
                        {"role": "user", "content": f"我刚刚把第{i}个需求文档整理好了发你邮箱里了你记得看"},
                        {"role": "assistant", "content": "好的"},
                    ],
                )
            )

        res = pipe.run(sessions)
        self.assertEqual(res.stats.dropped_low_info_sessions, 10)
        self.assertGreaterEqual(res.stats.output_sessions, 3)
        self.assertLessEqual(res.stats.output_sessions, 20)

    def test_sliding_window_and_leakage_free_split(self) -> None:
        cfg = CleanerConfig(
            enable_filler_downsampling=False,
            min_window_rounds=4,
            max_window_rounds=10,
            window_overlap_rounds=2,
            valid_ratio=0.2,
            seed=42,
        )
        pipe = CleaningPipeline(cfg, sensitive_literals={}, sensitive_regexes=[])

        sessions = []
        for sid in range(5):
            msgs = []
            for r in range(25):
                msgs.append({"role": "user", "content": f"会话{sid}第{r}轮问题内容长一点"})
                msgs.append({"role": "assistant", "content": f"会话{sid}第{r}轮回答内容长一点"})
            sessions.append(SessionRecord(session_id=sid, contact_remark="朋友", messages=msgs))

        res = pipe.run(sessions)
        self.assertEqual(res.stats.long_sessions_windowed, 5)
        for rec in res.cleaned_sessions:
            rounds = len(rec.messages) // 2
            self.assertGreaterEqual(rounds, 4)
            self.assertLessEqual(rounds, 10)

        train_ids = {r.meta["source_session_id"] for r in res.train_sessions}
        valid_ids = {r.meta["source_session_id"] for r in res.valid_sessions}
        self.assertTrue(train_ids.isdisjoint(valid_ids))
        self.assertGreater(len(train_ids), 0)
        self.assertGreater(len(valid_ids), 0)

    def test_json_jsonl_and_raw_wechat_io(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            raw_wechat = {
                "contact": {"remark": "老友", "is_group": False},
                "messages": [
                    {"timestamp": 1000, "is_self": False, "type": "text", "content": "周末去爬山不"},
                    {"timestamp": 1010, "is_self": True, "type": "text", "content": "可以啊"},
                    {"timestamp": 1020, "is_self": True, "type": "text", "content": "我去看看天气预报"},
                ],
            }
            p_raw = td_p / "raw.json"
            p_raw.write_text(json.dumps(raw_wechat, ensure_ascii=False), encoding="utf-8")

            sg = [
                {
                    "conversations": [
                        {"from": "human", "value": "最近在玩什么游戏"},
                        {"from": "gpt", "value": "最近在玩塞尔达感觉自由度很高"},
                    ]
                }
            ]
            p_sg = td_p / "sg.json"
            p_sg.write_text(json.dumps(sg, ensure_ascii=False), encoding="utf-8")

            loaded = load_sessions([p_raw, p_sg])
            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded[0].contact_remark, "老友")
            self.assertEqual(loaded[0].messages[1]["content"], "可以啊\n我去看看天气预报")
            self.assertEqual(loaded[1].messages[0]["role"], "user")

            out_json = td_p / "out.json"
            out_jsonl = td_p / "out.jsonl"
            write_records(loaded, out_json, output_format="sharegpt")
            write_records(loaded, out_jsonl, output_format="openai")

            j_data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(len(j_data), 2)
            self.assertIn("conversations", j_data[0])

            jl_lines = [json.loads(l) for l in out_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(jl_lines), 2)
            self.assertIn("messages", jl_lines[0])


if __name__ == "__main__":
    unittest.main()
