"""
Unit tests for common/schemas.py
common/schemas.py 的单元测试

These tests verify that our Pydantic data models behave correctly:
default values, field validation, and serialization.
验证 Pydantic 数据模型的行为是否正确：默认值、字段校验和序列化。

No GPU, network, or external services required.
不需要 GPU、网络或任何外部服务。
"""
import pytest
from common.schemas import ThoughtStep, SearchState, ReasoningResponse


class TestThoughtStep:
    """Tests for the ThoughtStep model — one node in a reasoning branch.
    ThoughtStep 模型的测试——推理分支中的一个节点。"""

    def test_required_fields(self):
        """ThoughtStep requires step_index and content.
        ThoughtStep 必须提供 step_index 和 content。"""
        step = ThoughtStep(step_index=0, content="The cat is on the mat.")
        assert step.step_index == 0
        assert step.content == "The cat is on the mat."

    def test_score_defaults_to_zero(self):
        """Score should default to 0.0 when not provided.
        不提供 score 时默认应为 0.0。"""
        step = ThoughtStep(step_index=1, content="Some reasoning step.")
        assert step.score == 0.0

    def test_score_can_be_set(self):
        """Score should accept any float value.
        score 应该接受任意浮点数。"""
        step = ThoughtStep(step_index=2, content="High confidence step.", score=0.87)
        assert step.score == pytest.approx(0.87)


class TestSearchState:
    """Tests for SearchState — the shared state flowing through the ToT graph.
    SearchState 的测试——流经 ToT 图的共享推理状态。"""

    def test_required_fields(self):
        """trace_id, image_id, and question are required.
        trace_id、image_id 和 question 是必填字段。"""
        state = SearchState(
            trace_id="abc-123",
            image_id="photo.jpg",
            question="What is happening in this image?",
        )
        assert state.trace_id == "abc-123"
        assert state.image_id == "photo.jpg"

    def test_defaults(self):
        """Verify all default values match the design spec.
        验证所有默认值符合设计规范。"""
        state = SearchState(trace_id="t1", image_id="img.jpg", question="Q?")
        assert state.current_depth == 0          # Starts at depth 0 / 从第 0 层开始
        assert state.max_depth == 3              # Default max depth / 默认最大深度
        assert state.active_branches == []       # No branches initially / 初始无活跃分支
        assert state.final_answer is None        # No answer yet / 还没有答案

    def test_active_branches_holds_thought_steps(self):
        """active_branches should store lists of ThoughtStep objects.
        active_branches 应该存储 ThoughtStep 列表的列表（分支列表）。"""
        step = ThoughtStep(step_index=0, content="Step 0", score=0.8)
        state = SearchState(
            trace_id="t2",
            image_id="img.jpg",
            question="Q?",
            active_branches=[[step]],
        )
        assert len(state.active_branches) == 1
        assert state.active_branches[0][0].score == pytest.approx(0.8)

    def test_serialization(self):
        """State must be serializable to dict (required by LangGraph).
        状态必须能序列化为 dict（LangGraph 的 ainvoke 需要 dict 输入）。"""
        state = SearchState(trace_id="t3", image_id="img.jpg", question="Q?")
        d = state.dict()
        assert isinstance(d, dict)
        assert d["trace_id"] == "t3"


class TestReasoningResponse:
    """Tests for ReasoningResponse — the final HTTP response model.
    ReasoningResponse 的测试——最终 HTTP 响应模型。"""

    def test_construction(self):
        """Verify the response model can be constructed correctly.
        验证响应模型可以正确构建。"""
        resp = ReasoningResponse(
            trace_id="xyz",
            answer="The image shows a dog running.",
            branches=[],
        )
        assert resp.trace_id == "xyz"
        assert "dog" in resp.answer
        assert resp.branches == []
