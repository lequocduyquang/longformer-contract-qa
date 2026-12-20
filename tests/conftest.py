"""Fixture dùng chung: model ngẫu nhiên cùng kiến trúc Longformer (không cần tải trọng số).

Model ngẫu nhiên trả lời bừa, nên test chỉ kiểm cấu trúc và tính nhất quán, KHÔNG kiểm đáp án đúng/sai.
"""
import pytest
from transformers import AutoTokenizer, LongformerConfig, LongformerForQuestionAnswering

from longformer_qa.config import MODEL_NAME, device
from longformer_qa.data import load_contracts


@pytest.fixture(scope="session")
def tokenizer():
    return AutoTokenizer.from_pretrained(MODEL_NAME)


@pytest.fixture(scope="session")
def model(tokenizer):
    config = LongformerConfig(
        vocab_size=len(tokenizer), hidden_size=64, num_hidden_layers=2, num_attention_heads=2,
        intermediate_size=128, attention_window=64, max_position_embeddings=4098,
        pad_token_id=tokenizer.pad_token_id, sep_token_id=tokenizer.sep_token_id,
    )
    return LongformerForQuestionAnswering(config).to(device).eval()


@pytest.fixture(scope="session")
def contract():
    return max(load_contracts(), key=lambda c: c["num_tokens"])
