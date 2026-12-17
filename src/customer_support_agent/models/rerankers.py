"""Re-rankers for knowledge base search. Both have rerank(query, docs) -> [(doc, score)], best first.

Model names are in config.py.

- Qwen3Reranker (local): LOCAL_RERANK_MODEL (Qwen3-Reranker) on this computer. For each (query, passage)
  pair it is asked whether the passage answers the query; the score is its probability of
  answering "yes" (0-1), following the model card's recipe.
- LLMReranker (online): ONLINE_RERANK_MODEL, a chat model on OpenRouter, reads the question and all candidate
  passages in one call and gives each a 0-1 relevance score. (OpenRouter's dedicated rerank
  models are blocked by this workspace's guardrails.)

    reranker = Qwen3Reranker()          # or LLMReranker()
    reranker.rerank("How do I reset my gateway?", docs)  # [(doc, score), ...] best first
"""

import logging

from langchain_core.documents import Document
from pydantic import BaseModel, Field

from customer_support_agent.branding import about_product
from customer_support_agent.session_costs import SEARCH_TAG

from .config import FALLBACK_MODELS, LOCAL_RERANK_MODEL, ONLINE_RERANK_MODEL

logger = logging.getLogger(__name__)

DEFAULT_INSTRUCTION = (
    f"Given a customer's support question{about_product()}, judge whether the "
    "FAQ passage contains the answer"
)

_PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query "
    'and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
    "<|im_start|>user\n"
)
_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class Qwen3Reranker:
    """Scores (query, passage) pairs with Qwen3-Reranker. The model loads on first use."""

    def __init__(
        self,
        model_name: str = LOCAL_RERANK_MODEL,
        instruction: str = DEFAULT_INSTRUCTION,
        max_length: int = 1024,
        batch_size: int = 1,  # fastest on CPU (no padding); raise it on a GPU
    ):
        self.model_name = model_name
        self.instruction = instruction
        self.max_length = max_length
        self.batch_size = batch_size
        self._model = None

    def _load(self):
        if self._model is None:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self._torch = torch
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, padding_side="left")
            # float32 on CPU: the checkpoint's default bfloat16 runs ~10x slower on CPUs
            # without native bf16 support. Half precision is used only on a GPU.
            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self._model = AutoModelForCausalLM.from_pretrained(self.model_name, dtype=dtype).to(device).eval()
            self._yes_id = self._tokenizer.convert_tokens_to_ids("yes")
            self._no_id = self._tokenizer.convert_tokens_to_ids("no")
            self._prefix_ids = self._tokenizer.encode(_PREFIX, add_special_tokens=False)
            self._suffix_ids = self._tokenizer.encode(_SUFFIX, add_special_tokens=False)
        return self._model

    def _scores(self, query: str, passages: list[str]) -> list[float]:
        model, tok, torch = self._load(), self._tokenizer, self._torch
        texts = [f"<Instruct>: {self.instruction}\n<Query>: {query}\n<Document>: {p}" for p in passages]
        budget = self.max_length - len(self._prefix_ids) - len(self._suffix_ids)
        encoded = tok(texts, padding=False, truncation="longest_first", max_length=budget,
                      return_attention_mask=False)
        ids = [self._prefix_ids + seq + self._suffix_ids for seq in encoded["input_ids"]]
        batch = tok.pad({"input_ids": ids}, padding=True, return_tensors="pt").to(model.device)
        with torch.no_grad():
            last = model(**batch).logits[:, -1, :]  # next-token logits after the prompt
            yes_no = torch.stack([last[:, self._no_id], last[:, self._yes_id]], dim=1)
            return torch.nn.functional.log_softmax(yes_no, dim=1)[:, 1].exp().tolist()

    def rerank(self, query: str, docs: list[Document]) -> list[tuple[Document, float]]:
        """Score every doc against the query; best first."""
        scores: list[float] = []
        for start in range(0, len(docs), self.batch_size):
            chunk = docs[start : start + self.batch_size]
            scores += self._scores(query, [d.page_content for d in chunk])
        return sorted(zip(docs, scores), key=lambda pair: pair[1], reverse=True)


class PassageScore(BaseModel):
    index: int = Field(description="The passage number, as given.")
    score: float = Field(ge=0, le=1, description="How well the passage answers the question, 0-1.")


class PassageScores(BaseModel):
    scores: list[PassageScore] = Field(description="One score for every passage.")


LLM_RERANK_PROMPT = f"""You rank knowledge base passages for a customer support question{about_product()}.
Score every passage from 0 to 1 by how well it answers the question:
1 = answers it directly, 0.5 = related but only partly answers it, 0 = does not help.
Judge only by the passage text. Return a score for every passage number."""


class LLMReranker:
    """Scores all passages in one call to a chat model on OpenRouter (FALLBACK_MODELS if it
    fails). If every model fails, the vector search order is kept with score None, so search
    still works but nothing is cut off on made-up scores."""

    def __init__(self, model: str = ONLINE_RERANK_MODEL, max_chars: int = 1500):
        self.model_name = model
        self.max_chars = max_chars
        self._model = None

    def _load(self):
        """The scoring model, then FALLBACK_MODELS in order if a call fails (outage, rate
        limit, a model the account may not use), like the agent's fallback middleware."""
        if self._model is None:
            from langchain.chat_models import init_chat_model

            names = list(dict.fromkeys([self.model_name, *FALLBACK_MODELS]))
            chain = [init_chat_model(name).with_structured_output(PassageScores) for name in names]
            model = chain[0].with_fallbacks(chain[1:]) if len(chain) > 1 else chain[0]
            self._model = model.with_config(tags=[SEARCH_TAG])  # its cost counts as search
        return self._model

    def rerank(self, query: str, docs: list[Document]) -> list[tuple[Document, float]]:
        passages = "\n\n".join(f"[{i}]\n{d.page_content[: self.max_chars]}" for i, d in enumerate(docs))
        try:
            result: PassageScores = self._load().invoke(
                [
                    {"role": "system", "content": LLM_RERANK_PROMPT},
                    {"role": "user", "content": f"QUESTION:\n{query}\n\nPASSAGES:\n{passages}"},
                ]
            )
            by_index = {s.index: s.score for s in result.scores}
        except Exception:
            logger.exception("Online re-ranking failed with every model; keeping the vector search order")
            by_index = {}
        if not by_index:
            # No scores: the caller must not filter on them (score None = not re-ranked).
            return [(d, None) for d in docs]
        scored = [(d, by_index.get(i, 0.0)) for i, d in enumerate(docs)]
        # Stable sort: ties keep the vector search order.
        return sorted(scored, key=lambda pair: pair[1], reverse=True)
