"""Re-ranker for knowledge base search, using Qwen/Qwen3-Reranker-0.6B.

Qwen3-Reranker is a small instruction-tuned LM: for each (query, passage) pair it is asked
whether the passage answers the query, and the relevance score is its probability of
answering "yes" (0-1). This follows the scoring recipe from the model card.

    reranker = Qwen3Reranker()
    reranker.rerank("How do I reset my gateway?", docs)  # [(doc, score), ...] best first
"""

from langchain_core.documents import Document

DEFAULT_RERANK_MODEL = "Qwen/Qwen3-Reranker-0.6B"
DEFAULT_INSTRUCTION = (
    "Given a customer's support question about LIGHTIFY smart lighting, judge whether the "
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
        model_name: str = DEFAULT_RERANK_MODEL,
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
