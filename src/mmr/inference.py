"""Generation backends: vLLM for real runs (GPU), HF transformers for debugging without vLLM."""
class VLLMBackend:
    def __init__(self, model: str, dtype: str, seed: int, **kwargs):
        from vllm import LLM

        self.llm = LLM(model=model, dtype=dtype, seed=seed, **kwargs)

    def generate(self, prompts: list[str], max_new_tokens: int, temperature: float,
                 top_p: float, stop: list[str], skip_special_tokens: bool = True,
                 top_k: int = -1) -> tuple[list[str], list[bool]]:
        """(completions, truncated): truncated = stopped by max_new_tokens. skip_special_tokens=False keeps the
        gpt-oss harmony markers (<|channel|>final<|message|>), so the final answer can be told from the reasoning."""
        from vllm import SamplingParams

        params = SamplingParams(max_tokens=max_new_tokens, temperature=temperature, top_p=top_p, top_k=top_k, stop=stop,
                                skip_special_tokens=skip_special_tokens)
        outs = [o.outputs[0] for o in self.llm.generate(prompts, params)]
        return [o.text for o in outs], [o.finish_reason == "length" for o in outs]


class HFBackend:
    def __init__(self, model: str, dtype: str, seed: int, batch_size: int = 8, **_):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model, torch_dtype=getattr(torch, dtype), device_map="auto").eval()
        self.batch_size = batch_size

    def generate(self, prompts: list[str], max_new_tokens: int, temperature: float,
                 top_p: float, stop: list[str], skip_special_tokens: bool = True,
                 top_k: int = -1) -> tuple[list[str], list[bool]]:
        import torch
        from tqdm import tqdm

        outs, truncated = [], []
        sample = temperature > 0
        for i in tqdm(range(0, len(prompts), self.batch_size), desc="generate"):
            batch = self.tok(prompts[i:i + self.batch_size], return_tensors="pt", padding=True).to(self.model.device)
            with torch.no_grad():
                gen = self.model.generate(
                    **batch, max_new_tokens=max_new_tokens, do_sample=sample,
                    temperature=temperature if sample else None, top_p=top_p if sample else None,
                    top_k=(top_k if top_k > 0 else None) if sample else None, stop_strings=stop or None, tokenizer=self.tok, pad_token_id=self.tok.pad_token_id)
            new = gen[:, batch["input_ids"].shape[1]:]
            texts = self.tok.batch_decode(new, skip_special_tokens=skip_special_tokens)
            if not skip_special_tokens:  # padding / EOS markers
                texts = [t.replace(self.tok.pad_token, "") for t in texts]
            # HF keeps the stop string in the output; cut it like vLLM does
            outs.extend(t[:min((t.find(s) for s in stop if s in t), default=len(t))] for t in texts)
            n_new = (new != self.tok.pad_token_id).sum(dim=1)
            truncated.extend(bool(n >= max_new_tokens) and not any(s in t for s in stop)
                             for n, t in zip(n_new.tolist(), texts))
        return outs, truncated


def load_backend(name: str, model: str, **kwargs):
    return {"vllm": VLLMBackend, "hf": HFBackend}[name](model, **kwargs)
