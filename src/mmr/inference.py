"""Generation backends: vLLM for real runs (GPU), HF transformers for debugging without vLLM."""
class VLLMBackend:
    def __init__(self, model: str, dtype: str, seed: int, **kwargs):
        from vllm import LLM

        self.llm = LLM(model=model, dtype=dtype, seed=seed, **kwargs)

    def generate(self, prompts: list[str], max_new_tokens: int, temperature: float,
                 top_p: float, stop: list[str]) -> list[str]:
        from vllm import SamplingParams

        params = SamplingParams(max_tokens=max_new_tokens, temperature=temperature, top_p=top_p, stop=stop)
        return [o.outputs[0].text for o in self.llm.generate(prompts, params)]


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
                 top_p: float, stop: list[str]) -> list[str]:
        import torch
        from tqdm import tqdm

        outs = []
        sample = temperature > 0
        for i in tqdm(range(0, len(prompts), self.batch_size), desc="generate"):
            batch = self.tok(prompts[i:i + self.batch_size], return_tensors="pt", padding=True).to(self.model.device)
            with torch.no_grad():
                gen = self.model.generate(
                    **batch, max_new_tokens=max_new_tokens, do_sample=sample,
                    temperature=temperature if sample else None, top_p=top_p if sample else None,
                    stop_strings=stop, tokenizer=self.tok, pad_token_id=self.tok.pad_token_id)
            texts = self.tok.batch_decode(gen[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)
            # HF keeps the stop string in the output; cut it like vLLM does
            outs.extend(t[:min((t.find(s) for s in stop if s in t), default=len(t))] for t in texts)
        return outs


def load_backend(name: str, model: str, **kwargs):
    return {"vllm": VLLMBackend, "hf": HFBackend}[name](model, **kwargs)
