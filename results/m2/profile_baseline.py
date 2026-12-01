import argparse
import json
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, record_function
from transformers import AutoModelForCausalLM, AutoTokenizer

def profile_request(model_id, workload_path, out_dir):
    rows = [json.loads(line) for line in workload_path.read_text().splitlines()]
    tok = AutoTokenizer.from_pretrained(model_id)
    prompts = [tok.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=True)
               for row in rows]
    ids = tok(prompts)["input_ids"]
    index = min(range(len(ids)), key=lambda i: abs(len(ids[i]) - 1464))
    inputs = tok(prompts[index], return_tensors="pt").to("cuda:0")
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16,
                                                 device_map="cuda:0").eval()

    with torch.inference_mode():
        def prefill():
            return model(**inputs, use_cache=True, logits_to_keep=1)

        prefill()
        torch.cuda.synchronize()
        timings = []
        for _ in range(3):
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            output = prefill()
            end.record()
            end.synchronize()
            timings.append(start.elapsed_time(end))
            del output

        output = prefill()
        token = output.logits[:, -1].argmax(dim=-1, keepdim=True)
        cache = output.past_key_values
        kv_bytes = sum(t.numel() * t.element_size() for layer in cache.layers
                       for t in (layer.keys, layer.values))
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(4):
                with record_function("hf_batch1_decode_step"):
                    output = model(input_ids=token, past_key_values=cache, use_cache=True,
                                   logits_to_keep=1)
                    token = output.logits[:, -1].argmax(dim=-1, keepdim=True)
                    cache = output.past_key_values
            torch.cuda.synchronize()

    table = prof.key_averages().table(sort_by="self_device_time_total", row_limit=15)
    print(table)
    (out_dir / "hf_decode_operators.txt").write_text(table)
    prof.export_chrome_trace(str(out_dir / "hf_decode_trace.json"))
    stats = {
        "request_id": rows[index]["id"], "prompt_tokens": len(ids[index]),
        "prefill_ms": timings,
        "kv_bytes_per_token": kv_bytes / len(ids[index]),
        "weight_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
        "attention_implementation": model.config._attn_implementation,
        "gpu_name": torch.cuda.get_device_name(0),
    }
    (out_dir / "hf_profile.json").write_text(json.dumps(stats, indent=2))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("workload", type=Path)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    profile_request(args.model, args.workload, args.out_dir)
