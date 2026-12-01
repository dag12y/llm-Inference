# baseline_server.py: the deliberately slow server you are asked to beat.
# A minimal OpenAI-compatible /v1/chat/completions endpoint built on Hugging Face
# `generate()`. It handles ONE request at a time (a global lock): no batching, no
# KV-cache reuse across requests, no paging. Every request recomputes the shared
# system prompt from scratch.
import argparse, asyncio, json, threading, time, uuid

import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--port", type=int, default=8000)
args = ap.parse_args()

tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16, device_map="cuda:0")
model.eval()
LOCK = asyncio.Lock()            # one request at a time
app = FastAPI()


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": args.model, "object": "model"}]}


def _gen_kwargs(body):
    temp = float(body.get("temperature", 0.0) or 0.0)
    kw = dict(max_new_tokens=int(body.get("max_tokens", 256)), do_sample=temp > 0)
    if temp > 0:
        kw.update(temperature=temp, top_p=float(body.get("top_p", 1.0)))
    return kw


@app.post("/v1/chat/completions")
async def chat(request: Request):
    body = await request.json()
    prompt = tok.apply_chat_template(body["messages"], tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt, return_tensors="pt").to("cuda:0")
    n_prompt = inputs["input_ids"].shape[1]
    rid, created = f"chatcmpl-{uuid.uuid4().hex[:12]}", int(time.time())
    loop = asyncio.get_running_loop()
    _end = object()

    async def generate_pieces():
        """Yield text pieces. The asyncio lock makes requests wait their turn (one at a time)."""
        async with LOCK:
            streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
            result = {}

            def work():
                with torch.inference_mode():
                    out = model.generate(**inputs, streamer=streamer, pad_token_id=tok.eos_token_id,
                                         **_gen_kwargs(body))
                result["n"] = out.shape[1] - n_prompt

            worker = threading.Thread(target=work, daemon=True)
            worker.start()
            while (p := await loop.run_in_executor(None, lambda: next(streamer, _end))) is not _end:
                if p:
                    yield p
            await loop.run_in_executor(None, worker.join)
            usage["completion_tokens"] = result.get("n", 0)

    usage = {"prompt_tokens": n_prompt, "completion_tokens": 0}

    if not body.get("stream", False):
        text = [p async for p in generate_pieces()]
        return JSONResponse({"id": rid, "object": "chat.completion", "created": created, "model": args.model,
                             "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(text)},
                                          "finish_reason": "stop"}], "usage": usage})

    async def sse():
        def chunk(delta, finish=None, extra_usage=None):
            d = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": args.model,
                 "choices": [{"index": 0, "delta": delta, "finish_reason": finish}] if delta is not None else []}
            if extra_usage:
                d["usage"] = extra_usage
            return f"data: {json.dumps(d)}\n\n"
        async for p in generate_pieces():
            yield chunk({"content": p})
        yield chunk({}, "stop")
        yield chunk(None, extra_usage=usage)
        yield "data: [DONE]\n\n"

    return StreamingResponse(sse(), media_type="text/event-stream")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
