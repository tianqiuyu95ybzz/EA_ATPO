"""Exercise the native ATPO patient/verifier call using real SFT Actor generations."""

import argparse
import asyncio
import json
import os
from pathlib import Path

from aiohttp import web
from langchain_core.messages import convert_to_messages
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from recipe.atpo.api_request_async import request_vllm_async
from recipe.atpo.chat_model import ChatModel
from recipe.atpo.user_assistant_agent_loop import call_api, extract_answer, should_continue


async def fault_checks():
    previous = os.environ["ATPO_PATIENT_URL"]
    timeout = os.environ.get("ATPO_PATIENT_TIMEOUT")
    async def handler(request):
        mode = (await request.json())["prompt"]
        if mode == "timeout":
            await asyncio.sleep(0.2)
        if mode == "http":
            return web.Response(status=503)
        if mode == "malformed":
            return web.json_response({"bad": True})
        return web.json_response({"choices": [{"text": "  "}]})

    app = web.Application()
    app.router.add_post("/v1/completions", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = runner.addresses[0][1]
    os.environ["ATPO_PATIENT_URL"] = f"http://127.0.0.1:{port}/v1/completions"
    os.environ["ATPO_PATIENT_TIMEOUT"] = "0.1"
    try:
        checks = await asyncio.gather(*[
            request_vllm_async(mode, "", max_try=2, retry_interval=0)
            for mode in ("timeout", "http", "malformed", "empty")
        ])
        assert checks == [None] * 4
    finally:
        await runner.cleanup()
        os.environ["ATPO_PATIENT_URL"] = previous
        if timeout is None:
            os.environ.pop("ATPO_PATIENT_TIMEOUT", None)
        else:
            os.environ["ATPO_PATIENT_TIMEOUT"] = timeout


class TokenIds:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __getattr__(self, key):
        return getattr(self.tokenizer, key)

    def apply_chat_template(self, *args, **kwargs):
        kwargs.setdefault("return_dict", False)
        return self.tokenizer.apply_chat_template(*args, **kwargs)


async def test_dialogue(actor_path, cases):
    tokenizer = AutoTokenizer.from_pretrained(actor_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        actor_path, device_map={"": 0}, dtype=torch.bfloat16,
        local_files_only=True, attn_implementation="sdpa",
    ).eval()
    chat = ChatModel.model_construct(model_name="qwen3", client=None, tokenizer=TokenIds(tokenizer), max_tokens=4096)
    result = []
    for offset, row in enumerate(cases):
        info = row["extra_info"]
        messages = convert_to_messages(info["prompt"])
        episode = {"offset": offset, "patient_turns": 0, "valid_verifier_turns": 0,
                   "feedback_in_actor_tokens": 0}
        config = {"configurable": {"atomic_facts": info["atomic_facts"],
                                    "max_assistant_turns": 4, "apikey": ""}}
        previous_ids = None
        previous_feedback = None
        for turn in range(4):
            req, ids, mask = await chat.preprocess(messages)
            if previous_ids is not None:
                assert ids[:len(previous_ids)] == previous_ids
                addition = tokenizer.decode(ids[len(previous_ids):], skip_special_tokens=True)
                assert previous_feedback.strip() in addition
                episode["feedback_in_actor_tokens"] += 1
            inputs = torch.tensor([ids], dtype=torch.long, device="cuda:0")
            with torch.inference_mode():
                output = model.generate(inputs, max_new_tokens=768, do_sample=False,
                                        temperature=None, top_p=None, top_k=None)
            action = await chat._postprocess(req, ids, mask, output[0, len(ids):].tolist())
            messages.append(action)
            parsed = extract_answer(action.content)
            if should_continue({"messages": messages}, config) == "end":
                episode["terminal"] = "final_answer" if parsed and "Final Answer:" in parsed else "turn_limit"
                break
            if not parsed or not parsed.startswith("Question:"):
                episode["terminal"] = "invalid_question"
                break
            returned = await call_api({"messages": messages}, config)
            response = returned["messages"][0]
            tag = response.additional_kwargs["verifier_response"]
            if tag == "<HUMAN_Timeout>" or not response.content.strip():
                episode["terminal"] = "patient_error"
                break
            episode["patient_turns"] += 1
            episode["valid_verifier_turns"] += int(tag in {"<Multiple>", "<Repeated>", "<Normal>"})
            previous_ids = list(action.response_metadata["prompt_ids"])
            previous_feedback = response.content
            messages.append(response)
        result.append(episode)
    return result


async def main(a):
    await fault_checks()
    result = {"fault_paths_passed": 4}
    table = pq.read_table(a.train, columns=["extra_info"])
    cases = table.slice(0, 4).to_pylist()
    result["episodes"] = await test_dialogue(a.actor, cases)
    print("ATPO_PATIENT_SMOKE " + json.dumps(result, sort_keys=True), flush=True)
    assert any(ep["feedback_in_actor_tokens"] >= 2 and ep["valid_verifier_turns"] >= 2
               for ep in result["episodes"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    asyncio.run(main(parser.parse_args()))
