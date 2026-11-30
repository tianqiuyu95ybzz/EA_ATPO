"""Check the exported model against the original SFT response format."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def response_action(text):
    if "<think>" in text and "</think>" not in text:
        return None
    answer = text.rsplit("</think>", 1)[-1]
    answer = re.split(r"<\|(?:im_end|endoftext)\|>", answer, maxsplit=1)[0]
    match = re.fullmatch(r"\s*(Question|Final Answer)\s*:\s*(.+?)\s*", answer, re.DOTALL)
    if not match:
        return None
    action, content = match.groups()
    if action == "Question" and "?" not in content:
        return None
    if re.search(r"(?m)^\s*(?:Question|Final Answer)\s*:", content):
        return None
    return action


def smoke(model_path, sft_records, private_outputs):
    examples = []
    chosen = Counter()
    with sft_records.open(encoding="utf-8") as source:
        for line_no, line in enumerate(source, 1):
            record = json.loads(line)
            action = response_action(record["response"])
            if action and chosen[action] < 3:
                examples.append((line_no, action, record["prompt"]))
                chosen[action] += 1
            if len(examples) == 6:
                break
    if len(examples) != 6:
        raise RuntimeError("Expected three official prompts of each action type")

    if torch.cuda.device_count() != 1 or torch.cuda.mem_get_info()[0] < 30 * 2**30:
        raise RuntimeError("Exported-model smoke needs one GPU with at least 30 GiB free")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, attn_implementation="sdpa",
        local_files_only=True, device_map={"": 0},
    ).eval()

    valid = Counter()
    agreement = Counter()
    with private_outputs.open("x", encoding="utf-8") as log, torch.inference_mode():
        for line_no, expected, prompt in examples:
            model_inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to("cuda:0")
            generated = model.generate(
                **model_inputs, max_new_tokens=768, do_sample=False,
                top_p=None, top_k=None, temperature=None,
            )
            suffix = generated[0, model_inputs.input_ids.shape[1]:]
            text = tokenizer.decode(suffix, skip_special_tokens=False)
            action = response_action(text)
            if action:
                valid[action] += 1
                if action == expected:
                    agreement[action] += 1
            log.write(json.dumps({"source_line": line_no, "reference_action": expected,
                                  "generated_action": action, "text": text}) + "\n")
            log.flush()

    result = {"count": len(examples), "valid_question": valid["Question"],
              "valid_final_answer": valid["Final Answer"],
              "agreement_question": agreement["Question"],
              "agreement_final_answer": agreement["Final Answer"]}
    print(json.dumps(result, sort_keys=True), flush=True)
    if not valid["Question"] or not valid["Final Answer"]:
        raise RuntimeError("The smoke did not observe both required action formats")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--private-outputs", type=Path, required=True)
    args = parser.parse_args()
    smoke(args.model, args.records, args.private_outputs)
