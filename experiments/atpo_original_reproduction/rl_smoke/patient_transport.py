"""Loopback OpenAI-completions transport for the original ATPO patient and verifier."""

import asyncio
import os
from pathlib import Path
from urllib.parse import urlsplit

import aiohttp


async def request_vllm_async(content_str, apikey, model="Qwen3-8B", env="test",
                             session_id=None, temperature=0.8, max_token=1024,
                             do_sample=True, top_p=1.0, top_k=-1, max_try=5,
                             retry_interval=1):
    url = os.environ["ATPO_PATIENT_URL"]
    endpoint = urlsplit(url)
    if (endpoint.scheme != "http" or endpoint.hostname != "127.0.0.1"
            or endpoint.path != "/v1/completions" or not endpoint.port
            or endpoint.username or endpoint.password or endpoint.query or endpoint.fragment):
        raise ValueError("Patient transport requires a loopback completions endpoint")
    key = Path(os.environ["ATPO_PATIENT_KEY_FILE"]).read_text().strip()
    if not key:
        raise ValueError("Empty patient service credential")
    params = {
        "model": model,
        "prompt": content_str,
        "temperature": temperature if do_sample else 0.0,
        "max_tokens": max_token,
        "top_p": top_p,
        "seed": 42,
    }
    if top_k > 0:
        params["top_k"] = top_k
    timeout = aiohttp.ClientTimeout(total=float(os.getenv("ATPO_PATIENT_TIMEOUT", "45")))
    async with aiohttp.ClientSession(timeout=timeout, trust_env=False) as session:
        for attempt in range(1, max_try + 1):
            try:
                async with session.post(
                    url, json=params, headers={"Authorization": f"Bearer {key}"},
                    allow_redirects=False,
                ) as response:
                    response.raise_for_status()
                    text = (await response.json(content_type=None))["choices"][0]["text"]
                    if isinstance(text, str) and text.strip():
                        print("ATPO_PATIENT_TRANSPORT success", flush=True)
                        return text
                    print(f"ATPO_PATIENT_TRANSPORT empty attempt={attempt}", flush=True)
            except (aiohttp.ClientError, asyncio.TimeoutError, ValueError, KeyError, IndexError, TypeError) as error:
                print(f"ATPO_PATIENT_TRANSPORT attempt={attempt} failure={type(error).__name__}", flush=True)
            if attempt < max_try:
                await asyncio.sleep(retry_interval)
    return None
