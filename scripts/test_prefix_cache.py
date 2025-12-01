"""
Simple test script to verify prefix cache functionality.
Tests if the KV cache pool correctly reuses cached prefixes.
"""

import asyncio
import time
from openai import AsyncOpenAI


API_URL = "http://127.0.0.1:8000"
MODEL = "jiuge"


async def test_prefix_cache():
    """
    Test prefix cache by sending requests with shared prefixes.
    The second request should be faster due to cache reuse.
    """
    client = AsyncOpenAI(base_url=API_URL, api_key="default")
    
    # First turn
    first_prompt = "请详细解释以下概念：人工智能"
    
    # First request - no cache
    print("=" * 60)
    print("Test 1: First turn (no cache)")
    print(f"User: {first_prompt}")
    print("-" * 60)
    
    start_time = time.time()
    
    response = await client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": first_prompt}],
        max_tokens=50,
        stream=False
    )
    
    end_time = time.time()
    total_time_1 = end_time - start_time
    first_response = response.choices[0].text
    
    print(f"Assistant: {first_response}")
    print(f"Total time: {total_time_1:.3f}s")
    
    # Wait a bit to ensure cache is stored
    await asyncio.sleep(0.5)
    
    # Second request - multi-turn conversation (should reuse first turn cache)
    second_prompt = "能举个具体的例子吗？"
    
    print("\n" + "=" * 60)
    print("Test 2: Second turn (should reuse cache from first turn)")
    print(f"User: {second_prompt}")
    print("-" * 60)
    
    start_time = time.time()
    
    response = await client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "user", "content": first_prompt},
            {"role": "assistant", "content": first_response},
            {"role": "user", "content": second_prompt}
        ],
        max_tokens=512,
        stream=False
    )
    
    end_time = time.time()
    total_time_2 = end_time - start_time
    second_response = response.choices[0].text
    
    print(f"Assistant: {second_response}")
    print(f"Total time: {total_time_2:.3f}s")
    
    # Third request - new conversation (should not hit cache)
    new_prompt = "描述一下量子计算的基本原理"
    
    await asyncio.sleep(0.5)
    
    print("\n" + "=" * 60)
    print("Test 3: New conversation (no cache)")
    print(f"User: {new_prompt}")
    print("-" * 60)
    
    start_time = time.time()
    
    response = await client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": new_prompt}],
        max_tokens=512,
        stream=False
    )
    
    end_time = time.time()
    total_time_3 = end_time - start_time
    new_response = response.choices[0].text
    
    print(f"Assistant: {new_response}")
    print(f"Total time: {total_time_3:.3f}s")
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Test 1 (first turn):    Time = {total_time_1:.3f}s")
    print(f"Test 2 (second turn):   Time = {total_time_2:.3f}s")
    print(f"Test 3 (new conv):      Time = {total_time_3:.3f}s")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(test_prefix_cache())

