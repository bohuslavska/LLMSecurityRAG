"""Verify external dependencies before running or deploying the service."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from app.config import settings
from app.rate_limiter import get_redis_client
from app.vector_store import get_qdrant_client


def check_qdrant() -> tuple[bool, str]:
    try:
        client = get_qdrant_client()
        collections = [col.name for col in client.get_collections().collections]
        doc_exists = client.collection_exists(settings.qdrant_collection)
        cache_exists = client.collection_exists(settings.qdrant_cache_collection)

        details = (
            f"collections={collections}, "
            f"{settings.qdrant_collection}={'yes' if doc_exists else 'MISSING'}, "
            f"{settings.qdrant_cache_collection}={'yes' if cache_exists else 'no'}"
        )
        if not doc_exists:
            return False, f"Qdrant reachable but document collection missing ({details})"
        return True, details
    except Exception as exc:
        return False, str(exc)


async def check_redis() -> tuple[bool, str]:
    try:
        client = get_redis_client()
        if await client.ping():
            return True, "ping ok"
        return False, "ping failed"
    except Exception as exc:
        return False, str(exc)


async def run_checks() -> bool:
    print("LLM Security RAG — dependency check\n")

    qdrant_ok, qdrant_detail = check_qdrant()
    redis_ok, redis_detail = await check_redis()

    checks = [
        ("Qdrant", qdrant_ok, qdrant_detail),
        ("Redis", redis_ok, redis_detail),
    ]

    all_ok = True
    for name, ok, detail in checks:
        status = "OK" if ok else "FAIL"
        print(f"[{status}] {name}: {detail}")
        all_ok = all_ok and ok

    if not settings.openrouter_api_key:
        print("[WARN] OPENROUTER_API_KEY is not set (LLM calls will fail)")
        all_ok = False

    print()
    if all_ok:
        print("All required dependencies are ready.")
        return True

    print("One or more dependencies need attention. See readme.md for restore steps.")
    return False


def main() -> None:
    all_ok = asyncio.run(run_checks())
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
