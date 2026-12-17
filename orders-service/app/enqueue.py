"""Manually (re-)enqueue pricing for existing orders.

    docker compose exec orders-worker python -m app.enqueue 12 [13 ...]
    docker compose exec orders-worker python -m app.enqueue drift     # run the drift job now

Used for the "repeated execution" experiment: the job UPDATEs the existing
order, so running it again must not create duplicates.
"""

import asyncio
import sys

from arq import create_pool
from arq.connections import RedisSettings

from . import config


async def main(args: list[str]) -> None:
    redis = await create_pool(RedisSettings(host=config.REDIS_HOST, port=config.REDIS_PORT))
    if args == ["drift"]:
        job = await redis.enqueue_job("drift_check")
        print(f"enqueued drift_check job_id={job.job_id}")
        await redis.aclose()
        return
    for oid in map(int, args):
        job = await redis.enqueue_job("price_order", oid)
        print(f"enqueued price_order({oid}) job_id={job.job_id}")
    await redis.aclose()


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:]))
