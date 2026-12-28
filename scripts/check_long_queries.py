"""Rejected ranking experiment on the development prompts only. Never alters the server."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import tempfile
import os
from unittest.mock import patch


async def experiment():
    from mcp.client import Client
    from fl_studio_mcp.server import build_app
    from fl_studio_mcp.tools import _toolsets as tools

    original = tools._SearchIndex.search
    choices = {}

    def record(self, query, candidates):
        ranked = original(self, query, candidates)
        words = {tools._stem(t) for t in tools._tokenize_raw(query.casefold())
                 if t not in tools._STOPWORDS and not t.isdigit()}

        def alternative(item):
            score, spec = item
            doc = self.docs[spec.name]
            identifiers = doc.name_tf.keys() | doc.title_tf.keys() | doc.literal_tf.keys()
            return score + 3 * sum(self.idf.get(t, 1) for t in sorted(words & identifiers))

        revised = sorted(ranked, key=alternative, reverse=True) if len(words) >= 8 else ranked
        choices[query] = [items[0][1].name if items else None for items in (ranked, revised)]
        return ranked

    prompts = Path(__file__).resolve().parents[1] / "benchmarks" / "producer-requests.json"
    outcomes = []
    with patch.object(tools._SearchIndex, "search", record):
        async with Client(build_app(toolsets="compact")) as client:
            for case in json.loads(prompts.read_text("utf-8-sig")):
                if case["acceptable"]:
                    query = case["prompt"]
                    response = await client.call_tool("fl_search_tools", {"query": query})
                    assert not response.is_error
                    pair = choices[query]
                    outcomes.append([name in case["acceptable"] for name in pair])
                    if pair[0] != pair[1]:
                        print(pair, outcomes[-1])
    print("first choices", [sum(col) for col in zip(*outcomes)], "of", len(outcomes))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder, patch.dict(
        os.environ, FLMCP_USER_DATA_DIR=folder, FLMCP_STATE_DIR=folder, FLMCP_JOURNAL_PERSIST="0"
    ):
        asyncio.run(experiment())
