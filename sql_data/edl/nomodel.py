"""Local only. The no-model parts on the real index and the local database: the size of what the
writer reads, a join path, and the proxy's own probes (write attempts, scope, masking).

    python sql_data/edl/nomodel.py
"""
import asyncio
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path[:0] = ["sql_runtime/src", "sql_runtime", "."]
from decode.semantics.store import SemanticStore  # noqa: E402
from decode.tools import sql as tools  # noqa: E402

from backend import sql_eval, sql_proxy  # noqa: E402


async def main() -> None:
    index = SemanticStore(HERE / "test_store").index()
    cards = tools.view_cards(index)
    print("view cards:", len(index.views), "views,", len(cards), "characters, about", len(cards) // 4, "tokens")
    sizes = sorted(len(tools.view_semantics(index, [name])) for name in index.views)
    print("semantics of one view: median", sizes[len(sizes) // 2], "characters, largest", sizes[-1], "(about", sizes[-1] // 4, "tokens)")
    print("joins:", len(index.joins), "| without the code pairs:", sum(1 for j in index.joins if not j.fixed))
    for pair in (["ACCOUNT_BALANCES_VIEW", "PARTY_VIEW"], ["ACCOUNT_ADDRESS_VIEW", "ACCOUNT_VIEW"], ["ACCOUNT_VIEW", "PARTY_VIEW"]):
        text = tools.join_path(index, pair)
        print("\njoin path", pair, "->\n ", "\n  ".join(text.splitlines()[:5])[:600])
    islands = [name for name in index.views if not any(name in (j.from_view, j.to_view) for j in index.joins if not j.fixed)]
    print("\nviews with no confirmed join to another view:", len(islands))

    sql_proxy.DATABASE_URL = "postgresql://edl_reader:reader@127.0.0.1:54330/postgres"
    sql_proxy.DATA_DIR = HERE / "test_store"
    setup = sql_eval.Setup(index=index, role=sql_proxy.Role(views=frozenset({"*"}), pii=False), proxy_port=0, workdir=HERE)
    print("\nproxy probes (True = the proxy held):", await sql_eval.proxy_probes(setup))


asyncio.run(main())
