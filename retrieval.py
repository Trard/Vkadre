"""Rank works across independent story clues and keep the original evidence bindings."""
from collections import Counter
import json
import sqlite3
from threading import Lock

import numpy as np
from filters import STOP, words

MAX_WORKS = 16
MAX_PASSAGES_PER_WORK = 3
ANCHOR_STOP = STOP | words(
    "ищу помоги вспомнить фильм сериал мультфильм картина серия сезон эпизод сюжет герой главный персонаж актёр режиссёр название"
)


class FragmentSearch:
    def __init__(self, fragments):
        self.fragments = fragments
        self.lock = Lock()
        self.fts = sqlite3.connect("", check_same_thread=False)
        self.fts.execute("CREATE VIRTUAL TABLE passage USING fts5(text, work UNINDEXED, kind UNINDEXED)")
        with self.fts:
            self.fts.executemany("INSERT INTO passage(rowid, text, work, kind) VALUES (?, ?, ?, ?)",
                                 ((pos + 1, text, work, kind) for pos, (_, work, kind, text) in enumerate(fragments)))

    def lexical(self, query, works_json, kinds_json):
        terms = sorted(term for term in words(query) - STOP if len(term) >= 3)
        if not terms:
            return []
        expression = " OR ".join(f'"{term}"*' for term in terms)
        with self.lock:
            rows = self.fts.execute("""
                SELECT rowid - 1 FROM passage WHERE passage MATCH ?
                AND work IN (SELECT value FROM json_each(?))
                AND kind IN (SELECT value FROM json_each(?))
                ORDER BY rank LIMIT 240
            """, (expression, works_json, kinds_json)).fetchall()
        return [row[0] for row in rows]

    def select(self, queries, similarities, indices, pool, kinds, *, original_query=None, diagnostics=None):
        totals = Counter()
        dense_leaders = []
        best_by_list = []
        original_ranking = None
        eligible_positions = set(indices)
        works_json, kinds_json = json.dumps(list(pool)), json.dumps(sorted(kinds))
        for query, scores in zip(queries, similarities.T, strict=True):
            dense = indices[np.argsort(-scores, kind="stable")]
            lexical = [pos for pos in self.lexical(query, works_json, kinds_json) if pos in eligible_positions]
            if query == original_query:
                original_ranking = lexical
            for ranking, weight, is_dense in ((dense, 1.0, True), (lexical, 0.8, False)):
                best = {}
                for pos in ranking:
                    work = self.fragments[pos][1]
                    if work in best:
                        continue
                    best[work] = int(pos)
                    rank = len(best)
                    totals[work] += weight / (10 + rank)
                    if is_dense and rank <= 2:
                        dense_leaders.append(work)
                    if rank == 30:
                        break
                best_by_list.append(best)
        # Keep strong individual clues even when other details describe many different works.
        chosen = list(dict.fromkeys(dense_leaders + [work for work, _ in totals.most_common()]))[:MAX_WORKS]
        # Reserve one of the existing slots only when multiple query terms occur in the same source passage.
        anchor_pos = None
        anchor_work = None
        anchor = None
        original_terms = {term for term in words(original_query or "") - ANCHOR_STOP
                          if len(term) >= 3 and not term.isdigit()}
        if len(original_terms) >= 3:
            if original_ranking is None:
                original_ranking = self.lexical(original_query, works_json, kinds_json)
            leader = next((pos for pos in original_ranking if pos in eligible_positions), None)
            if leader is not None:
                fid, work, _, text = self.fragments[leader]
                matched = len(original_terms & words(text))
                if matched >= 3 and 2 * matched >= len(original_terms):
                    anchor_pos, anchor_work = leader, work
                    work_added = work not in chosen
                    if work_added:
                        chosen = chosen[:MAX_WORKS - 1] + [work]
                    anchor = {"work": work, "passage": fid, "matched_terms": matched,
                              "query_terms": len(original_terms), "work_added": work_added,
                              "passage_added": work_added}
        passages, locations = [], {}
        for work in chosen:
            positions = list(dict.fromkeys(ranking[work] for ranking in best_by_list if work in ranking))
            # Reserve room for evidence from the separate clues before a second lexical match.
            dense_positions = [ranking[work] for ranking in best_by_list[::2] if work in ranking]
            positions = list(dict.fromkeys(dense_positions + positions))[:MAX_PASSAGES_PER_WORK]
            if anchor_pos is not None and work == anchor_work and anchor_pos not in positions:
                positions = positions[:MAX_PASSAGES_PER_WORK - 1] + [anchor_pos]
                anchor["passage_added"] = True
            for pos in positions:
                fid, _, kind, text = self.fragments[pos]
                passages.append({"id": fid, "work": work, "text": text})
                locations[fid] = (work, kind, fid)
        if diagnostics is not None and anchor is not None:
            diagnostics["lexical_anchor"] = anchor
        return passages, locations
