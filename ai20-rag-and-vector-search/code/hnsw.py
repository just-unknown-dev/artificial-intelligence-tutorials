# AI20: a small HNSW (hierarchical navigable small world) index, written by hand to show how vector databases find
# near neighbors without comparing the question with every vector. It follows Malkov & Yashunin (arXiv 1603.09320):
#   - every vector gets a random top layer (most only layer 0, fewer and fewer on the layers above);
#   - each layer is a graph that links every vector to a few close ones (M; 2 x M on layer 0);
#   - a search starts at the entry point on the top layer, walks greedily toward the query, drops a layer, and repeats;
#     on layer 0 it keeps a list of the ef best vectors found so far (ef: the "beam" size, recall vs speed).
# Neighbors are picked with the paper's heuristic (Algorithm 4, without its optional extensions): a candidate is kept
# only if it's closer to the new vector than to any neighbor already kept, which keeps links pointing in many directions.
# Vectors must be scaled to length 1, so similarity is a dot product (cosine). Pure Python + NumPy: it counts how many
# vectors each search compares, which is the fair measure here (real libraries do the same steps in compiled code).

import heapq

import numpy as np


class HNSW:
    def __init__(self, vectors, M=16, ef_construction=64, seed=0):
        self.X = vectors
        self.M, self.M0, self.efc = M, 2 * M, ef_construction
        self.mL = 1 / np.log(M)                        # the paper's level multiplier
        self.rng = np.random.default_rng(seed)
        self.links = []                                # links[layer][node] = list of neighbor ids
        self.level = {}                                # node -> its top layer
        self.entry, self.top = None, -1
        self.compared = 0                              # vectors compared (similarities computed) so far

    def sims(self, q, ids):
        self.compared += len(ids)
        return self.X[ids] @ q

    def search_layer(self, q, entries, ef, layer):
        """Best-first search on one layer; entries are (similarity, id). Returns up to ef (similarity, id), best first."""
        visited = {i for _, i in entries}
        frontier = [(-s, i) for s, i in entries]       # max-heap by similarity (negated)
        best = list(entries)                           # min-heap: the worst of the best ef sits on top
        heapq.heapify(frontier)
        heapq.heapify(best)
        while frontier:
            neg, node = heapq.heappop(frontier)
            if -neg < best[0][0]:                      # nothing left that can improve the list
                break
            new = [n for n in self.links[layer][node] if n not in visited]
            if not new:
                continue
            visited.update(new)
            for s, n in zip(self.sims(q, new).tolist(), new):
                if len(best) < ef or s > best[0][0]:
                    heapq.heappush(frontier, (-s, n))
                    heapq.heappush(best, (s, n))
                    if len(best) > ef:
                        heapq.heappop(best)
        return sorted(best, reverse=True)

    def select(self, candidates, m):
        """The paper's neighbor heuristic: keep a candidate only if no kept neighbor is closer to it than the new vector."""
        kept = []
        for s, c in candidates:                        # candidates sorted best first
            if len(kept) == m:
                break
            if kept and self.sims(self.X[c], [k for _, k in kept]).max() > s:
                continue
            kept.append((s, c))
        return kept

    def insert(self, i):
        q = self.X[i]
        level = int(-np.log(1.0 - self.rng.random()) * self.mL)
        self.level[i] = level
        while len(self.links) <= level:
            self.links.append({})
        for layer in range(level + 1):
            self.links[layer][i] = []
        if self.entry is None:
            self.entry, self.top = i, level
            return
        entries = [(float(self.sims(q, [self.entry])[0]), self.entry)]
        for layer in range(self.top, level, -1):       # above the new vector's level: just walk down greedily
            entries = self.search_layer(q, entries, 1, layer)[:1]
        for layer in range(min(self.top, level), -1, -1):
            found = self.search_layer(q, entries, self.efc, layer)
            limit = self.M0 if layer == 0 else self.M
            self.links[layer][i] = [c for _, c in self.select(found, self.M)]
            for c in self.links[layer][i]:             # links go both ways; trim a neighbor's list if it got too long
                nbrs = self.links[layer][c] + [i]
                if len(nbrs) > limit:
                    ranked = sorted(zip(self.sims(self.X[c], nbrs).tolist(), nbrs), reverse=True)
                    nbrs = [n for _, n in self.select(ranked, limit)]
                self.links[layer][c] = nbrs
            entries = found
        if level > self.top:
            self.entry, self.top = i, level

    def search(self, q, k=10, ef=32):
        """The k most similar vectors to q (a length-1 vector), as (similarity, id), best first."""
        entries = [(float(self.sims(q, [self.entry])[0]), self.entry)]
        for layer in range(self.top, 0, -1):
            entries = self.search_layer(q, entries, 1, layer)[:1]
        return self.search_layer(q, entries, max(ef, k), 0)[:k]

    def greedy_path(self, q):
        """For pictures: the nodes a search visits on each upper layer (a pure greedy walk: move while a neighbor is closer)."""
        node = self.entry
        s = float(self.X[node] @ q)
        path = []
        for layer in range(self.top, 0, -1):
            hops = [node]
            while True:
                nbrs = self.links[layer][node]
                ss = self.X[nbrs] @ q if nbrs else np.array([])
                if len(ss) == 0 or ss.max() <= s:
                    break
                node, s = nbrs[int(ss.argmax())], float(ss.max())
                hops.append(node)
            path.append({"layer": layer, "hops": hops})
        return path, node

    def edges(self):
        """Number of links stored (each direction counted once per list)."""
        return sum(len(v) for layer in self.links for v in layer.values())
