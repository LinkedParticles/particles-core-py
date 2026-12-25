# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""How the subject graph holds together: components, cut beliefs, stranded regions.

The graph ``G`` is bipartite over the ACTIVE beliefs: one node per Subject some
ACTIVE belief names, one node per belief that names two or more of them, and an
edge from each such belief to each of its subjects. A belief that names one
subject is weight on that subject, not a node. The caller decides which
subjects are in ``G`` (id-named subjects and subjects with no ACTIVE belief are
left out before this module sees the beliefs).

- The **main body** is the component with the most subjects; ties break on the
  most beliefs, then on the smallest subject id.
- An **island** is any other component.
- A **load-bearing belief** is a belief node that is an articulation point of
  the main body.
- A **pendant region** of a load-bearing belief ``b`` is the part of the main
  body that leaves it when ``b`` is removed, read from the block-cut tree rooted
  at the main body's largest block (ties go to the block whose sorted node ids
  come first): one region per child block of ``b``.
- A region is **outermost** when no load-bearing belief above ``b`` in that tree
  holds it on too.
- A region's **size** is the number of beliefs on its subjects; the belief
  that holds it on is not counted.
- ``strands(b)`` is the subjects and beliefs of every pendant region of ``b``.

The articulation points and blocks come from Hopcroft and Tarjan's
depth-first search, written iteratively so a long chain cannot exhaust the
interpreter's stack. Pure: plain values in, plain values out, no store and no
I/O. The ``core/`` library ban keeps graph libraries out of here.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field

__all__ = [
    "SIZE_BUCKETS",
    "STAKE_FLOOR",
    "Region",
    "SubjectGraph",
    "analyse",
    "size_bucket",
    "trivia",
]

#: The island and region size buckets the run record splits by.
SIZE_BUCKETS: tuple[str, ...] = ("1", "2", "3-9", "10+")

#: The stake, in beliefs, at which a load-bearing belief is counted in
#: ``load_bearing_10plus`` and can be load-bearing trivia.
STAKE_FLOOR = 10


def size_bucket(beliefs: int) -> str:
    """The size bucket of a region of ``beliefs`` beliefs."""
    if beliefs <= 1:
        return "1"
    if beliefs == 2:
        return "2"
    if beliefs < STAKE_FLOOR:
        return "3-9"
    return "10+"


@dataclass(frozen=True)
class Region:
    """One stranded region: an island, or an outermost pendant region.

    ``held_by`` is the load-bearing belief whose removal strands the region,
    ``None`` for an island. ``subjects`` is sorted.
    """

    subjects: tuple[str, ...]
    beliefs: int
    held_by: str | None = None


@dataclass(frozen=True)
class SubjectGraph:
    """What :func:`analyse` measured over one graph."""

    subjects_in_graph: int
    beliefs_in_graph: int
    components: int
    main_body: frozenset[str]
    main_body_beliefs: int
    islands: tuple[Region, ...]
    #: Outermost pendant regions of the main body, largest first.
    pendant: tuple[Region, ...]
    #: Every pendant region, nested ones included.
    pendant_regions: int
    #: ``strands(b)`` for every load-bearing belief: (subjects, beliefs).
    stakes: Mapping[str, tuple[int, int]]
    #: For each subject in a pendant region, the load-bearing beliefs that
    #: hold it on, outermost first.
    holders: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def island_subjects(self) -> int:
        return sum(len(r.subjects) for r in self.islands)

    @property
    def island_subject_share(self) -> float:
        if not self.subjects_in_graph:
            return 0.0
        return self.island_subjects / self.subjects_in_graph

    @property
    def pendant_subjects(self) -> int:
        return sum(len(r.subjects) for r in self.pendant)

    def load_bearing_at_least(self, beliefs: int = STAKE_FLOOR) -> list[str]:
        """The load-bearing beliefs whose stake holds ``beliefs`` beliefs or more, sorted."""
        return sorted(b for b, (_, n) in self.stakes.items() if n >= beliefs)

    def islands_by_bucket(self) -> dict[str, dict[str, int]]:
        """Islands, their subjects and the subjects' share of ``G``, by size bucket."""
        out = {b: {"islands": 0, "subjects": 0} for b in SIZE_BUCKETS}
        for region in self.islands:
            row = out[size_bucket(region.beliefs)]
            row["islands"] += 1
            row["subjects"] += len(region.subjects)
        return out


def analyse(beliefs: Mapping[str, Sequence[str]]) -> SubjectGraph:
    """Measure the graph the ACTIVE ``beliefs`` make, each mapped to its subjects in ``G``.

    A belief that names no subject in ``G`` is ignored. Every subject a belief
    names is a node. The result does not depend on the mapping's order.
    """
    subject_ids = sorted({s for subjects in beliefs.values() for s in subjects})
    index = {s: i for i, s in enumerate(subject_ids)}
    n_subjects = len(subject_ids)
    weight = [0] * n_subjects  # single-subject beliefs on each subject
    multi: list[tuple[str, tuple[int, ...]]] = []
    counted = 0
    for belief_id in sorted(beliefs):
        named = sorted({index[s] for s in beliefs[belief_id]})
        if not named:
            continue
        counted += 1
        if len(named) == 1:
            weight[named[0]] += 1
        else:
            multi.append((belief_id, tuple(named)))

    labels: list[str] = [*subject_ids, *(b for b, _ in multi)]
    n = len(labels)
    adj: list[list[int]] = [[] for _ in range(n)]
    for k, (_, members) in enumerate(multi):
        node = n_subjects + k
        for s in members:
            adj[node].append(s)
            adj[s].append(node)

    def node_beliefs(v: int) -> int:
        return weight[v] if v < n_subjects else 1

    components = _components(n, adj)
    if not components:
        return SubjectGraph(0, 0, 0, frozenset(), 0, (), (), 0, {}, {})

    def component_key(nodes: list[int]) -> tuple[int, int, str]:
        subjects = [v for v in nodes if v < n_subjects]
        total = sum(node_beliefs(v) for v in nodes)
        # Most subjects, then most beliefs, then the smallest subject id.
        return (-len(subjects), -total, min(labels[v] for v in subjects))

    components.sort(key=component_key)
    main, rest = components[0], components[1:]
    islands = tuple(
        sorted(
            (
                Region(
                    tuple(sorted(labels[v] for v in comp if v < n_subjects)),
                    sum(node_beliefs(v) for v in comp),
                )
                for comp in rest
            ),
            key=lambda r: (-r.beliefs, r.subjects),
        )
    )
    main_subjects = frozenset(labels[v] for v in main if v < n_subjects)
    main_beliefs = sum(node_beliefs(v) for v in main)

    pendant, n_pendant, stakes, holders = _pendant(main, adj, labels, n_subjects, node_beliefs)
    return SubjectGraph(
        subjects_in_graph=n_subjects,
        beliefs_in_graph=counted,
        components=len(components),
        main_body=main_subjects,
        main_body_beliefs=main_beliefs,
        islands=islands,
        pendant=pendant,
        pendant_regions=n_pendant,
        stakes=stakes,
        holders=holders,
    )


def _components(n: int, adj: list[list[int]]) -> list[list[int]]:
    seen = [False] * n
    out: list[list[int]] = []
    for start in range(n):
        if seen[start]:
            continue
        seen[start] = True
        comp = [start]
        stack = [start]
        while stack:
            v = stack.pop()
            for w in adj[v]:
                if not seen[w]:
                    seen[w] = True
                    comp.append(w)
                    stack.append(w)
        out.append(comp)
    return out


def _blocks(root: int, adj: list[list[int]], n: int) -> list[list[int]]:
    """The biconnected blocks of ``root``'s component (Hopcroft and Tarjan), iteratively."""
    disc = [-1] * n
    low = [0] * n
    clock = 0
    disc[root] = low[root] = clock
    clock += 1
    blocks: list[list[int]] = []
    edges: list[tuple[int, int]] = []
    stack: list[tuple[int, int, Iterator[int]]] = [(root, -1, iter(adj[root]))]
    while stack:
        v, parent, neighbours = stack[-1]
        descended = False
        for w in neighbours:
            if disc[w] == -1:
                disc[w] = low[w] = clock
                clock += 1
                edges.append((v, w))
                stack.append((w, v, iter(adj[w])))
                descended = True
                break
            if w != parent and disc[w] < disc[v]:
                low[v] = min(low[v], disc[w])
                edges.append((v, w))
        if descended:
            continue
        stack.pop()
        if not stack:
            break
        u = stack[-1][0]
        low[u] = min(low[u], low[v])
        if low[v] >= disc[u]:
            block: set[int] = set()
            while True:
                a, b = edges.pop()
                block.add(a)
                block.add(b)
                if (a, b) == (u, v):
                    break
            blocks.append(sorted(block))
    return blocks


def _pendant(
    main: list[int],
    adj: list[list[int]],
    labels: list[str],
    n_subjects: int,
    node_beliefs: Callable[[int], int],
) -> tuple[tuple[Region, ...], int, dict[str, tuple[int, int]], dict[str, tuple[str, ...]]]:
    """Outermost pendant regions, the pendant region count, stakes and holders."""
    n = len(labels)
    blocks = _blocks(min(main), adj, n)
    if not blocks:
        return (), 0, {}, {}
    membership: Counter[int] = Counter(v for block in blocks for v in block)
    cuts = sorted(v for v, k in membership.items() if k > 1)
    cut_index = {v: i for i, v in enumerate(cuts)}
    n_blocks = len(blocks)
    # Block-cut tree: block nodes 0..B-1, cut nodes B..B+C-1.
    tree: list[list[int]] = [[] for _ in range(n_blocks + len(cuts))]
    own_subjects = [0] * len(tree)
    own_beliefs = [0] * len(tree)
    own_nodes: list[list[int]] = [[] for _ in range(len(tree))]
    for b, block in enumerate(blocks):
        for v in block:
            if v in cut_index:
                c = n_blocks + cut_index[v]
                tree[b].append(c)
                tree[c].append(b)
            else:
                own_nodes[b].append(v)
    for v, i in cut_index.items():
        own_nodes[n_blocks + i].append(v)
    for t, nodes in enumerate(own_nodes):
        own_subjects[t] = sum(1 for v in nodes if v < n_subjects)
        own_beliefs[t] = sum(node_beliefs(v) for v in nodes)

    def is_cut_belief(t: int) -> bool:
        return t >= n_blocks and cuts[t - n_blocks] >= n_subjects

    # Root at the largest block; ties go to the block whose sorted labels come
    # first, a total order, so the root never depends on traversal order.
    root = min(
        range(n_blocks), key=lambda b: (-len(blocks[b]), sorted(labels[v] for v in blocks[b]))
    )
    parent = [-1] * len(tree)
    order = [root]
    parent[root] = root
    chain: list[tuple[str, ...]] = [()] * len(tree)
    for t in order:  # breadth-first; ``order`` grows as it is read
        for child in tree[t]:
            if parent[child] != -1:
                continue
            parent[child] = t
            # A block under a cut belief is held on by it, and by its holders.
            chain[child] = (*chain[t], labels[cuts[t - n_blocks]]) if is_cut_belief(t) else chain[t]
            order.append(child)
    sub_subjects = own_subjects[:]
    sub_beliefs = own_beliefs[:]
    for t in reversed(order[1:]):
        sub_subjects[parent[t]] += sub_subjects[t]
        sub_beliefs[parent[t]] += sub_beliefs[t]

    stakes: dict[str, tuple[int, int]] = {}
    holders: dict[str, tuple[str, ...]] = {}
    regions: list[Region] = []
    n_regions = 0
    for t in order:
        if not is_cut_belief(t):
            continue
        belief = labels[cuts[t - n_blocks]]
        children = [c for c in tree[t] if parent[c] == t]
        n_regions += len(children)
        stakes[belief] = (
            sum(sub_subjects[c] for c in children),
            sum(sub_beliefs[c] for c in children),
        )
        if chain[t]:
            continue  # nested inside an outer region
        for c in children:
            subjects = _subtree_subjects(c, tree, parent, own_nodes, n_subjects)
            regions.append(
                Region(tuple(sorted(labels[v] for v in subjects)), sub_beliefs[c], belief)
            )
    for t in order:
        if chain[t]:
            for v in own_nodes[t]:
                if v < n_subjects:
                    holders[labels[v]] = chain[t]
    regions.sort(key=lambda r: (-r.beliefs, r.subjects))
    return tuple(regions), n_regions, stakes, holders


def _subtree_subjects(
    top: int,
    tree: list[list[int]],
    parent: list[int],
    own_nodes: list[list[int]],
    n_subjects: int,
) -> list[int]:
    out: list[int] = []
    stack = [top]
    while stack:
        t = stack.pop()
        out.extend(v for v in own_nodes[t] if v < n_subjects)
        stack.extend(c for c in tree[t] if parent[c] == t)
    return out


def trivia(graph: SubjectGraph, marked: Collection[str], *, floor: int = STAKE_FLOOR) -> list[str]:
    """Load-bearing trivia: beliefs with a stake of ``floor`` or more that are ``marked``.

    The caller marks a belief that names an id-named subject or carries a
    stored ``SESSION_BOUND`` episode reading. A proxy: it feeds
    one figure and nothing acts on it.
    """
    return [b for b in graph.load_bearing_at_least(floor) if b in marked]
