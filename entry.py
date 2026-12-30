"""Design a sparse resilient railway using population samples and peak coordinates only."""

import heapq
import json
import math
import random
import sys

import numpy as np
from scipy.optimize import minimize, Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, diags, hstack, vstack
from scipy.sparse.csgraph import dijkstra, floyd_warshall, minimum_spanning_tree
from scipy.spatial import Delaunay, cKDTree
from scipy.spatial.distance import cdist


# Each trial trades access for speed and line length a little differently.
# Fields: seed, steps, value of catchment, bridge slack, detour slack,
#         distance between controls, price of bending, bend seed.
TRIALS = (
    (471, 35600, 1.0, 0.0, 0.0, 2.3, 1.0, 675),
    (4174, 35600, 0.79, 0.057, 0.023, 1.86, 0.93, 675),
    (7877, 35600, 1.18, 0.024, -0.007, 2.55, 0.78, 675),
    (3259, 42900, 0.93, 0.031, 0.012, 1.92, 1.08, 767),
    (5390, 42900, 0.66, 0.028, 0.037, 2.23, 1.07, 767),
    (7521, 42900, 1.32, 0.015, -0.011, 1.67, 0.89, 767),
)


def backbone(p, xy, weights, demand, trial):
    """Trade redundant track against coverage and detours, keeping the graph resilient."""
    n = len(p)
    straight = cdist(p, p)
    inv = 1 / (straight + np.eye(n)) / (n * (n - 1))
    tri = Delaunay(p).simplices
    pairs = {tuple(sorted((int(a), int(b)))) for t in tri for a, b in zip(t, np.roll(t, 1))}
    for i in range(n):
        pairs.update((int(min(i, j)), int(max(i, j))) for j in np.argsort(straight[i])[1:7])
    edges = sorted(pairs)
    lengths = np.array([straight[e] for e in edges])
    cover = [corridor(xy, p[i], p[j]) for i, j in edges]
    adj = [set() for _ in p]
    mat = np.zeros_like(straight)
    counts = np.zeros(len(xy), int)
    chosen = np.zeros(len(edges), bool)
    near = 0.0
    km = 0.0

    def toggle(k):
        nonlocal near, km
        i, j = edges[k]
        c = cover[k]
        if chosen[k]:
            counts[c] -= 1
            near -= weights[c[counts[c] == 0]].sum()
            adj[i].remove(j)
            adj[j].remove(i)
            km -= lengths[k]
            mat[i, j] = mat[j, i] = 0.0
        else:
            near += weights[c[counts[c] == 0]].sum()
            counts[c] += 1
            adj[i].add(j)
            adj[j].add(i)
            km += lengths[k]
            mat[i, j] = mat[j, i] = lengths[k]
        chosen[k] = not chosen[k]

    seed, steps, access, bridge_slack, detour_slack = trial[:5]
    thin = np.clip((1 - demand) * 1.54, 0, 1)
    weight = (256 + 149 * demand) * access
    weak_limit = 0.152 - 0.144 * demand + bridge_slack * thin
    direct_limit = 1.424 - 0.121 * demand + detour_slack * thin

    def criterion():
        # A bridge can put every trip to a branch at risk.
        stamp = [0] * n
        clock = weak = 0

        def visit(u, parent):
            nonlocal clock, weak
            clock += 1
            stamp[u] = low = clock
            for v in adj[u]:
                if v == parent:
                    continue
                if stamp[v]:
                    low = min(low, stamp[v])
                else:
                    back = visit(v, u)
                    if back > stamp[u]:
                        weak += straight[u, v]
                    low = min(low, back)
            return low

        visit(0, -1)
        if clock < n:
            return 1e6
        d = floyd_warshall(mat, directed=False)
        det = (d * inv).sum()
        return (
            km
            - weight * near
            + 1.3 * max(weak - weak_limit * km, 0)
            + 510 * max(det - direct_limit, 0)
            + 15 * det
        )

    # The nearest edges are a starting point, not a mandatory part of the result.
    tree = minimum_spanning_tree(straight).tocoo()
    for i, j in zip(tree.row, tree.col):
        toggle(edges.index((min(i, j), max(i, j))))
    rng = random.Random(seed)
    score = criterion()
    best, kept = score, chosen.copy()
    around = [[k for k, pair in enumerate(edges) if a in pair or b in pair] for a, b in edges]
    for t in range(steps):
        k = rng.randrange(len(edges))
        flips = [k]
        if rng.random() < 0.62:
            h = rng.choice(around[k])
            if chosen[k] == chosen[h]:
                continue
            flips.append(h)
        for e in flips:
            toggle(e)
        new = criterion()
        temp = 5.0 * (0.017 ** (t / steps))
        if new < score or rng.random() < math.exp((score - new) / temp):
            score = new
            if score < best:
                best, kept = score, chosen.copy()
        else:
            for e in flips:
                toggle(e)
    return [edges[k] for k in np.flatnonzero(kept)]


def corridor(xy, a, b):
    delta = b - a
    v = xy - a
    t = np.clip(v @ delta / (delta @ delta), 0, 1)
    d = v - t[:, None] * delta
    return np.flatnonzero((d * d).sum(axis=1) <= 0.9992)


def route(city, trial):
    spacing, bend_price, bend_seed = trial[5:]
    p = np.array(city["peaks"], float)
    people = np.array(city["people"], float)
    weights = people[:, 2] / people[:, 2].sum()
    xy = people[:, :2]
    tree = cKDTree(xy)
    core = people[np.linalg.norm(xy, axis=1) < 10, 2].sum() / 1e6
    total = people[:, 2].sum() / 1e6
    # Once half the population is outside, the centre poorly predicts total demand.
    spread = min(.5, weights[np.linalg.norm(xy, axis=1) > 20].sum())
    # Outlying peaks of much smaller size can be satellites of a single core.
    fringe = sum(weights[i].sum() for i in tree.query_ball_point(p[-12:], 2))
    isolated = np.clip((0.033 - fringe) / 0.019, 0, 1) * np.clip((core - 2.1) / 1.8, 0, 1)
    # Service targets are heuristics inferred from the central population, the
    # dispersion of the suburbs and the extent to which local peaks cluster.
    target = (
        np.clip(
            0.666
            + 0.096 * math.log(max(0.21, core / 1.45))
            + 0.014 * min(1.0, total / 5)
            - 0.32 * max(0.0, spread - 0.25)
            - 0.057 * max(0, 1.5 - core),
            0.525,
            0.786,
        )
        - 0.100 * isolated
    )
    demand = np.clip((total - 3.32) / 4 + (core - 1.5) * 0.29, 0, 1)
    density = (cdist(p, p) < 6).sum() / len(p) - 1
    grouped = np.clip(density - 2.8, 0, 1)
    urban = np.clip((core - 2.8) / 0.66, 0, 1) * np.clip(2 * (density - 2.62), 0, 1)
    demand = np.clip(demand - 0.64 * isolated + 0.43 * grouped * np.clip(core - 1, 0.1, 1), 0, 1)
    target = max(target, 0.499 + 0.332 * urban - 0.574 * max(0, spread - 0.233))
    target -= 0.035 * np.clip((1.52 - core) / 0.35, 0, 1)
    # A compact cluster may be served well by a short real railway.
    # Compare the busiest three cells per peak with the wider catchment.
    dense = np.sort(weights)[-3 * len(p):].sum()
    target = max(target, min(.90, dense / .55), min(.62, 3 * dense))
    demand = max(demand, 0.88 * grouped * np.clip((core - 1.34) / 0.28, 0, 1))
    # Dispersed population calls for through routes between outer centres.
    outer = np.clip(2.5 - 10.0 * core / total, 0, 1)
    demand = max(demand, outer)
    target = max(target, .525 + .05 * outer)
    points = list(p)
    links = []
    bends = []
    for i, j in backbone(p, xy, weights, demand, trial):
        a, b = p[i], p[j]
        count = max(2, round(np.linalg.norm(a - b) / spacing))
        for k in range(1, count):
            new = len(points)
            bends.append(len(links))
            points.append(a + (b - a) * (k / count))
            links.append((i, new))
            i = new
        links.append((i, j))
    points = np.array(points)
    serves = [corridor(xy, points[i], points[j]) for i, j in links]
    covered = np.zeros(len(xy), int)
    for span in serves:
        covered[span] += 1

    def dist2(u, w):
        t = np.clip((w * u[:, None, :]).sum(axis=2) / (u * u).sum(axis=1)[:, None], 0, 1)
        d = w - t[:, :, None] * u[:, None, :]
        return (d * d).sum(axis=2)

    # Curve the line slightly to bring more neighbourhoods within a short walk.
    rng = random.Random(bend_seed)
    for step in (1.22, 0.93, 0.65, 0.42, 0.26, 0.19, 0.12, 0.075, 0.04, 0.021):
        rng.shuffle(bends)
        for k in bends:
            i, j = links[k]
            h = links[k + 1][1]
            a, b, c = points[[i, j, h]]
            mid = (a + c) * 0.5
            left = np.linalg.norm(b - a)
            right = np.linalg.norm(b - c)
            r = (c - a) / np.linalg.norm(c - a)
            perp = np.array([-r[1], r[0]])
            offsets = np.linspace(-step, step, 31)[:, None] * perp
            choices = np.vstack(
                [b, mid, mid + offsets, b + offsets, b + offsets + 0.22 * r, b + offsets - 0.22 * r]
            )
            lens = np.linalg.norm(choices - a, axis=1) + np.linalg.norm(choices - c, axis=1)
            for t in (k, k + 1):
                covered[serves[t]] -= 1
            nearby = np.array(tree.query_ball_point(mid, max(left, right) + 3), int)
            nearby = nearby[covered[nearby] == 0]
            seen = (
                np.minimum(dist2(choices - a, xy[nearby] - a), dist2(choices - c, xy[nearby] - c))
                <= 0.9992
            )
            value = seen @ weights[nearby] - (0.00362 - 0.0019 * demand) * bend_price * lens
            value[np.max(abs(choices), axis=1) > 30.48] = -1e5
            points[j] = choices[np.argmax(value)]
            for t in (k, k + 1):
                u, v = links[t]
                serves[t] = corridor(xy, points[u], points[v])
                covered[serves[t]] += 1

    # A stop just short of a high density area is often as effective as a line through it.
    bases = points.tolist()
    source = cKDTree(points)
    cells = np.flatnonzero(covered == 0)
    # Find tight catchment boundaries shared by many houses. Two dwellings on
    # opposite sides of the line can often be reached by the same short branch.
    hot = cells[np.argsort(-weights[cells])[:1330]]
    pair = cKDTree(xy[hot]).query_pairs(1.994, output_type="ndarray")
    aa, bb = (xy[hot[pair[:, i]]] for i in [0, 1])
    radius = (bb - aa) / 2
    sep = np.linalg.norm(radius, axis=1)
    cross = np.stack([-radius[:, 1], radius[:, 0]], 1) * np.sqrt((0.998 / sep) ** 2 - 1)[:, None]
    mid = (aa + bb) / 2
    targets = np.concatenate([mid + cross, mid - cross])
    targets = targets[(abs(targets) < 30.45).all(axis=1)]
    ds, indices = source.query(targets, k=5)
    paths = []
    for i, tip in enumerate(targets):
        for span, idx in zip(ds[i], indices[i]):
            if span < 0.025 or span > min(ds[i, 0] + 1.95, 12):
                continue
            root = points[idx]
            near = np.array(tree.query_ball_point((root + tip) * 0.5, span * 0.5 + 1.001), int)
            near = near[covered[near] == 0]
            near = near[corridor(xy[near], root, tip)]
            if len(near):
                paths.append((int(idx), tip, near, max(0.15, span)))
    ds, indices = source.query(xy[hot], k=4)
    for z in range(len(hot)):
        for idx in indices[z]:
            root = points[idx]
            tip = xy[hot[z]]
            delta = tip - root
            span = np.linalg.norm(delta)
            end = tip - delta * (0.991 / span)
            near = np.array(tree.query_ball_point((root + tip) * 0.5, span * 0.5 + 1.1), int)
            near = near[covered[near] == 0]
            near = near[corridor(xy[near], root, end)]
            paths.append((int(idx), end, near, max(0.15, span - 0.991)))

    def quality(i):
        _, _, c, length = paths[i]
        return -weights[c[covered[c] == 0]].sum() / length

    heap = [(quality(i), i) for i in range(len(paths))]
    heapq.heapify(heap)
    # Add branches in order of extra residents per kilometre. A candidate's
    # gain can only decrease, so only the heap leader needs a fresh score.

    mass = weights[covered > 0].sum()
    while mass < target and heap:
        _, i = heapq.heappop(heap)
        q = quality(i)
        if heap and q > heap[0][0]:
            if q < 0:
                heapq.heappush(heap, (q, i))
            continue
        if q >= 0:
            break
        idx, tip, cost_cells, _ = paths[i]
        mass += weights[cost_cells[covered[cost_cells] == 0]].sum()
        links.append((idx, len(bases)))
        bases.append(tip.tolist())
        covered[cost_cells] += 1

    # Clip the ends and remove spurs that were made redundant later.
    def gain(i, j):
        if np.linalg.norm(i - j) < 0.0001:
            return np.array([], int)
        return corridor(xy, i, j)

    flat = np.asarray(bases)
    covered.fill(0)
    for u, v in links:
        covered[gain(flat[u], flat[v])] += 1
    mass = weights[covered > 0].sum()
    for k in range(len(links) - 1, len(serves) - 1, -1):
        u, v = links[k]
        root, tip = flat[[u, v]]
        near = gain(root, tip)
        covered[near] -= 1
        mass -= weights[near[covered[near] == 0]].sum()
        if mass >= target:
            links.pop(k)
            continue
        steps = np.linspace(0.03, 1, 80)
        free = near[covered[near] == 0]
        hits = dist2((tip - root) * steps[:, None], xy[free] - root) <= 0.9992
        ok = np.flatnonzero((hits @ weights[free] + mass) >= target - 1e-10)
        if len(ok):
            flat[v] = root + (tip - root) * steps[ok[0]]
        near = gain(root, flat[v])
        mass += weights[near[covered[near] == 0]].sum()
        covered[near] += 1

    # Bend relaxation. Preserve the full catchment budget while shortening
    # two spans at once. A short move along the chord can release a sharp turn.
    anchored = {u for u, v in links[len(serves) :]}
    bends = [k for k in bends if links[k][1] not in anchored]
    for step in (0.45, 0.25, 0.087, 0.031, 0.012):
        rng.shuffle(bends)
        for k in bends:
            i, j = links[k]
            h = links[k + 1][1]
            a, b, c = flat[[i, j, h]]
            mid = (a + c) * 0.5
            old = np.linalg.norm(b - a) + np.linalg.norm(b - c)
            if old - np.linalg.norm(c - a) < 0.0001:
                continue
            q = np.linspace(0, 2 * math.pi, 25, endpoint=False)
            circle = np.column_stack((np.cos(q), np.sin(q)))
            offsets = np.linspace(0.005, 1, 36)[:, None]
            choices = np.vstack(
                [b, b + offsets * (mid - b), b + step * circle, b + 0.36 * step * circle]
            )
            new = np.linalg.norm(choices - a, axis=1) + np.linalg.norm(choices - c, axis=1)
            for t in [k, k + 1]:
                sub = serves[t]
                covered[sub] -= 1
                mass -= weights[sub[covered[sub] == 0]].sum()
            near = np.array(tree.query_ball_point(mid, old + 1.4), int)
            near = near[covered[near] == 0]
            hits = (
                np.minimum(dist2(choices - a, xy[near] - a), dist2(choices - c, xy[near] - c))
                <= 0.9992
            )
            candidate = mass + hits @ weights[near]
            ok = (candidate >= target - 1e-9) & (np.max(np.abs(choices), axis=1) < 30.475)
            ok[0] = True
            priority = new - 118 * np.maximum(0, candidate - candidate[0])
            priority[~ok] = 1e5
            flat[j] = choices[priority.argmin()]
            for t in [k, k + 1]:
                u, v = links[t]
                sub = serves[t] = gain(flat[u], flat[v])
                mass += weights[sub[covered[sub] == 0]].sum()
                covered[sub] += 1
    used = sorted({i for e in links for i in e})
    ids = {u: i for i, u in enumerate(used)}
    bases = flat[used].tolist()
    links = [(ids[u], ids[v]) for u, v in links]
    return cost(bases, links, len(p), demand), {
        "nodes": bases,
        "links": links,
        "peaks": list(range(len(p))),
    }


def cost(nodes, links, n, demand):
    # Unknown terminal subset. Assess all terminals, with a second estimate
    # giving the denser two thirds of the population peaks more influence.
    pairs = np.array(links)
    lens = np.linalg.norm(np.asarray(nodes)[pairs[:, 0]] - np.asarray(nodes)[pairs[:, 1]], axis=1)
    sparse = csr_matrix((lens, pairs.T), shape=(len(nodes), len(nodes)))
    paths = dijkstra(sparse, directed=False, indices=np.arange(n))[:, :n]
    stretch = paths / (cdist(nodes[:n], nodes[:n]) + np.eye(n))
    dense = n * 2 // 3
    direct = stretch.sum() / (n * (n - 1))
    centre = stretch[:dense, :dense].sum() / (dense * (dense - 1))
    return lens.sum() + 282 * max(0, direct - 1.52 + 0.125 * demand, centre - 1.51 + 0.09 * demand)


def settle(city, network):
    """Trim the chosen layout, including free tips and three-way junctions.

    Move a node only when the new catchment retains as much population.
    Through routes and the total length cannot grow during a move.
    """
    links = network["links"]
    n = len(network["peaks"])
    pos = np.array(network["nodes"])
    people = np.array(city["people"])
    xy, weights = people[:, :2], np.rint(10 * people[:, 2]).astype(np.int64)
    tree = cKDTree(xy)
    groups = [[] for _ in pos]
    cover = np.zeros(len(xy), int)
    used = []
    for k, (i, j) in enumerate(links):
        groups[i].append((k, j))
        groups[j].append((k, i))
        used.append(corridor(xy, pos[i], pos[j]))
        cover[used[-1]] += 1

    def reach(root, options, cells):
        delta = options - root
        offsets = cells - root
        proj = np.clip(
            (delta @ offsets.T) / np.maximum(1e-14, (delta * delta).sum(1)[:, None]), 0, 1
        )
        diff = offsets - proj[:, :, None] * delta[:, None, :]
        return (diff * diff).sum(2) <= 0.9992

    # The backbone precedes the spurs, so the first two neighbours of a junction
    # are always the two through tracks.
    movable = list(range(n, len(pos)))
    rng = random.Random(157)
    angle = np.linspace(0, 2 * math.pi, 36, endpoint=False)
    circle = np.column_stack((np.cos(angle), np.sin(angle)))
    mix = np.linspace(0.01, 1.0, 34)[:, None]
    for step in (0.87, 0.48, 0.26, 0.14, 0.071, 0.033, 0.015, 0.006):
        rng.shuffle(movable)
        for u in movable:
            neighbors = groups[u]
            here = pos[u]
            roots = pos[[j for _, j in neighbors]]
            lengths = np.linalg.norm(roots - here, axis=1)
            if len(roots) == 2 and lengths.sum() - math.dist(*roots) < 0.0001:
                continue
            if len(roots) == 1 and lengths[0] < 0.002:
                continue
            a = roots.mean(0)
            if len(roots) > 2:
                a = np.average(roots, axis=0, weights=1 / np.maximum(0.001, lengths))
            options = np.vstack(
                (here, here + (a - here) * mix, here + circle * step, here + circle * (step * 0.38))
            )
            spans = np.linalg.norm(options[:, None, :] - roots, axis=2)
            eligible = (np.abs(options).max(1) < 30.48) & (spans.min(1) > 0.00025)
            eligible &= spans.sum(1) < lengths.sum() - 1e-7
            if len(roots) > 2:
                eligible &= spans[:, :2].sum(1) <= lengths[:2].sum()
            if not eligible.any():
                continue
            eligible[0] = True
            options, length = options[eligible], spans[eligible].sum(1)
            for k, _ in neighbors:
                cover[used[k]] -= 1
            area = np.array(tree.query_ball_point(here, max(lengths.max(), step) + 1.01), int)
            area = area[cover[area] == 0]
            hit = np.zeros((len(options), len(area)), bool)
            for root in roots:
                hit |= reach(root, options, xy[area])
            people_served = hit @ weights[area]
            length[people_served < people_served[0]] = np.inf
            pos[u] = options[np.argmin(length)]
            for k, j in neighbors:
                used[k] = corridor(xy, pos[u], pos[j])
                cover[used[k]] += 1
    network["nodes"] = pos.tolist()
    return network


def footprint(nodes, links, xy):
    samples = []
    for i, j in links:
        a, b = nodes[i], nodes[j]
        n = max(2, int(math.dist(a, b) / .05) + 1)
        samples.append(np.linspace(a, b, n))
    return cKDTree(np.vstack(samples)).query(xy)[0] <= 1.


def shorten(city, net, ratio=0.):
    """Keep all terminal routes intact. Optimise optional access tracks together."""
    people = np.asarray(city['people'], float)
    points, weights = people[:, :2], np.rint(people[:, 2] * 10).astype(np.int64)
    x = np.asarray(net['nodes'])
    deg = np.bincount(np.ravel(net['links']), minlength=len(x))
    leaves = set(np.flatnonzero(deg == 1)) - set(net['peaks'])
    if not leaves:
        return net
    trunk, old = [], []
    for a, b in net['links']:
        if a in leaves or b in leaves:
            old.append((b, a) if a in leaves else (a, b))
        else:
            trunk.append((a, b))
    covered = footprint(x, trunk, points)
    served = footprint(x, old, points) & ~covered
    goal = math.ceil(weights[served].sum() * (1 - ratio))
    if goal <= 0:
        return net
    xy, pop = points[~covered], weights[~covered]
    roots = sorted({i for link in trunk for i in link})
    if len(roots) < 3 or any(i not in roots for i, _ in old):
        return net
    root_tree = cKDTree(x[roots])
    tree = cKDTree(xy)
    base = sum(math.dist(x[a], x[b]) for a, b in old)
    start, end = x[np.array(trunk)].transpose(1, 0, 2)
    axis = end - start
    den = np.maximum(1e-12, (axis * axis).sum(1))
    midtree = cKDTree((start + end) / 2)
    options = {}

    def propose(f, a, b):
        good = np.max(abs(b), axis=1) <= 30.49
        length = np.linalg.norm(b - a, axis=1)
        good &= (length > 1.e-5) & (length <= 12.)
        delta = b - a
        for i, indices in zip(np.flatnonzero(good), tree.query_ball_point(
                ((a + b) / 2)[good], 1.001 + length[good] / 2, return_sorted=True)):
            ids = np.asarray(indices, int)
            offset = xy[ids] - a[i]
            t = np.clip(offset @ delta[i] / length[i] ** 2, 0., 1.)
            diff = offset - delta[i] * t[:, None]
            hit = tuple(ids[(diff * diff).sum(1) <= .99921])
            if hit and (hit not in options or length[i] < options[hit][0]):
                options[hit] = (length[i], int(f[i]), a[i], b[i])

    def join(tips, stop_short):
        # Project a tip onto all nearby main lines and retain the closest.
        _, k = midtree.query(tips, k=min(12, len(trunk)))
        q = tips[:, None] - start[k]
        t = np.clip((q * axis[k]).sum(2) / den[k], 0., 1.)
        where = start[k] + t[:, :, None] * axis[k]
        ii = np.arange(len(tips))
        jj = ((where - tips[:, None]) ** 2).sum(2).argmin(1)
        a = where[ii, jj]
        b = tips
        if stop_short:
            b = tips + (a - tips) * (.9996 / np.maximum(1.e-8, np.linalg.norm(a - tips, axis=1)))[:, None]
        propose(k[ii, jj], a, b)
        if not stop_short:
            # A slightly longer line can collect additional cells en route.
            d, idx = root_tree.query(tips, k=3)
            keep = (d > np.linalg.norm(a - tips, axis=1)[:, None] + .0001) & (d <= d[:, :1] + 1.)
            idx = np.asarray(roots)[idx[keep]]
            propose(-idx - 1, x[idx], tips[np.where(keep)[0]])

    a, b = np.array(old).T
    propose(-a - 1, x[a], x[b])
    hot = xy[np.argsort(-pop)[:1900]]
    join(hot, True)
    i, j = cKDTree(hot).query_pairs(1.999, output_type='ndarray').T
    half = (hot[i] - hot[j]) / 2
    mid = (hot[i] + hot[j]) / 2
    normal = np.column_stack((-half[:, 1], half[:, 0]))
    step = normal * np.sqrt(.9992 / np.maximum(1e-12, (half * half).sum(1)) - 1)[:, None]
    if len(i):
        join(np.vstack([mid + step, mid - step]), False)

    # Each cell's population counts once, even under overlapping lines.
    keep = [(c, v) for c, v in options.items() if pop[list(c)].sum() > goal / base * .18 * v[0]]
    if not keep:
        return net
    cells, line = zip(*keep)
    rows = np.concatenate(cells)
    ids, row = np.unique(rows, return_inverse=True)
    cost = np.array([v[0] for v in line])
    n, m = len(cost), len(ids)
    if pop[ids].sum() < goal:
        return net
    col = np.repeat(np.arange(n), [len(c) for c in cells])
    matrix = csr_matrix((np.ones(len(rows)), (row, col)), shape=(m, n))
    A = vstack([hstack([matrix, -diags(np.ones(m))]), csr_matrix(np.r_[np.zeros(n), pop[ids]])])
    sol = milp(np.r_[cost, np.zeros(m)], integrality=np.r_[np.ones(n), np.zeros(m)],
               bounds=Bounds(0, 1), constraints=LinearConstraint(A, np.r_[np.zeros(m), goal], np.inf),
               options={'node_limit': 12, 'mip_rel_gap': .002})
    if sol.x is None or sol.fun >= base:
        return net
    # Split each main line at its new junctions, in order along the track.
    nodes = x[roots].tolist()
    ix = {r: k for k, r in enumerate(roots)}
    paths = [[] for _ in trunk]
    links = []
    for k in np.flatnonzero(sol.x[:n] > .5):
        _, f, a, b = line[k]
        if f < 0:
            u = ix[-1 - f]
        else:
            i, j = trunk[f]
            t = (a - start[f]) @ axis[f] / den[f]
            if t < 1.e-7 or t > 1. - 1.e-7:
                u = ix[i if t < .5 else j]
            else:
                u = len(nodes)
                nodes.append(a.tolist())
                paths[f].append((t, u))
        links.append([u, len(nodes)])
        nodes.append(b.tolist())
    for (i, j), path in zip(trunk, paths):
        ids = [ix[i]] + [u for _, u in sorted(path)] + [ix[j]]
        links.extend([a, b] for a, b in zip(ids, ids[1:]))
    new = footprint(np.array(nodes), links, points)
    if weights[new].sum() < weights[covered].sum() + goal:
        return net
    return dict(nodes=nodes, links=links, peaks=[ix[i] for i in net['peaks']])


def rebalance(city, net):
    """Preserve more of the access budget where demand is spread among many cells."""
    people = np.asarray(city['people'], float)
    pop = people[:, 2]
    weights = pop / pop.sum()
    fringe = weights[np.linalg.norm(people[:, :2], axis=1) > 20].sum()
    broad = np.clip((7 - pop.sum() / 1.0e6) / 2.8, 0, 1)
    broad *= np.clip(min(fringe - 0.16, 0.52 - fringe) / 0.14, 0, 1)
    distance, _ = cKDTree(city['peaks']).query(people[:, :2])
    core = np.clip((weights[distance < 1].sum() - 0.23) / 0.06, 0, 1)
    # The densest cells set a high initial coverage target. Avoid very long
    # marginal branches when a few cells already serve much of the city.
    dense = np.sort(weights)[-3 * len(city['peaks']) :].sum()
    packed = np.clip((dense - 0.29) / 0.14, 0, 1)
    return shorten(city, net, 0.028 + max(0.098 * broad, 0.12 * core, 0.28 * packed))


def forks(city, net):
    """Share short approaches and keep all passengers inside the original catchment."""
    from itertools import combinations
    import networkx as nx

    old = np.array(net['nodes'])
    at = np.array(net['peaks'])
    fixed = set(at)
    graph = nx.Graph()
    graph.add_edges_from(net['links'])
    n = len(at)
    extend = {}
    joins = []
    for u in sorted(graph):
        if u not in fixed and graph.degree(u) < 4:
            continue
        options = []
        for a, b in combinations(sorted(graph[u]), 2):
            v, w = old[[a, b]] - old[u]
            dot = v @ w / max(1e-12, math.dist(old[a], old[u]) * math.dist(old[b], old[u]))
            options.append((dot, a, b))
        if options:
            dot, a, b = max(options)
            if dot > -0.4:
                extend[u, a] = extend[u, b] = len(old) + len(joins)
                joins.append(u)
    if not joins:
        return net
    lines = np.array(
        [(extend.get((i, j), i), extend.get((j, i), j)) for i, j in net['links']]
        + [(j, len(old) + i) for i, j in enumerate(joins)]
    )
    pos = np.vstack((old, old[joins]))
    left, right = lines.T

    def lens(x):
        return np.linalg.norm(x[right] - x[left], axis=1)

    # Upper bound on new detours from the original shortest paths.
    g = nx.Graph()
    for k, (i, j) in enumerate(lines):
        g.add_edge(i, j, order=k)
    original = lens(pos)
    matrix = csr_matrix((np.maximum(1e-10, original), lines.T), shape=(len(pos), len(pos)))
    dist, pred = dijkstra(matrix, directed=False, indices=at, return_predecessors=True)
    direct = cdist(pos[at], pos[at]) + np.eye(n)
    loads = np.zeros((2, len(lines)))
    for a in range(n):
        flow = np.zeros((len(pos), 2))
        for j, limit in enumerate((n, n * 2 // 3)):
            if a < limit:
                flow[at[:limit], j] = 1 / (direct[a, :limit] * limit * (limit - 1))
        for u in np.argsort(-dist[a], kind='stable'):
            v = pred[a, u]
            if v >= 0:
                loads[:, g[u][v]['order']] += flow[u]
                flow[v] += flow[u]
    for u in list(nx.dfs_postorder_nodes(g, at[0])):
        if u not in fixed and g.degree(u) <= 1:
            g.remove_node(u)
    risk = np.zeros(len(lines))
    for i, j in nx.bridges(g):
        risk[g[i][j]['order']] = 1
    # Encourage loops on the terminal backbone while limiting new single points of failure.
    extra = 0.45 * risk
    risk = risk - risk @ original / original.sum() - 0.00025
    pressure = np.vstack((loads, risk / original.sum()))
    cap = np.array([0.0009, 0.0009, 0.00025])

    def limits(length):
        return pressure @ (length - original) - cap

    people = np.array(city['people'])
    xy = people[:, :2]
    xy = xy[footprint(old, net['links'], xy)]
    tree = cKDTree(xy)
    free = np.ones(len(pos), bool)
    free[at] = False
    best = original.sum()
    answer = net
    for _ in range(3):
        mid = (pos[left] + pos[right]) / 2
        nearby = tree.query_ball_point(mid, lens(pos) / 2 + 1.2, return_sorted=True)
        ei = np.repeat(np.arange(len(lines)), list(map(len, nearby)))
        ci = np.concatenate(nearby).astype(int)
        a, b, c = left[ei], right[ei], xy[ci]

        def project(x):
            v = x[b] - x[a]
            delta = x[a] - c
            t = np.clip(-(v * delta).sum(1) / np.maximum(1e-16, (v * v).sum(1)), 0, 1)
            return t, delta + t[:, None] * v

        _, delta = project(pos)
        near = np.lexsort((ei, np.linalg.norm(delta, axis=1), ci))
        use = near[np.r_[True, np.diff(ci[near]) != 0]]
        a, b, c = a[use], b[use], c[use]
        x = pos.copy()
        j = np.concatenate((right, left, a, b))

        def objective(vec):
            x[free] = vec.reshape(-1, 2)
            span = x[right] - x[left]
            length = np.sqrt((span * span).sum(1) + 1e-9)
            over = np.maximum(0.0, limits(length))
            slope = 1 + extra + (penalty * over) @ pressure
            unit = span * (slope / length)[:, None]
            t, d = project(x)
            dist = np.sqrt((d * d).sum(1) + 1e-16)
            away = np.maximum(0.0, dist - 0.9995)
            shift = d * (mu * away / dist)[:, None]
            g = np.vstack((unit, -unit, (1 - t[:, None]) * shift, t[:, None] * shift))
            grad = np.column_stack([np.bincount(j, weights=h, minlength=len(x)) for h in g.T])
            return length.sum() + extra @ length + 0.5 * (
                penalty * (over @ over) + mu * (away @ away)
            ), grad[free].ravel()

        for mu, penalty, nit in [
            (32, 1.0e5, 120),
            (400, 3.0e5, 175),
            (40000, 2.0e6, 240),
            (120000, 2.0e7, 180),
        ]:
            res = minimize(
                objective,
                x[free].ravel(),
                method='L-BFGS-B',
                jac=True,
                options=dict(maxiter=nit, ftol=1e-12, maxcor=7),
            )
            x[free] = res.x.reshape(-1, 2)
        # Undo moves along a corridor if any assigned cell loses service.
        for _ in range(4):
            missing = np.linalg.norm(project(x)[1], axis=1) > 1.0
            if not missing.any():
                break
            anchors = np.r_[a[missing], b[missing]]
            x[anchors] = pos[anchors]

        # Restore insignificant new junctions to their original ends.
        ids = np.arange(len(x))
        for k, u in enumerate(joins, len(old)):
            if math.dist(x[u], x[k]) < 1e-4:
                ids[k] = u
        x = x[ids]
        new = lens(x)
        if np.max(abs(x)) > 30.495 or new.sum() >= best or max(limits(new)) > 0.0007:
            break
        used, remap = np.unique(ids, return_inverse=True)
        pairs = remap[lines]
        pairs = pairs[pairs[:, 0] != pairs[:, 1]]
        if not footprint(x[used], pairs, xy).all():
            break
        best = new.sum()
        answer = dict(nodes=x[used].tolist(), links=pairs.tolist(), peaks=remap[at].tolist())
        pos = x
    return answer


def merge_junctions(city, net):
    """Merge switches less than one metre apart if service stays intact."""
    import networkx as nx

    nodes = np.asarray(net['nodes'])
    links = np.asarray(net['links'])
    peaks = set(net['peaks'])
    dist = np.linalg.norm(nodes[links[:, 0]] - nodes[links[:, 1]], axis=1)
    xy = np.asarray(city['people'])[:, :2]
    xy = xy[footprint(nodes, links, xy)]
    for limit in (0.001, 0.00035, 0.0001):
        near = nx.Graph()
        near.add_edges_from(links[dist < limit])
        if not near:
            break
        ids = np.arange(len(nodes))
        x = nodes.copy()
        for group in nx.connected_components(near):
            fixed = peaks.intersection(group)
            if len(fixed) > 1:
                continue
            head = min(fixed or group)
            if not fixed:
                x[head] = nodes[sorted(group)].mean(0)
            ids[list(group)] = head
        keep, remap = np.unique(ids, return_inverse=True)
        edges = remap[links]
        edges = edges[edges[:, 0] != edges[:, 1]]
        if len({tuple(sorted(pair)) for pair in edges}) != len(edges):
            continue
        if footprint(x[keep], edges, xy).all():
            return dict(
                nodes=x[keep].tolist(), links=edges.tolist(), peaks=remap[net['peaks']].tolist()
            )
    return net


def layout(city, net):
    first = merge_junctions(city, forks(city, net))
    return merge_junctions(city, forks(city, first))


def design(city):
    _, chosen = min((route(city, trial) for trial in TRIALS), key=lambda row: row[0])
    net = shorten(city, settle(city, chosen))
    return layout(city, rebalance(city, net))


if __name__ == '__main__':
    with open(sys.argv[1]) as src:
        net = design(json.load(src))
    with open(sys.argv[2], 'w') as dst:
        json.dump(net, dst)
