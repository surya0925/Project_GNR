# %%
import argparse
from pathlib import Path
from collections import defaultdict
from itertools import combinations
import numpy as np
from PIL import Image
import imagehash

# ─────────────────────────────────────────────
# CONFIG  (defaults — all overridable via CLI)
# ─────────────────────────────────────────────
VALID_EXTS          = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
THREE_PART_MSE      = 300.0
SELECTED_OVERLAP_PX = 38


# ─────────────────────────────────────────────
# GRID CANDIDATES
# For any N, returns all (H, W) with H*W == N
# sorted by abs(H-W) ascending (squarest first).
# Both (H, W) and (W, H) are included so e.g.
# 224 → [(14,16), (16,14), (8,28), (28,8), ...]
# ─────────────────────────────────────────────

def get_grid_candidates(N):
    """All (n_rows, n_cols) pairs where n_rows * n_cols == N,
    sorted by abs(n_rows - n_cols) then n_rows ascending."""
    seen, candidates = set(), []
    for h in range(1, N + 1):
        if N % h == 0:
            w = N // h
            if (h, w) not in seen:
                candidates.append((h, w))
                seen.add((h, w))
            if (w, h) not in seen:
                candidates.append((w, h))
                seen.add((w, h))
    candidates.sort(key=lambda x: (abs(x[0] - x[1]), x[0]))
    return candidates


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def list_images(folder):
    return sorted([p for p in folder.iterdir()
                   if p.is_file() and p.suffix.lower() in VALID_EXTS])

def arr_mse(a, b):
    h = min(a.shape[0], b.shape[0])
    w = min(a.shape[1], b.shape[1])
    if h == 0 or w == 0: return float("inf")
    return float(np.mean((a[:h,:w].astype(np.float32) - b[:h,:w].astype(np.float32))**2))

def has_path(start, target, out_map):
    cur, seen = start, set()
    while cur in out_map and cur not in seen:
        if cur == target: return True
        seen.add(cur); cur = out_map[cur]
    return cur == target

def three_part_ok(src_strip, dst_strip, max_mse=THREE_PART_MSE):
    """Split overlapping region into 3 thirds along width; all 3 must be <= max_mse."""
    h = min(src_strip.shape[0], dst_strip.shape[0])
    w = min(src_strip.shape[1], dst_strip.shape[1])
    if h == 0 or w == 0: return False
    s, d = src_strip[:h, :w], dst_strip[:h, :w]
    a, b = w // 3, (2 * w) // 3
    return all(arr_mse(s[:, l:r], d[:, l:r]) <= max_mse
               for l, r in [(0, a), (a, b), (b, w)] if r > l)


# ─────────────────────────────────────────────
# STRIP CACHE
# axis='h': left/right strip columns
# axis='v': top/bottom strip rows
# ─────────────────────────────────────────────

def build_strip_cache(images, axis, strip_size):
    cache = {}
    for idx, im in enumerate(images):
        arr = np.array(im.convert("L"), dtype=np.float32)
        h, w = arr.shape
        if axis == "h":
            q = min(strip_size, w)
            cache[idx] = {"left": arr[:, :q], "right": arr[:, -q:]}
        else:
            q = min(strip_size, h)
            cache[idx] = {"top": arr[:q, :], "bottom": arr[-q:, :]}
    return cache


# ─────────────────────────────────────────────
# HASH RECORDS
# axis='h': label 0=left, 1=right
# axis='v': label 0=top,  1=bottom
# ─────────────────────────────────────────────

def build_hash_records(images, axis, strip_size):
    records = []
    for idx, im in enumerate(images):
        gray = im.convert("L")
        w, h = gray.size
        if axis == "h":
            q = min(strip_size, w)
            strips = [(0, gray.crop((0, 0, q, h))), (1, gray.crop((w-q, 0, w, h)))]
        else:
            q = min(strip_size, h)
            strips = [(0, gray.crop((0, 0, w, q))), (1, gray.crop((0, h-q, w, h)))]
        for label, strip in strips:
            records.append({"strip_idx": len(records), "image_idx": idx,
                            "label": label, "hash": str(imagehash.phash(strip))})
    return records


def choose_strip_size(images, axis, perfect_edges, lo=24, hi=64):
    """Sweep strip size in [lo, hi] and return best size.

    Rule:
    1) If any size gives candidate_edges > perfect_edges, pick the first such size.
    2) Otherwise pick the size with max candidate_edges (tie -> smaller strip size).
    """
    sweep = []
    chosen = None
    for q in range(lo, hi + 1):
        records = build_hash_records(images, axis, strip_size=q)
        cache   = build_strip_cache(images, axis, strip_size=q)
        edges   = build_candidate_edges(records, cache, axis)
        cnt     = len(edges)
        sweep.append((q, cnt))
        if chosen is None and cnt > perfect_edges:
            chosen = q

    if chosen is None:
        chosen = max(sweep, key=lambda x: (x[1], -x[0]))[0]
        reason = "no size exceeded perfect; picked max candidate count"
    else:
        reason = "first size exceeding perfect"

    print(f"  strip-size sweep axis={axis} ({lo}..{hi}):")
    print("    " + ", ".join(f"{q}:{cnt}" for q, cnt in sweep))
    print(f"  chosen strip size={chosen} (perfect target={perfect_edges}; {reason})")
    return chosen


# ─────────────────────────────────────────────
# FLAG INFO
# flag=True  : <=1 hash-matched left neighbour AND <=1 right neighbour
# flag=False : >=2 neighbours on at least one side
# ─────────────────────────────────────────────

def compute_flag_info(records):
    hmap = defaultdict(list)
    for r in records: hmap[r["hash"]].append(r)
    left_nb  = defaultdict(set)
    right_nb = defaultdict(set)
    for recs in hmap.values():
        for i, j in combinations(recs, 2):
            ia, ib = i["image_idx"], j["image_idx"]
            if ia == ib: continue
            la, lb = i["label"], j["label"]
            if la == 0: left_nb[ia].add(ib)
            if la == 1: right_nb[ia].add(ib)
            if lb == 0: left_nb[ib].add(ia)
            if lb == 1: right_nb[ib].add(ia)
    info = {}
    for idx in {r["image_idx"] for r in records}:
        ln, rn = len(left_nb[idx]), len(right_nb[idx])
        info[idx] = {"left_nb": ln, "right_nb": rn, "flag": (ln <= 1 and rn <= 1)}
    return info


# ─────────────────────────────────────────────
# CANDIDATE EDGES  (hash-matched, directed, MSE-scored)
# H: right(src) matches left(dst)   -> src->dst
# V: bottom(src) matches top(dst)   -> src->dst
# ─────────────────────────────────────────────

def build_candidate_edges(records, cache, axis, hash_threshold=8):
    """
    Match strips by phash Hamming distance <= hash_threshold instead of
    exact equality. Exact equality misses true edges when strip phashes
    differ by a few bits (compression artifacts, 38px slivers, etc.).
    """
    n = len(records)
    matched = set()
    hashes = [imagehash.hex_to_hash(r["hash"]) for r in records]

    for i in range(n):
        for j in range(i + 1, n):
            if records[i]["image_idx"] == records[j]["image_idx"]:
                continue
            if hashes[i] - hashes[j] <= hash_threshold:
                matched.add((i, j))

    best = defaultdict(lambda: float("inf"))
    for i, j in matched:
        ra, rb = records[i], records[j]
        ia, ib = ra["image_idx"], rb["image_idx"]
        la, lb = ra["label"],     rb["label"]
        if axis == "h":
            if   la == 1 and lb == 0: src, dst = ia, ib
            elif la == 0 and lb == 1: src, dst = ib, ia
            else: continue
            score = arr_mse(cache[src]["right"], cache[dst]["left"])
        else:
            if   la == 1 and lb == 0: src, dst = ia, ib
            elif la == 0 and lb == 1: src, dst = ib, ia
            else: continue
            score = arr_mse(cache[src]["bottom"], cache[dst]["top"])
        key = (src, dst)
        if score < best[key]: best[key] = score

    edges = [{"src": s, "dst": d, "mse": v} for (s, d), v in best.items()]
    edges.sort(key=lambda e: e["mse"])
    return edges


# ─────────────────────────────────────────────
# STEP 1: BUILD GRAPH as DAG
# Apply ONLY flag=1 (unambiguous) edges.
# Each node gets <=1 left neighbour AND <=1 right neighbour.
# Cycles forbidden. This is the trusted skeleton.
# ─────────────────────────────────────────────

def build_dag(nodes, edges, flag_info):
    out_map, in_map = {}, {}
    for e in edges:
        src, dst = e["src"], e["dst"]
        if not (flag_info.get(src, {}).get("flag") and
                flag_info.get(dst, {}).get("flag")):
            continue
        if src in out_map or dst in in_map: continue
        if src == dst or has_path(dst, src, out_map): continue
        out_map[src] = dst
        in_map[dst]  = src
    return out_map, in_map


# ─────────────────────────────────────────────
# STEP 2: EXTRACT PARTIAL CHAINS from the DAG
# ─────────────────────────────────────────────

def extract_partial_chains(nodes, out_map, in_map):
    chains, visited = [], set()
    for s in sorted(n for n in nodes if n not in in_map):
        chain = [s]; visited.add(s); cur = s
        while cur in out_map:
            nxt = out_map[cur]
            if nxt in visited: break
            chain.append(nxt); visited.add(nxt); cur = nxt
        chains.append(chain)
    for n in sorted(nodes):
        if n not in visited: chains.append([n])
    return chains


# ─────────────────────────────────────────────
# STEP 3: EXHAUSTIVE CHAIN JOINING
#
# Joins partial chains into a single chain of exactly `target` length.
# Both flag=0 and flag=1 edges are considered as join candidates.
# Every join boundary is verified with three_part_ok.
# ─────────────────────────────────────────────

def join_partial_chains(partial_chains, all_edges, strip_cache, flag_info,
                        target, axis="h"):
    """
    Join partial chains into one chain of exactly `target` images.

    axis='h': boundary check uses right/left strips (horizontal join)
    axis='v': boundary check uses bottom/top strips (vertical join)

    Tries all edge candidates between chain tails and heads (not already
    in the DAG). Accepts the first ordering that:
      - reaches total length == target
      - passes three_part_ok on every join boundary
      - passes three_part_ok on left/center/right structural check

    Raises RuntimeError if no valid ordering found.
    """
    node_to_chain = {}
    for ci, chain in enumerate(partial_chains):
        for n in chain:
            node_to_chain[n] = ci

    dag_used = set()
    for chain in partial_chains:
        for k in range(len(chain) - 1):
            dag_used.add((chain[k], chain[k + 1]))

    # Build join-edge map: tail_node -> [(head_node, mse), ...]
    # A join edge connects the TAIL of one chain to the HEAD of another.
    # We allow ALL edges (flag=0 and flag=1) that aren't already in the DAG.
    join_edges = defaultdict(list)
    for e in all_edges:
        src, dst = e["src"], e["dst"]
        if (src, dst) in dag_used:
            continue
        ci_src = node_to_chain.get(src)
        ci_dst = node_to_chain.get(dst)
        if ci_src is None or ci_dst is None or ci_src == ci_dst:
            continue
        if partial_chains[ci_src][-1] != src:   # src must be chain tail
            continue
        if partial_chains[ci_dst][0] != dst:     # dst must be chain head
            continue
        join_edges[src].append((dst, e["mse"]))

    for src in join_edges:
        join_edges[src].sort(key=lambda x: x[1])

    def boundary_ok(left_chain, right_chain):
        if axis == "h":
            return three_part_ok(strip_cache[left_chain[-1]]["right"],
                                 strip_cache[right_chain[0]]["left"])
        else:
            return three_part_ok(strip_cache[left_chain[-1]]["bottom"],
                                 strip_cache[right_chain[0]]["top"])

    def structural_ok(full_chain):
        n = len(full_chain)
        if n < 3: return True
        a, b = n // 3, (2 * n) // 3
        for src, dst in [(full_chain[a - 1], full_chain[a]),
                         (full_chain[b - 1], full_chain[b])]:
            if axis == "h":
                if not three_part_ok(strip_cache[src]["right"],
                                     strip_cache[dst]["left"]):
                    return False
            else:
                if not three_part_ok(strip_cache[src]["bottom"],
                                     strip_cache[dst]["top"]):
                    return False
        return True

    def dfs(current_nodes, used_chains):
        if len(current_nodes) == target:
            return current_nodes if structural_ok(current_nodes) else None
        if len(current_nodes) > target:
            return None
        tail = current_nodes[-1]
        for head, _ in join_edges.get(tail, []):
            ci_next = node_to_chain[head]
            if ci_next in used_chains: continue
            next_chain = partial_chains[ci_next]
            if len(current_nodes) + len(next_chain) > target: continue
            if not boundary_ok(current_nodes, next_chain): continue
            result = dfs(current_nodes + next_chain, used_chains | {ci_next})
            if result is not None: return result
        return None

    for ci, chain in enumerate(partial_chains):
        result = dfs(list(chain), {ci})
        if result is not None:
            return result

    raise RuntimeError(
        f"Could not join partial chains into a full chain of length {target}. "
        "Check grid dimensions, input patches, and THREE_PART_MSE threshold."
    )


# ─────────────────────────────────────────────
# BUILD ALL ROWS
# ─────────────────────────────────────────────

def _recompute_flag_info(h_records, remaining):
    active_records = [r for r in h_records if r["image_idx"] in remaining]
    hmap = defaultdict(list)
    for r in active_records: hmap[r["hash"]].append(r)

    left_nb  = defaultdict(set)
    right_nb = defaultdict(set)
    for recs in hmap.values():
        for i, j in combinations(recs, 2):
            ia, ib = i["image_idx"], j["image_idx"]
            if ia == ib: continue
            la, lb = i["label"], j["label"]
            if la == 0: left_nb[ia].add(ib)
            if la == 1: right_nb[ia].add(ib)
            if lb == 0: left_nb[ib].add(ia)
            if lb == 1: right_nb[ib].add(ia)

    info = {}
    for idx in remaining:
        ln = len(left_nb[idx])
        rn = len(right_nb[idx])
        info[idx] = {"left_nb": ln, "right_nb": rn, "flag": (ln <= 1 and rn <= 1)}
    return info


def build_all_rows(all_nodes, h_edges, h_cache, h_flag_info, h_records,
                   n_cols):
    """
    Partition all_nodes into rows of exactly n_cols images each.

    Parameters
    ----------
    all_nodes   : list of all image indices
    h_edges     : candidate horizontal edges (sorted by MSE)
    h_cache     : strip cache for horizontal axis
    h_flag_info : flag info for all nodes
    h_records   : hash records for all images (used to recompute local flags)
    n_cols      : number of images per row (= ROW_LEN)
    """
    remaining = set(all_nodes)
    rows = []

    while len(remaining) >= n_cols:
        nodes = sorted(remaining)
        relevant_edges = [e for e in h_edges
                          if e["src"] in remaining and e["dst"] in remaining]

        # Recompute flag_info restricted to remaining nodes so that nodes
        # that were ambiguous globally may now be flagged unambiguous.
        local_flag_info = _recompute_flag_info(h_records, remaining)

        out_map, in_map = build_dag(nodes, relevant_edges, local_flag_info)
        partial_chains  = extract_partial_chains(nodes, out_map, in_map)

        print(f"  remaining={len(remaining)}  partial_chains={len(partial_chains)}  "
              f"sizes={sorted(len(c) for c in partial_chains)}")

        # Fast path: a complete chain already exists
        complete = [c for c in partial_chains if len(c) == n_cols]
        if complete:
            row = complete[0]
            rows.append(row)
            for idx in row: remaining.discard(idx)
            continue

        # Try exhaustive join (axis='h', boundary = right→left strips)
        try:
            row = join_partial_chains(partial_chains, relevant_edges,
                                      h_cache, local_flag_info,
                                      target=n_cols, axis="h")
            rows.append(row)
            for idx in row: remaining.discard(idx)
        except RuntimeError as exc:
            print(f"  WARNING: could not complete a row — {exc}")
            largest = max(partial_chains, key=len)
            print(f"  Dropping best-effort partial chain of size {len(largest)}: {largest}")
            rows.append(largest)
            for idx in largest: remaining.discard(idx)

    if remaining:
        print(f"  WARNING: {len(remaining)} orphan nodes: {sorted(remaining)}")

    return rows


# ─────────────────────────────────────────────
# VERTICAL ORDERING
# ─────────────────────────────────────────────

def order_rows_vertically(row_images, v_records, v_cache, v_flag_info, v_edges):
    n_rows  = len(row_images)
    v_nodes = list(range(n_rows))

    out_map, in_map = build_dag(v_nodes, v_edges, v_flag_info)
    v_partial = extract_partial_chains(v_nodes, out_map, in_map)
    print(f"  vertical partial chains: {len(v_partial)}  "
          f"sizes={sorted(len(c) for c in v_partial)}")

    if len(v_partial) == 1 and len(v_partial[0]) == n_rows:
        return v_partial[0]

    flat = join_partial_chains(v_partial, v_edges, v_cache, v_flag_info,
                               target=n_rows, axis="v")
    return flat


def verify_vertical_alignment(v_chain, v_cache, v_records):
    hash_by_img = {}
    for r in v_records:
        idx = r["image_idx"]
        if idx not in hash_by_img: hash_by_img[idx] = {}
        hash_by_img[idx]["top" if r["label"] == 0 else "bottom"] = r["hash"]

    failures = []
    for i in range(len(v_chain) - 1):
        a, b = v_chain[i], v_chain[i + 1]
        h_a = hash_by_img.get(a, {}).get("bottom")
        h_b = hash_by_img.get(b, {}).get("top")
        hash_match = (h_a is not None and h_a == h_b)
        pixel_ok   = three_part_ok(v_cache[a]["bottom"], v_cache[b]["top"])
        if not hash_match or not pixel_ok:
            failures.append(f"  row {i}->{i+1}: hash_match={hash_match} pixel_ok={pixel_ok}")
    if failures:
        raise ValueError("Vertical alignment failures:\n" + "\n".join(failures))
    print(f"  All {len(v_chain) - 1} vertical transitions verified OK.")


# ─────────────────────────────────────────────
# STITCH
# ─────────────────────────────────────────────

def stitch_h(images, overlap_px=SELECTED_OVERLAP_PX):
    min_h = min(im.height for im in images)
    parts = []
    for i, im in enumerate(images):
        if im.height != min_h:
            nw = max(1, int(round(im.width * (min_h / im.height))))
            im = im.resize((nw, min_h), Image.Resampling.LANCZOS)
        im = im.convert("RGB")
        if i == 0:
            parts.append(im)
        else:
            ov = max(1, min(parts[-1].width - 1, im.width - 1, overlap_px))
            parts.append(im.crop((ov, 0, im.width, im.height)))
    canvas = Image.new("RGB", (sum(p.width for p in parts), min_h))
    x = 0
    for p in parts: canvas.paste(p, (x, 0)); x += p.width
    return canvas


def stitch_v(images, overlap_px=SELECTED_OVERLAP_PX):
    min_w = min(im.width for im in images)
    parts = []
    for i, im in enumerate(images):
        if im.width != min_w:
            nh = max(1, int(round(im.height * (min_w / im.width))))
            im = im.resize((min_w, nh), Image.Resampling.LANCZOS)
        im = im.convert("RGB")
        if i == 0:
            parts.append(im)
        else:
            ov = max(1, min(parts[-1].height - 1, im.height - 1, overlap_px))
            parts.append(im.crop((0, ov, im.width, im.height)))
    canvas = Image.new("RGB", (min_w, sum(p.height for p in parts)))
    y = 0
    for p in parts: canvas.paste(p, (0, y)); y += p.height
    return canvas


# ─────────────────────────────────────────────
# PIPELINE FOR ONE (n_rows, n_cols) CANDIDATE
# Returns the final stitched PIL Image.
# Raises on any failure so the caller can try the next candidate.
# ─────────────────────────────────────────────

def run_pipeline(images, image_paths, n_rows, n_cols):
    """
    Attempt a full stitch with the given grid dimensions.

    PERFECT_EDGES = n_rows * (n_cols - 1)
      → each of the n_rows rows contributes (n_cols - 1) horizontal edges.

    Raises RuntimeError / ValueError on failure.
    """
    N              = n_rows * n_cols
    PERFECT_EDGES  = n_rows * (n_cols - 1)   # correct for any H×W grid
    all_nodes      = list(range(N))

    print(f"\n{'═'*56}")
    print(f"  Grid: {n_rows} rows × {n_cols} cols  "
          f"N={N}  PERFECT_EDGES={PERFECT_EDGES}")
    print(f"{'═'*56}")

    # ── HORIZONTAL PASS ──────────────────────────────────
    print("\n── Horizontal pass ──")
    h_strip_q   = choose_strip_size(images, "h",
                                    perfect_edges=PERFECT_EDGES, lo=24, hi=64)
    h_records   = build_hash_records(images, "h", strip_size=h_strip_q)
    h_cache     = build_strip_cache(images,  "h", strip_size=h_strip_q)
    h_flag_info = compute_flag_info(h_records)
    h_edges     = build_candidate_edges(h_records, h_cache, "h")

    n_flag  = sum(1 for v in h_flag_info.values() if     v["flag"])
    n_ambig = sum(1 for v in h_flag_info.values() if not v["flag"])
    print(f"  candidate edges={len(h_edges)}  (perfect={PERFECT_EDGES})")
    print(f"  unambiguous(flag=1)={n_flag}  ambiguous(flag=0)={n_ambig}")

    # Pass h_records explicitly — no global reference
    h_rows = build_all_rows(all_nodes, h_edges, h_cache, h_flag_info,
                            h_records, n_cols=n_cols)

    bad = [r for r in h_rows if len(r) != n_cols]
    if bad:
        raise RuntimeError(
            f"{len(bad)} row(s) with wrong length (expected {n_cols}): "
            f"{[len(r) for r in bad]}"
        )
    if len(h_rows) != n_rows:
        raise RuntimeError(
            f"Expected {n_rows} rows but got {len(h_rows)}."
        )
    print(f"\n  {len(h_rows)} rows of length {n_cols} ✓")
    for i, row in enumerate(h_rows):
        print(f"    row[{i:02d}]: {' -> '.join(image_paths[idx].name for idx in row)}")

    # Stitch each row horizontally
    row_images = [stitch_h([images[idx] for idx in row], overlap_px=h_strip_q)
                  for row in h_rows]

    # ── VERTICAL PASS ────────────────────────────────────
    print("\n── Vertical pass ──")
    v_perfect_edges = n_rows * (n_rows - 1)
    v_strip_q   = choose_strip_size(row_images, "v",
                                    perfect_edges=v_perfect_edges, lo=24, hi=64)
    v_records   = build_hash_records(row_images, "v", strip_size=v_strip_q)
    v_cache     = build_strip_cache(row_images,  "v", strip_size=v_strip_q)
    v_flag_info = compute_flag_info(v_records)
    v_edges     = build_candidate_edges(v_records, v_cache, "v")
    print(f"  candidate edges={len(v_edges)}  (perfect={v_perfect_edges})")

    flat_v = order_rows_vertically(row_images, v_records, v_cache,
                                   v_flag_info, v_edges)
    print(f"  vertical order: {flat_v}")

    # Hard correctness gate
    print("  Verifying vertical alignment (hash + 3-part pixel) ...")
    verify_vertical_alignment(flat_v, v_cache, v_records)

    # ── FINAL STITCH ─────────────────────────────────────
    print("\n── Final stitch ──")
    final_img = stitch_v([row_images[idx] for idx in flat_v],
                         overlap_px=v_strip_q)
    return final_img


# ═════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="Stitch image patches into a single image. "
                    "Grid dimensions are auto-detected from the image count.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "input_dir",
        type=Path,
        help="Folder containing the patch images.",
    )
    p.add_argument(
        "-o", "--output",
        type=Path,
        default=None,
        help="Output file path. Defaults to <input_dir>/final_stitched.png.",
    )
    p.add_argument(
        "--grid",
        type=str,
        default=None,
        metavar="HxW",
        help="Force a specific grid, e.g. --grid 14x16. "
             "Skips auto-detection and tries only this layout.",
    )
    p.add_argument(
        "--mse",
        type=float,
        default=THREE_PART_MSE,
        metavar="FLOAT",
        help="3-part MSE threshold for join validation.",
    )
    p.add_argument(
        "--overlap",
        type=int,
        default=SELECTED_OVERLAP_PX,
        metavar="PX",
        help="Overlap pixels to trim when stitching.",
    )
    return p.parse_args()


def main():
    global THREE_PART_MSE, SELECTED_OVERLAP_PX   # allow CLI overrides

    args = parse_args()

    patch_dir   = args.input_dir.resolve()
    output_path = (args.output or patch_dir / "final_stitched.png").resolve()
    THREE_PART_MSE      = args.mse
    SELECTED_OVERLAP_PX = args.overlap

    if not patch_dir.is_dir():
        raise NotADirectoryError(f"Input folder not found: {patch_dir}")

    image_paths = list_images(patch_dir)
    N           = len(image_paths)
    if N == 0:
        raise FileNotFoundError(f"No images found in {patch_dir}")

    images = [Image.open(p) for p in image_paths]

    # ── Grid candidate list ──────────────────────────────
    if args.grid:
        try:
            h_str, w_str = args.grid.lower().split("x")
            forced = [(int(h_str), int(w_str))]
        except ValueError:
            raise ValueError(f"--grid must be HxW, e.g. 14x16. Got: {args.grid!r}")
        if forced[0][0] * forced[0][1] != N:
            raise ValueError(
                f"--grid {args.grid} → {forced[0][0]}×{forced[0][1]} = "
                f"{forced[0][0]*forced[0][1]} images, but found {N}."
            )
        candidates = forced
        print(f"Images found: {N}  (forced grid: {forced[0][0]}×{forced[0][1]})")
    else:
        candidates = get_grid_candidates(N)
        print(f"Images found: {N}")
        print(f"Grid candidates (sorted by squareness): {candidates}")

    # ── Try candidates in order ──────────────────────────
    last_error = None
    for n_rows, n_cols in candidates:
        try:
            final_img = run_pipeline(images, image_paths, n_rows, n_cols)
            final_img.save(output_path)
            print(f"\n✓ Saved → {output_path}   "
                  f"grid={n_rows}×{n_cols}   size={final_img.size}")
            return
        except Exception as exc:
            last_error = exc
            print(f"\n  ✗ {n_rows}×{n_cols} failed: {exc}")
            print("  → trying next candidate …\n")

    raise RuntimeError(
        f"All {len(candidates)} grid candidate(s) failed. "
        f"Last error: {last_error}"
    )


if __name__ == "__main__":
    main()