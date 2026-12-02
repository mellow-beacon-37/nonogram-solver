// Nonogram solver — make.fun entry for nonogram-solver-01-run-20261202.
//
// Reads every puzzle.txt under MAKEFUN_INPUT_DIR (recursively, any depth),
// solves each one, and writes solution.txt to the mirrored path under
// MAKEFUN_OUTPUT_DIR. Exits 0 on success; any other exit code fails the run.
//
// Solver: exact DP line solver to a fixed point, then deterministic
// backtracking search over line placements (most constrained line first).
// No clock, no randomness, no network — fully deterministic.
//
// Usage: node main.ts   (node22+, erasable TypeScript, stdlib only)
//   env: MAKEFUN_INPUT_DIR (default /input)
//        MAKEFUN_OUTPUT_DIR (default /output)

import * as fs from "node:fs";
import * as path from "node:path";

// ---------------------------------------------------------------------------
// Line solver (exact, dynamic programming).
//
// A line has length n, clue blocks b[0..m-1], and known cells:
//   -1 unknown, 0 empty, 1 filled.
// pref[i][j]: blocks 0..i-1 fit inside the first j cells, with every cell
//   in [0,j) not covered by a block being empty.
// suff[i][j]: blocks i..m-1 fit inside cells [j,n), with every cell in
//   [j,n) not covered by a block being empty.
//
// A cell can be filled iff some block can cover it in a placement
// consistent with the prefix before it and the suffix after it; it can be
// empty iff some split of the blocks around it is consistent. A cell
// forced in exactly one direction is written to `forced` (-1 stays
// unknown). Returns false when no placement is consistent at all.
// ---------------------------------------------------------------------------

export function lineForced(
  clue: number[],
  known: Int8Array,
  forced: Int8Array,
  scratch?: { pref: Uint8Array; suff: Uint8Array },
): boolean {
  const n = known.length;
  const m = clue.length;
  const W = n + 1;
  const need = (m + 1) * W;
  const pref =
    scratch && scratch.pref.length >= need ? scratch.pref : new Uint8Array(need);
  const suff =
    scratch && scratch.suff.length >= need ? scratch.suff : new Uint8Array(need);
  pref.fill(0, 0, need);
  suff.fill(0, 0, need);

  // pref[0][j]: no filled cell in [0, j).
  pref[0] = 1;
  for (let j = 1; j <= n; j++) {
    pref[j] = known[j - 1] !== 1 && pref[j - 1] ? 1 : 0;
  }
  for (let i = 1; i <= m; i++) {
    const b = clue[i - 1];
    const row = i * W;
    const prev = (i - 1) * W;
    pref[row] = 0;
    for (let j = 1; j <= n; j++) {
      let ok = 0;
      // Cell j-1 empty: blocks fit in the first j-1 cells.
      if (known[j - 1] !== 1 && pref[row + j - 1]) {
        ok = 1;
      } else if (j >= b) {
        // Block i-1 ends exactly at j-1: it occupies [s, j-1].
        const s = j - b;
        let good = 1;
        for (let k = s; k < j; k++) {
          if (known[k] === 0) {
            good = 0;
            break;
          }
        }
        if (good) {
          if (s === 0) {
            if (pref[prev]) ok = 1;
          } else if (known[s - 1] !== 1 && pref[prev + s - 1]) {
            ok = 1;
          }
        }
      }
      pref[row + j] = ok;
    }
  }

  // suff[m][j]: no filled cell in [j, n).
  suff[m * W + n] = 1;
  for (let j = n - 1; j >= 0; j--) {
    suff[m * W + j] = known[j] !== 1 && suff[m * W + j + 1] ? 1 : 0;
  }
  for (let i = m - 1; i >= 0; i--) {
    const b = clue[i];
    const row = i * W;
    const next = (i + 1) * W;
    suff[row + n] = 0;
    for (let j = n - 1; j >= 0; j--) {
      let ok = 0;
      // Cell j empty: blocks fit in [j+1, n).
      if (known[j] !== 1 && suff[row + j + 1]) {
        ok = 1;
      } else if (j + b <= n) {
        // Block i starts exactly at j: it occupies [j, j+b-1].
        let good = 1;
        for (let k = j; k < j + b; k++) {
          if (known[k] === 0) {
            good = 0;
            break;
          }
        }
        if (good) {
          const e = j + b;
          if (e === n) {
            if (suff[next + n]) ok = 1;
          } else if (known[e] !== 1 && suff[next + e + 1]) {
            ok = 1;
          }
        }
      }
      suff[row + j] = ok;
    }
  }

  if (!pref[m * W + n]) return false;

  for (let c = 0; c < n; c++) {
    let canEmpty = 0;
    let canFill = 0;
    if (known[c] !== 1) {
      for (let i = 0; i <= m; i++) {
        if (pref[i * W + c] && suff[i * W + c + 1]) {
          canEmpty = 1;
          break;
        }
      }
    }
    if (known[c] !== 0) {
      outer: for (let i = 0; i < m; i++) {
        const b = clue[i];
        const sMin = Math.max(0, c - b + 1);
        const sMax = Math.min(c, n - b);
        for (let s = sMin; s <= sMax; s++) {
          let good = 1;
          for (let k = s; k < s + b; k++) {
            if (known[k] === 0) {
              good = 0;
              break;
            }
          }
          if (!good) continue;
          const leftOk =
            s === 0 ? !!pref[i * W] : known[s - 1] !== 1 && !!pref[i * W + s - 1];
          if (!leftOk) continue;
          const e = s + b;
          const rightOk =
            e === n
              ? !!suff[(i + 1) * W + n]
              : known[e] !== 1 && !!suff[(i + 1) * W + e + 1];
          if (rightOk) {
            canFill = 1;
            break outer;
          }
        }
      }
    }
    if (!canFill && !canEmpty) return false;
    forced[c] = canFill && !canEmpty ? 1 : !canFill && canEmpty ? 0 : -1;
  }
  return true;
}

// Count placements of a line consistent with `known`, capped at cap+1
// (returns cap+1 when there are more than cap). Same DP as lineForced
// but counting instead of testing existence.
export function countPlacements(
  clue: number[],
  known: Int8Array,
  cap: number,
  scratch?: Float64Array,
): number {
  const n = known.length;
  const m = clue.length;
  const W = n + 1;
  const need = (m + 1) * W;
  const cnt =
    scratch && scratch.length >= need ? scratch : new Float64Array(need);
  cnt.fill(0, 0, need);
  cnt[0] = 1;
  for (let j = 1; j <= n; j++) {
    cnt[j] = known[j - 1] !== 1 ? cnt[j - 1] : 0;
  }
  for (let i = 1; i <= m; i++) {
    const b = clue[i - 1];
    const row = i * W;
    const prev = (i - 1) * W;
    cnt[row] = 0;
    for (let j = 1; j <= n; j++) {
      let v = known[j - 1] !== 1 ? cnt[row + j - 1] : 0;
      if (j >= b) {
        const s = j - b;
        let good = 1;
        for (let k = s; k < j; k++) {
          if (known[k] === 0) {
            good = 0;
            break;
          }
        }
        if (good) {
          const add =
            s === 0 ? cnt[prev] : known[s - 1] !== 1 ? cnt[prev + s - 1] : 0;
          v += add;
          if (v > cap) v = cap + 1;
        }
      }
      cnt[row + j] = v;
    }
  }
  return cnt[m * W + n];
}

// Enumerate every placement of `clue` consistent with `known`, calling
// `cb` with a fresh Int8Array (0 empty / 1 filled) per placement. Stops
// early when `cb` returns false. Returns false when stopped early.
//
// Guided by the same pref/suff DP as lineForced: a start position for a
// block is only tried when the suffix DP certifies that the remaining
// blocks can still be placed after it, so every explored prefix extends
// to a full placement (no dead-prefix blow-up). `scratch` may supply
// reusable pref/suff buffers.
export function enumeratePlacements(
  clue: number[],
  known: Int8Array,
  cb: (placement: Int8Array) => boolean,
  scratch?: { pref: Uint8Array; suff: Uint8Array },
): boolean {
  const n = known.length;
  const m = clue.length;
  const W = n + 1;
  const need = (m + 1) * W;
  const pref =
    scratch && scratch.pref.length >= need ? scratch.pref : new Uint8Array(need);
  const suff =
    scratch && scratch.suff.length >= need ? scratch.suff : new Uint8Array(need);
  pref.fill(0, 0, need);
  suff.fill(0, 0, need);
  // Same DP as lineForced (see there for the invariants).
  pref[0] = 1;
  for (let j = 1; j <= n; j++) {
    pref[j] = known[j - 1] !== 1 && pref[j - 1] ? 1 : 0;
  }
  for (let i = 1; i <= m; i++) {
    const b = clue[i - 1];
    const row = i * W;
    const prev = (i - 1) * W;
    pref[row] = 0;
    for (let j = 1; j <= n; j++) {
      let ok = 0;
      if (known[j - 1] !== 1 && pref[row + j - 1]) {
        ok = 1;
      } else if (j >= b) {
        const s = j - b;
        let good = 1;
        for (let k = s; k < j; k++) {
          if (known[k] === 0) {
            good = 0;
            break;
          }
        }
        if (good) {
          if (s === 0) {
            if (pref[prev]) ok = 1;
          } else if (known[s - 1] !== 1 && pref[prev + s - 1]) {
            ok = 1;
          }
        }
      }
      pref[row + j] = ok;
    }
  }
  suff[m * W + n] = 1;
  for (let j = n - 1; j >= 0; j--) {
    suff[m * W + j] = known[j] !== 1 && suff[m * W + j + 1] ? 1 : 0;
  }
  for (let i = m - 1; i >= 0; i--) {
    const b = clue[i];
    const row = i * W;
    const next = (i + 1) * W;
    suff[row + n] = 0;
    for (let j = n - 1; j >= 0; j--) {
      let ok = 0;
      if (known[j] !== 1 && suff[row + j + 1]) {
        ok = 1;
      } else if (j + b <= n) {
        let good = 1;
        for (let k = j; k < j + b; k++) {
          if (known[k] === 0) {
            good = 0;
            break;
          }
        }
        if (good) {
          const e = j + b;
          if (e === n) {
            if (suff[next + n]) ok = 1;
          } else if (known[e] !== 1 && suff[next + e + 1]) {
            ok = 1;
          }
        }
      }
      suff[row + j] = ok;
    }
  }
  if (!pref[m * W + n]) return true; // no placement at all

  // Prefix sums: emptyPref[k] = known-empty cells in [0, k);
  // filledPref[k] = known-filled cells in [0, k).
  const emptyPref = new Int32Array(n + 1);
  const filledPref = new Int32Array(n + 1);
  for (let k = 0; k < n; k++) {
    emptyPref[k + 1] = emptyPref[k] + (known[k] === 0 ? 1 : 0);
    filledPref[k + 1] = filledPref[k] + (known[k] === 1 ? 1 : 0);
  }
  const suffixLen = new Array<number>(m + 1).fill(0);
  for (let i = m - 1; i >= 0; i--) {
    suffixLen[i] = suffixLen[i + 1] + clue[i] + (i + 1 < m ? 1 : 0);
  }
  const out = new Int8Array(n);

  function rec(i: number, minStart: number, gapStart: number): boolean {
    if (i === m) {
      // Tail [gapStart, n) must hold no known-filled cell.
      if (filledPref[n] - filledPref[gapStart] > 0) return true;
      return cb(out.slice());
    }
    const b = clue[i];
    const maxStart = n - suffixLen[i];
    for (let s = minStart; s <= maxStart; s++) {
      // Gap cells [gapStart, s-1] must hold no known-filled cell.
      if (filledPref[s] - filledPref[gapStart] > 0) break;
      // Block cells [s, s+b-1] must hold no known-empty cell.
      if (emptyPref[s + b] - emptyPref[s] > 0) continue;
      // Suffix must still be placeable after this block.
      const e = s + b;
      let suffixOk = 0;
      if (e === n) {
        suffixOk = suff[(i + 1) * W + n];
      } else if (known[e] !== 1) {
        suffixOk = suff[(i + 1) * W + e + 1];
      }
      if (!suffixOk) continue;
      for (let k = s; k < s + b; k++) out[k] = 1;
      if (!rec(i + 1, s + b + 1, s + b)) return false;
      for (let k = s; k < s + b; k++) out[k] = 0;
    }
    return true;
  }

  return rec(0, 0, 0);
}

// Minimum-cost placement of a line: the placement of `clue` closest (in
// Hamming distance) to the current `line` values (0/1, no unknowns), and
// its cost (number of differing cells). Writes the placement into `out`
// (0/1 per cell) and returns the cost. Min-plus DP, same structure as the
// pref DP in lineForced but minimising flips instead of testing existence.
// `scratch` may supply reusable buffers: f (Int32Array, (m+1)*(n+1)),
// choice (Uint8Array, (m+1)*(n+1): 0 = cell left empty, 1 = block ends
// here), both indexed [i][j] with row stride n+1.
export function lineMinCost(
  clue: number[],
  line: Int8Array,
  out: Int8Array,
  scratch?: {
    f: Int32Array;
    choice: Uint8Array;
    filledPref?: Int32Array;
    emptyPref?: Int32Array;
  },
): number {
  const n = line.length;
  const m = clue.length;
  const W = n + 1;
  const need = (m + 1) * W;
  const INF = 1e9;
  const f = scratch && scratch.f.length >= need ? scratch.f : new Int32Array(need);
  const choice =
    scratch && scratch.choice.length >= need ? scratch.choice : new Uint8Array(need);
  // Prefix sums of filled cells (cost of leaving a cell empty is 1 if filled).
  const filledPref =
    scratch && scratch.filledPref && scratch.filledPref.length >= n + 1
      ? scratch.filledPref
      : new Int32Array(n + 1);
  const emptyPref =
    scratch && scratch.emptyPref && scratch.emptyPref.length >= n + 1
      ? scratch.emptyPref
      : new Int32Array(n + 1);
  for (let k = 0; k < n; k++) {
    filledPref[k + 1] = filledPref[k] + (line[k] === 1 ? 1 : 0);
    emptyPref[k + 1] = emptyPref[k] + (line[k] === 0 ? 1 : 0);
  }
  // f[0][j] = flips to leave the first j cells empty.
  for (let j = 0; j <= n; j++) f[j] = filledPref[j];
  for (let i = 1; i <= m; i++) {
    const b = clue[i - 1];
    const row = i * W;
    const prev = (i - 1) * W;
    f[row] = INF;
    for (let j = 1; j <= n; j++) {
      // Cell j-1 left empty.
      let best = f[row + j - 1] + (line[j - 1] === 1 ? 1 : 0);
      let ch = 0;
      if (j >= b) {
        // Block i-1 ends at j-1: occupies [s, j-1].
        const s = j - b;
        const blockCost = emptyPref[j] - emptyPref[s];
        const sepCost = s > 0 && line[s - 1] === 1 ? 1 : 0;
        const prevCost = s === 0 ? f[prev] : f[prev + s - 1];
        const total = prevCost + sepCost + blockCost;
        if (total < best) {
          best = total;
          ch = 1;
        }
      }
      f[row + j] = best;
      choice[row + j] = ch;
    }
  }
  const cost = f[m * W + n];
  // Reconstruct the placement by walking back from (m, n).
  out.fill(0);
  if (cost >= INF) return cost; // no placement exists (cannot happen for valid clues)
  let i = m;
  let j = n;
  while (i > 0) {
    if (choice[i * W + j] === 1) {
      const b = clue[i - 1];
      const s = j - b;
      for (let k = s; k < j; k++) out[k] = 1;
      j = s > 0 ? s - 1 : 0;
      i--;
    } else {
      j--;
    }
  }
  return cost;
}

// ---------------------------------------------------------------------------
// Puzzle.
// ---------------------------------------------------------------------------

export interface Puzzle {
  width: number;
  height: number;
  rowClues: number[][];
  colClues: number[][];
}

export function parsePuzzle(text: string): Puzzle {
  const lines = text.split(/\r?\n/);
  let p = 0;
  while (p < lines.length && lines[p].trim() === "") p++;
  const dims = lines[p++].trim().split(/\s+/).map(Number);
  const width = dims[0];
  const height = dims[1];
  const parseClue = (line: string | undefined): number[] => {
    const t = (line ?? "").trim();
    if (t === "" || t === "0") return [];
    return t.split(/\s+/).map(Number);
  };
  const rowClues: number[][] = [];
  for (let r = 0; r < height; r++) rowClues.push(parseClue(lines[p++]));
  const colClues: number[][] = [];
  for (let c = 0; c < width; c++) colClues.push(parseClue(lines[p++]));
  return { width, height, rowClues, colClues };
}

function lineIsSolved(grid: Int8Array, W: number, H: number): boolean {
  for (let i = 0; i < W * H; i++) if (grid[i] === -1) return false;
  return true;
}

// ---------------------------------------------------------------------------
// Solver state: grid + worklist propagation.
// ---------------------------------------------------------------------------

const MAX_SEARCH_NODES = 200000;

export class Solver {
  W: number;
  H: number;
  rowClues: number[][];
  colClues: number[][];
  grid: Int8Array;
  nodes: number;
  nodeCap: number;
  aborted: boolean;

  // Scratch buffers reused across line solves.
  lineBuf: Int8Array;
  forcedBuf: Int8Array;
  scratchPref: Uint8Array;
  scratchSuff: Uint8Array;
  scratchCnt: Float64Array;
  // Memoised line placements: key = clue + "|" + known cells.
  placementCache: Map<string, Int8Array[]>;
  // Optional guide grid (e.g. the annealing result): pickBranch orders a
  // line's placements by agreement with it, so the exact search tries the
  // most plausible placements first. Ordering only — exactness is kept.
  guide: Int8Array | null;

  constructor(puzzle: Puzzle) {
    this.W = puzzle.width;
    this.H = puzzle.height;
    this.rowClues = puzzle.rowClues;
    this.colClues = puzzle.colClues;
    this.grid = new Int8Array(this.W * this.H).fill(-1);
    this.nodes = 0;
    this.nodeCap = MAX_SEARCH_NODES;
    this.aborted = false;
    const maxLine = Math.max(this.W, this.H);
    this.lineBuf = new Int8Array(maxLine);
    this.forcedBuf = new Int8Array(maxLine);
    const maxBlocks = Math.ceil(maxLine / 2) + 1;
    const scratchSize = (maxBlocks + 1) * (maxLine + 1);
    this.scratchPref = new Uint8Array(scratchSize);
    this.scratchSuff = new Uint8Array(scratchSize);
    this.scratchCnt = new Float64Array(scratchSize);
    this.placementCache = new Map();
    this.guide = null;
  }

  // Read one line out of the grid into lineBuf; returns its length.
  readRow(r: number): number {
    const off = r * this.W;
    for (let c = 0; c < this.W; c++) this.lineBuf[c] = this.grid[off + c];
    return this.W;
  }

  readCol(c: number): number {
    for (let r = 0; r < this.H; r++) this.lineBuf[r] = this.grid[r * this.W + c];
    return this.H;
  }

  // Write forced cells of one line back; returns false on contradiction,
  // and fills `changed` with the indices (within the line) that changed.
  applyRow(r: number, changed: number[]): boolean {
    const n = this.readRow(r);
    const known = this.lineBuf.subarray(0, n);
    if (
      !lineForced(this.rowClues[r], known, this.forcedBuf, {
        pref: this.scratchPref,
        suff: this.scratchSuff,
      })
    )
      return false;
    const off = r * this.W;
    for (let c = 0; c < n; c++) {
      const f = this.forcedBuf[c];
      if (f !== -1 && this.grid[off + c] === -1) {
        this.grid[off + c] = f;
        changed.push(c);
      }
    }
    return true;
  }

  applyCol(c: number, changed: number[]): boolean {
    const n = this.readCol(c);
    const known = this.lineBuf.subarray(0, n);
    if (
      !lineForced(this.colClues[c], known, this.forcedBuf, {
        pref: this.scratchPref,
        suff: this.scratchSuff,
      })
    )
      return false;
    for (let r = 0; r < n; r++) {
      const f = this.forcedBuf[r];
      if (f !== -1 && this.grid[r * this.W + c] === -1) {
        this.grid[r * this.W + c] = f;
        changed.push(r);
      }
    }
    return true;
  }

  // Propagate to a fixed point. dirtyRows/dirtyCols are boolean arrays;
  // the caller seeds them. Returns false on contradiction.
  propagate(dirtyRows: Uint8Array, dirtyCols: Uint8Array): boolean {
    // Simple queue of [isRow, index] encoded as one int: row r -> r,
    // col c -> H + c.
    const queue: number[] = [];
    for (let r = 0; r < this.H; r++) if (dirtyRows[r]) queue.push(r);
    for (let c = 0; c < this.W; c++) if (dirtyCols[c]) queue.push(this.H + c);
    dirtyRows.fill(0);
    dirtyCols.fill(0);
    const changed: number[] = [];
    let head = 0;
    while (head < queue.length) {
      const item = queue[head++];
      changed.length = 0;
      if (item < this.H) {
        dirtyRows[item] = 0; // allow this row to be re-queued by later changes
        if (!this.applyRow(item, changed)) return false;
        for (const c of changed) {
          if (!dirtyCols[c]) {
            dirtyCols[c] = 1;
            queue.push(this.H + c);
          }
        }
      } else {
        const c = item - this.H;
        dirtyCols[c] = 0; // allow this column to be re-queued by later changes
        if (!this.applyCol(c, changed)) return false;
        for (const r of changed) {
          if (!dirtyRows[r]) {
            dirtyRows[r] = 1;
            queue.push(r);
          }
        }
      }
    }
    return true;
  }

  // Pick the unsolved line with the fewest placements (DP count, capped).
  // Cheap proxy first: only the handful of lines with the fewest unknown
  // cells get their placement count computed. Returns null when complete.
  pickBranch(): {
    isRow: boolean;
    index: number;
    placements: Int8Array[];
  } | null {
    const PLACEMENT_CAP = this.guide !== null ? 64 : 256;
    // Unknown-cell counts per line; collect the best few candidates.
    const cand: { isRow: boolean; index: number; unknown: number }[] = [];
    const keep = (isRow: boolean, index: number, unknown: number): void => {
      if (unknown === 0) return;
      // Keep at most 8 candidates with the smallest unknown counts.
      cand.push({ isRow, index, unknown });
      cand.sort((a, b) => a.unknown - b.unknown);
      if (cand.length > 8) cand.length = 8;
    };
    for (let r = 0; r < this.H; r++) {
      let u = 0;
      const off = r * this.W;
      for (let c = 0; c < this.W; c++) if (this.grid[off + c] === -1) u++;
      keep(true, r, u);
    }
    for (let c = 0; c < this.W; c++) {
      let u = 0;
      for (let r = 0; r < this.H; r++) if (this.grid[r * this.W + c] === -1) u++;
      keep(false, c, u);
    }
    if (cand.length === 0) return null;
    let bestCount = Infinity;
    let best = cand[0];
    for (const c of cand) {
      const clue = c.isRow ? this.rowClues[c.index] : this.colClues[c.index];
      const n = c.isRow ? this.W : this.H;
      if (c.isRow) this.readRow(c.index);
      else this.readCol(c.index);
      const cnt = countPlacements(
        clue,
        this.lineBuf.subarray(0, n),
        PLACEMENT_CAP,
        this.scratchCnt,
      );
      if (cnt < bestCount) {
        bestCount = cnt;
        best = c;
      }
    }
    // Enumerate that line's placements (memoised on clue + known cells),
    // unless the count was capped — then fall back to a single cell.
    const clue = best.isRow ? this.rowClues[best.index] : this.colClues[best.index];
    const n = best.isRow ? this.W : this.H;
    const known = new Int8Array(n);
    if (best.isRow) {
      const off = best.index * this.W;
      for (let c = 0; c < this.W; c++) known[c] = this.grid[off + c];
    } else {
      for (let r = 0; r < this.H; r++) known[r] = this.grid[r * this.W + best.index];
    }
    const placements: Int8Array[] = [];
    if (bestCount <= PLACEMENT_CAP) {
      const key = clue.join(",") + "|" + String.fromCharCode(...known.map((v) => v + 1));
      const cached = this.placementCache.get(key);
      if (cached !== undefined) {
        for (const p of cached) placements.push(p);
      } else {
        enumeratePlacements(
          clue,
          known,
          (p) => {
            placements.push(p);
            return placements.length <= PLACEMENT_CAP;
          },
          { pref: this.scratchPref, suff: this.scratchSuff },
        );
        if (this.placementCache.size > 10000) this.placementCache.clear();
        this.placementCache.set(key, placements.slice());
      }
      // With a guide grid, try the placements closest to it first.
      if (this.guide !== null && placements.length > 1) {
        const guide = this.guide;
        const scored = placements.map((p, i) => {
          let d = 0;
          if (best.isRow) {
            const off = best.index * this.W;
            for (let c = 0; c < this.W; c++) if (p[c] !== guide[off + c]) d++;
          } else {
            for (let r = 0; r < this.H; r++) if (p[r] !== guide[r * this.W + best.index]) d++;
          }
          return { p, d, i };
        });
        scored.sort((a, b) => a.d - b.d || a.i - b.i);
        placements.length = 0;
        for (const s of scored) placements.push(s.p);
      }
    }
    return { isRow: best.isRow, index: best.index, placements };
  }

  // Deterministic simulated annealing on single-cell flips, for large
  // puzzles where propagation leaves most cells unknown. Cost is the sum
  // over all lines of the minimum flips to a valid placement (lineMinCost).
  // Proposals focus on violated lines; temperature cools geometrically over
  // a fixed number of steps. The PRNG is a fixed-seed LCG and every budget
  // is a count, so runs are fully deterministic. Returns true when a
  // zero-cost (fully clue-satisfying) grid is reached.
  anneal(): boolean {
    const STEPS = 80000;
    const T0 = 2.0;
    const T1 = 0.05;
    const logRatio = Math.log(T1 / T0);
    let rngState = 0x12345678;
    const nextRand = (): number => {
      rngState = (Math.imul(rngState, 1664525) + 1013904223) >>> 0;
      return rngState / 4294967296;
    };
    const propagated = this.grid.slice();
    const maxLine = Math.max(this.W, this.H);
    const maxBlocks = Math.ceil(maxLine / 2) + 1;
    const dpSize = (maxBlocks + 1) * (maxLine + 1);
    const fBuf = new Int32Array(dpSize);
    const choiceBuf = new Uint8Array(dpSize);
    const filledPref = new Int32Array(maxLine + 1);
    const emptyPref = new Int32Array(maxLine + 1);
    const lineBuf = new Int8Array(maxLine);
    const placementBuf = new Int8Array(maxLine);
    const scratch = { f: fBuf, choice: choiceBuf, filledPref, emptyPref };
    const rowCosts = new Int32Array(this.H);
    const colCosts = new Int32Array(this.W);
    const costOfRow = (r: number): number => {
      for (let c = 0; c < this.W; c++) lineBuf[c] = this.grid[r * this.W + c];
      return lineMinCost(this.rowClues[r], lineBuf.subarray(0, this.W), placementBuf, scratch);
    };
    const costOfCol = (c: number): number => {
      for (let r = 0; r < this.H; r++) lineBuf[r] = this.grid[r * this.W + c];
      return lineMinCost(this.colClues[c], lineBuf.subarray(0, this.H), placementBuf, scratch);
    };
    // Start: every row set to its closest valid placement to all-empty
    // (rows satisfied, columns violated).
    for (let r = 0; r < this.H; r++) {
      for (let c = 0; c < this.W; c++) {
        lineBuf[c] = this.grid[r * this.W + c] === -1 ? 0 : this.grid[r * this.W + c];
      }
      lineMinCost(this.rowClues[r], lineBuf.subarray(0, this.W), placementBuf, scratch);
      const off = r * this.W;
      for (let c = 0; c < this.W; c++) this.grid[off + c] = placementBuf[c];
    }
    let total = 0;
    for (let r = 0; r < this.H; r++) {
      rowCosts[r] = costOfRow(r);
      total += rowCosts[r];
    }
    for (let c = 0; c < this.W; c++) {
      colCosts[c] = costOfCol(c);
      total += colCosts[c];
    }
    if (total === 0) return true;
    // Violated-line list with O(1) add/remove (encoded id: row r -> r,
    // column c -> H + c).
    const totalLines = this.H + this.W;
    const vList: number[] = [];
    const vPos = new Int32Array(totalLines).fill(-1);
    const vAdd = (id: number): void => {
      if (vPos[id] === -1) {
        vPos[id] = vList.length;
        vList.push(id);
      }
    };
    const vRemove = (id: number): void => {
      const p = vPos[id];
      if (p === -1) return;
      const last = vList[vList.length - 1];
      vList[p] = last;
      vPos[last] = p;
      vList.pop();
      vPos[id] = -1;
    };
    for (let r = 0; r < this.H; r++) if (rowCosts[r] > 0) vAdd(r);
    for (let c = 0; c < this.W; c++) if (colCosts[c] > 0) vAdd(this.H + c);
    let bestTotal = total;
    let bestGrid = this.grid.slice();
    for (let step = 0; step < STEPS; step++) {
      if (total === 0) return true;
      if (vList.length === 0) return total === 0;
      const T = T0 * Math.exp((logRatio * step) / STEPS);
      // Pick a violated line, then a random cell in it.
      const id = vList[Math.floor(nextRand() * vList.length)];
      let r: number;
      let c: number;
      if (id < this.H) {
        r = id;
        c = Math.floor(nextRand() * this.W);
      } else {
        c = id - this.H;
        r = Math.floor(nextRand() * this.H);
      }
      const idx = r * this.W + c;
      const oldRowCost = rowCosts[r];
      const oldColCost = colCosts[c];
      this.grid[idx] = 1 - this.grid[idx];
      const newRowCost = costOfRow(r);
      const newColCost = costOfCol(c);
      const delta = newRowCost + newColCost - oldRowCost - oldColCost;
      const accept = delta <= 0 || nextRand() < Math.exp(-delta / T);
      if (accept) {
        rowCosts[r] = newRowCost;
        colCosts[c] = newColCost;
        total += delta;
        if (newRowCost > 0) vAdd(r);
        else vRemove(r);
        if (newColCost > 0) vAdd(this.H + c);
        else vRemove(this.H + c);
        if (total < bestTotal) {
          bestTotal = total;
          bestGrid = this.grid.slice();
        }
      } else {
        this.grid[idx] = 1 - this.grid[idx];
      }
    }
    if (total === 0) return true;
    // Leave the best grid found (lowest cost) for the caller's next method.
    this.grid.set(bestGrid);
    return false;
  }


  // Depth-first search with propagation. `grid` is propagated on entry.
  // On success this.grid holds a solution. Returns false when no solution
  // was found (or the node budget ran out, flagged via `aborted`).
  search(): boolean {
    if (this.aborted) return false;
    if (++this.nodes > this.nodeCap) {
      this.aborted = true;
      return false;
    }
    if (lineIsSolved(this.grid, this.W, this.H)) return true;
    const branch = this.pickBranch();
    if (branch === null) return true; // complete
    const dirtyRows = new Uint8Array(this.H);
    const dirtyCols = new Uint8Array(this.W);
    if (branch.placements.length > 0) {
      for (const p of branch.placements) {
        const saved = this.grid;
        this.grid = saved.slice();
        if (branch.isRow) {
          const off = branch.index * this.W;
          for (let c = 0; c < this.W; c++) this.grid[off + c] = p[c];
          dirtyRows.fill(0);
          dirtyCols.fill(0);
          for (let c = 0; c < this.W; c++) dirtyCols[c] = 1;
        } else {
          for (let r = 0; r < this.H; r++) this.grid[r * this.W + branch.index] = p[r];
          dirtyRows.fill(0);
          dirtyCols.fill(0);
          for (let r = 0; r < this.H; r++) dirtyRows[r] = 1;
        }
        if (this.propagate(dirtyRows, dirtyCols) && this.search()) return true;
        if (this.aborted) {
          this.grid = saved;
          return false;
        }
        this.grid = saved;
      }
      return false;
    }
    // Placement count was capped: branch on a single unknown cell of the
    // chosen line instead (filled first, then empty).
    let r0 = -1;
    let c0 = -1;
    if (branch.isRow) {
      const off = branch.index * this.W;
      for (let c = 0; c < this.W; c++) {
        if (this.grid[off + c] === -1) {
          r0 = branch.index;
          c0 = c;
          break;
        }
      }
    } else {
      for (let r = 0; r < this.H; r++) {
        if (this.grid[r * this.W + branch.index] === -1) {
          r0 = r;
          c0 = branch.index;
          break;
        }
      }
    }
    if (r0 === -1) return true;
    // Try the guide grid's value at this cell first, when one is set.
    const order =
      this.guide !== null && this.guide[r0 * this.W + c0] === 0 ? [0, 1] : [1, 0];
    for (const v of order) {
      const saved = this.grid;
      this.grid = saved.slice();
      this.grid[r0 * this.W + c0] = v;
      dirtyRows.fill(0);
      dirtyCols.fill(0);
      dirtyRows[r0] = 1;
      dirtyCols[c0] = 1;
      if (this.propagate(dirtyRows, dirtyCols) && this.search()) return true;
      if (this.aborted) {
        this.grid = saved;
        return false;
      }
      this.grid = saved;
    }
    return false;
  }

  solve(): boolean {
    const dirtyRows = new Uint8Array(this.H).fill(1);
    const dirtyCols = new Uint8Array(this.W).fill(1);
    if (!this.propagate(dirtyRows, dirtyCols)) return false;
    if (lineIsSolved(this.grid, this.W, this.H)) return true;
    if (this.W * this.H <= 1600) {
      // Small puzzle: exact DFS is fast.
      return this.search();
    }
    // Large puzzle: propagation leaves most cells unknown and unguided
    // exact DFS thrashes. Anneal first for a close-to-valid grid, then run
    // the exact search with its placements ordered by agreement with that
    // grid (ordering only — the search stays exact). On failure, leave the
    // annealing grid as the best-effort answer.
    const propagated = this.grid.slice();
    if (this.anneal()) return true;
    this.guide = this.grid.slice();
    this.grid = propagated;
    this.nodes = 0;
    this.aborted = false;
    this.nodeCap = 150;
    if (this.search()) return true;
    this.grid = this.guide;
    return false;
  }
}

// Solve one puzzle; returns the grid (Int8Array, -1 for cells left
// unknown when the search budget ran out) and whether it is complete.
export function solvePuzzle(puzzle: Puzzle): {
  grid: Int8Array;
  solved: boolean;
  nodes: number;
  aborted: boolean;
} {
  const solver = new Solver(puzzle);
  const ok = solver.solve();
  const complete = ok && lineIsSolved(solver.grid, solver.W, solver.H);
  return {
    grid: solver.grid,
    solved: complete,
    nodes: solver.nodes,
    aborted: solver.aborted,
  };
}

// ---------------------------------------------------------------------------
// I/O: scan for puzzle.txt, solve, write mirrored solution.txt.
// ---------------------------------------------------------------------------

function collectPuzzles(dir: string, out: string[]): void {
  let entries: fs.Dirent[];
  try {
    entries = fs.readdirSync(dir, { withFileTypes: true });
  } catch {
    return;
  }
  entries.sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
  for (const e of entries) {
    const full = path.join(dir, e.name);
    if (e.isDirectory()) {
      collectPuzzles(full, out);
    } else if (e.isFile() && e.name === "puzzle.txt") {
      out.push(full);
    }
  }
}

function main(): number {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  fs.mkdirSync(outputDir, { recursive: true, mode: 0o755 });
  // Do NOT chmod the output root: in the grader it is a root-owned mount
  // point and chmod there fails EPERM (run exits 1). Only chmod directories
  // this program created itself (see below).
  const files: string[] = [];
  collectPuzzles(inputDir, files);
  files.sort();
  for (const file of files) {
    const rel = path.relative(inputDir, file);
    const relDir = path.dirname(rel);
    const outDir = relDir === "." ? outputDir : path.join(outputDir, relDir);
    fs.mkdirSync(outDir, { recursive: true, mode: 0o755 });
    // Only chmod subdirectories this program created (it owns them).
    // When outDir is the output root itself, skip: chmod would fail EPERM.
    if (outDir !== outputDir) {
      fs.chmodSync(outDir, 0o755); // mkdir mode is masked by umask; enforce 0755
    }
    const text = fs.readFileSync(file, "utf8");
    const puzzle = parsePuzzle(text);
    const { grid, solved } = solvePuzzle(puzzle);
    // Best effort when unsolved: unknowns become empty. A wrong grid
    // scores 0 for that instance but the run still completes.
    const lines: string[] = [];
    for (let r = 0; r < puzzle.height; r++) {
      let row = "";
      for (let c = 0; c < puzzle.width; c++) {
        const v = grid[r * puzzle.width + c];
        row += v === 1 ? "#" : ".";
      }
      lines.push(row);
    }
    const outPath = path.join(outDir, "solution.txt");
    fs.writeFileSync(outPath, lines.join("\n") + "\n", { mode: 0o644 });
    fs.chmodSync(outPath, 0o644); // write mode is masked by umask; enforce 0644
    if (!solved) {
      process.stderr.write(`warning: puzzle ${rel} not fully solved\n`);
    }
  }
  return 0;
}

const isMain =
  process.argv[1] !== undefined &&
  import.meta.url === new URL(`file://${process.argv[1]}`).href;
if (isMain) {
  process.exit(main());
}
