// src/search.ts — pass-based IDA* two-phase solver (plongnb-style architecture,
// written from scratch on top of the verified foundation in model/coord/sym/tables).
//
// Design (see EVAL_REPORT.md for the full comparison with plongnb / qu-haku):
//   * 6 views: 3 rotation axes (identity, 120 deg, 240 deg about the URF-DBL
//     diagonal) x forward/inverse. A view cube is built by rotating the whole
//     cube with transformFacelets and parsing back; solutions are mapped back
//     per move (face relabelling, plus reverse+invert for inverse views) and
//     verified against the ORIGINAL cube with verifySolution before being
//     accepted. No view solution is ever trusted without that check.
//   * Phase-1 IDA*: exact target depths from the lower bound up to maxD1.
//     Pruning is max(exP1, _n, xn); move-mask (re/se) applies when a pair
//     table's value equals the remaining depth (Lipschitz => lossless).
//     Same face never repeats; opposite faces keep one order only.
//     The last P1 step may not be a G1 move (normalisation: a G1 last step
//     means the prefix was already in G1, so the shorter prefix + tail
//     covers the same solution).
//   * Phase-2 (tail) DFS inside G1's 10 moves, pruning max(pCS, pES, Mn, Un)
//     plus the corner table In(0, cp) as a fifth lower bound at the boundary
//     (a true 18-move distance, hence a valid lower bound on the G1 tail).
//     Move-mask (ce/ie) applies under the same tightness condition.
//     Tail depths are tried from the lower bound upward to
//     min(19, subLimit - p1Depth).
//   * Passes per cube: pass1 (6 views, P1 <= 11, 200k nodes/view, stop at
//     the first solution); fallback (original view only, P1 <= 13, total
//     <= 26, 2M nodes, must find a solution); pass2 (6 views, P1 <= 12,
//     2M nodes/view, exhaustive, only while best > 15); pass2b (single
//     depth-13 phase-1 pass per view, only while best > 17 -- depth 13 is
//     ~10x the depth-12 space, so it runs only where it can rescue a
//     problem; widening to > 16 was tried and reverted in OPT 2026-12-01,
//     see solveCube); tail grafting k = 1..4 (only while best > 17, each round
//     gated by its TAIL_ROUND_BUDGETS entry) is SUFFIX grafting
//     (suffixTailRound): the searched cube is the graft state
//     left-multiplied onto the view cube, and the full solution is
//     sub + graft in the view frame, with plongnb's per-round maxD1
//     schedule (11/10/9-or-8/9-or-8-or-7) and the T1 restriction (the
//     graft's first move, adjacent to the sub, must be a non-G1
//     quarter-turn). The older PREFIX tailRound is kept for diagnostics
//     only; it searches a different cube set and needs P1 = 11 for wins
//     the suffix form finds at P1 <= 9 (see EVAL_REPORT.md). Tail 5 is a
//     separate streaming round (tail5Improve) because its call budget is
//     shared across problems and its pair list is too big to bucket up
//     front.
//   * Determinism: every budget is counted in nodes. No clock, no randomness
//     anywhere in this file. The same input gives byte-identical output.
//
// Differences from plongnb v2 (deliberate, see EVAL_REPORT.md):
//   * move-mask pruning in both phases (plongnb has none) and the four
//     phase-2 tables (plongnb uses only pCS/pES), plus the corner bound.
//   * T1 (the 8 non-G1 quarter-turns) restricts the graft move adjacent
//     to the sub-solution -- in the suffix formulation that is the FIRST
//     move of the graft array (the suffix segment's first move, right
//     after the sub). It is lossless modulo budgets: a G1 junction move
//     is absorbed into the tail, giving a (k-1)-suffix decomposition
//     with the same P1, covered by the earlier round (maxD1 only grows
//     as k shrinks). The earlier prefix-graft reading of T1 (restrict
//     the last graft move, judged per view) was wrong for this solver:
//     prefix grafting searches a different cube set, and porting
//     plongnb's maxD1 schedule onto it finds nothing on i008 (measured
//     2026-12-01: tail3 1.9M nodes, no win). See EVAL_REPORT.md.
//   * no three-frame (Ln/ee) check: the ee "+1" lockstep lemma is unproven
//     and the C[w][0] maintenance bug in qu-haku v2 shows how easy that
//     machinery is to get subtly wrong. The move-mask already supplies the
//     "direction" that the three-frame check was buying.
//   * tail-5 call pool: 3.6M calls shared across hard problems (plongnb
//     report section 3: "共享调用预算 360 万次"), each call 500 nodes.

import {
  FACE_LETTERS, G1_MOVES, MV, NORMALS, type Cubie,
  applyMoves, cubieToFacelets, inv, matMul, matVec,
  moveFace, moveInverse, moveName, parseFacelets, transformFacelets, verifySolution,
} from "./model.ts";
import { N_SLICE, coordsOf, encodePerm } from "./coord.ts";
import { buildAllTables, type AllTables } from "./tables.ts";

export { buildAllTables };
export type { AllTables };

// ---------------------------------------------------------------- constants
export const IDS = ["i001", "i002", "i003", "i004", "i005", "i006", "i007", "i008", "i009", "i010"];

export const PASS1_BUDGET = 200_000;
export const PASS1_MAXD1 = 11;
export const FALLBACK_BUDGET = 2_000_000;
export const FALLBACK_MAXD1 = 13;
export const FALLBACK_MAXLEN = 26;
export const PASS2_BUDGET = 2_000_000;
export const PASS2_MAXD1 = 12;
/** Pass 2b: single-depth-13 phase-1 pass, only for problems stuck above 17
 * after pass 2. Depth 13 is ~10x the depth-12 space (~1.8M nodes/view), so
 * it runs only where it can rescue a problem, not to shave a step off an
 * already-17 solution. */
export const PASS2B_DEPTH = 13;
export const PASS2B_BUDGET = 20_000_000;
/** Pass 2c (Q.M.L shell 14): single depth-14 phase-1 pass, only for
 * problems still >= 19 after pass 2b AND the tail grafts. Depth 14 is
 * ~10x the depth-13 space (~18M nodes/view). Measured 2026-12-01
 * (probe-p14): it rescues all 4 problems stuck at 19 across the 8 sets
 * -- but at wildly different costs: 19->16 in ~14M nodes (fresh2 i005,
 * finalcheck1 i009) vs 19->18 in ~87-114M (finalcheck1 i006, fresh4
 * i008). So the pass is capped hard: 15M nodes per problem. The cheap
 * 19->16 wins cost 14.5M and 14.3M (measured twice, deterministic,
 * identical counts), so a 15M cap catches them with ~0.5M margin; the
 * expensive 19->18 wins do not fit and are deliberately left on the
 * table. The cap is HARD: the per-view budget is min(20M, remaining
 * cap), because checking the cap only between views let a problem
 * overshoot to 33-49M (fresh1 i002 31.6M, fc4 i005 48.8M in the 30M-cap
 * run) and pushed 3 sets over 55s. A full depth-14 view costs ~18M,
 * so in practice only view 0 is tried per problem.
 * Placement matters (learned the hard way, 2026-12-01): running it
 * right after pass 2b, BEFORE the grafts, fires on 13 problems and
 * burns ~450M nodes, starving tail5 of its shared node budget and
 * LOSING proven tail5 rescues (fresh1 -24,543, fresh4 -12,854). After
 * the grafts only the truly-stuck 19s remain (~5 across the 8 sets).
 * Views in index order: the probe found both cheap wins in ~14.5M that
 * way, while h0 ordering cost 29.1M on fresh2 i005 (the winning view
 * was not first by h0). */
export const PASS2C_DEPTH = 14;
export const PASS2C_VIEW_BUDGET = 20_000_000;
export const PASS2C_PROBLEM_CAP = 15_000_000;
export const GRAFT_MAXD1 = 12;
export const TAIL_BUDGETS: Record<number, number> = { 1: 450_000, 2: 90_000, 3: 40_000, 4: 15_000, 5: 500 };
/** The 8 non-G1 quarter-turns (R/R'/F/F'/L/L'/B/B'): every 180-degree move
 * is a G1 move, and so is every quarter-turn on the U/D faces, so the
 * complement of the 10 G1 moves among the 18 is exactly these 8. */
export const T1_MOVES: number[] = [3, 5, 6, 8, 12, 14, 15, 17];
/** Per-round phase-1 depth cap for tail grafting (plongnb v2's schedule,
 * evaluated per call from the live best). The invariant is graft + maxD1
 * <= 12 (k=1: 11+1, k=2: 10+2, k=3: 9+3, k=4 at best<=17: 8+4); this is
 * what makes the T1 junction restriction lossless (see junctionOk): a
 * solution whose junction move is G1 re-splits into a shorter graft with
 * P1+1, staying inside the same budget. k=4 at best>17 (9+4=13) is
 * covered by our pass2b (P1=13, no graft); k=5 (9+5=14) is outside the
 * envelope and stays a heuristic rescue. */
export function tailMaxD1(k: number, best: number): number {
  switch (k) {
    case 1: return 11;
    case 2: return 10;
    case 3: return best > 16 ? 9 : 8;
    case 4: return best > 17 ? 9 : best === 17 ? 8 : 7;
    default: return 9; // k = 5
  }
}
/** Per-round node budgets for the tail graft rounds (calls are h0-ordered,
 * so the budget is spent on the most promising grafts first). Measured
 * 2026-12-01 (suffix rounds): tail1/2/3 cost 0.1-0.8M nodes per hard
 * problem; tail3 won i008's 17 in 0.13M. Tail4 costs 4-9M per hard
 * problem; it won nothing on practice/fresh1 but won 3 times on fresh2
 * (i004 18->16, i006/i008 19->18), so it stays, capped at 10M (above
 * the 8.8M observed maximum -- insurance only). Tail5 is driven by the
 * shared call pool plus the per-set node budgets (TAIL5_NODE_BUDGET and
 * TOTAL_NODE_BUDGET), not by this table. The 3M caps on rounds 1-3 are
 * pure insurance (4x the observed maxima); they should never bind. */
export const TAIL_ROUND_BUDGETS: Record<number, number> = { 1: 3_000_000, 2: 3_000_000, 3: 3_000_000, 4: 10_000_000, 5: 0 };
/** Shared node budget for the whole tail5 round of one set (in addition
 * to the 3.6M-call pool). A tail5 call that never wins burns its entire
 * pool share (~25-40M nodes); without this cap a 5-hard-problem set
 * spends ~165M nodes on tail5 alone. 40M (raised from 30M in the
 * 2026-12-01 fast2 round): the fast build's weakened P1 bound (no exact
 * distance-9 second pass) inflates every tail5 call by ~25%, so the
 * 30M cap starved proven wins -- fresh1 i002 (19->17, ~30M nodes in
 * this build's economy) and fresh4 i006 (18->16, ~8M after i008's
 * 28M call-capped burn) both lost their wins, costing -5,386 mean
 * vs Q.M.L. 40M restores both wins; the TOTAL_NODE_BUDGET gate below
 * still caps the round on expensive sets (fresh2 gets 0 either way,
 * finalcheck2 is capped at 22.4M by it), and the practice set is
 * unaffected (its only tail5 win, i009 18->17, costs 25.9M < 30M and
 * is found at the same node count -- deterministic, identical output).
 * Sets with no available win burn up to 10M more nodes (~2s); the
 * worst set (fresh2, base-bound at 209M nodes) is unchanged. */
export const TAIL5_NODE_BUDGET = 40_000_000;
/** Safety margin (nodes) between the tail5 round and the TOTAL_NODE_BUDGET
 * gate that guards pass2c (see main.ts). The tail5 remainder used to be
 * capped at TOTAL - spentSoFar, which lets the round land exactly on (or
 * 75 nodes over) TOTAL -- and pass2c is skipped whenever the set is
 * already AT the total (finalcheck1, 40M run: tail5 pushed the set to
 * 185,000,075 nodes, gating pass2c and losing i009's 19->16 win, -17,815
 * on that set). Leaving 1M nodes of headroom keeps the gate open: tail5
 * still gets its full 40M whenever the set total is not the binding
 * constraint, but it can never itself trip the pass2c gate. Costs at
 * most 1M tail5 nodes (~0.2s) and only on sets where the TOTAL cap
 * binds at all. */
export const TAIL5_TOTAL_MARGIN = 1_000_000;
/** Total search-node budget for one set (all stages). The driver also
 * caps the tail5 remainder by TOTAL_NODE_BUDGET minus the nodes already
 * spent, so a set whose base stages are already expensive (fresh2:
 * ~180M nodes after tail4) gets almost no tail5 instead of blowing the
 * time limit. 185M nodes is ~38 s of search on this machine, keeping
 * the total (build ~11 s included) under 50 s. */
export const TOTAL_NODE_BUDGET = 185_000_000;
export const TAIL5_CALL_POOL = 3_600_000;
export const TAIL_MAX = 19;

// Allowed-move bitmasks over the 18 moves, indexed by previous face
// (0..5, 6 = no previous move). Same face is banned; for a previous face
// f >= 3 the opposite face f-3 is also banned (one order per opposite pair).
export const ALLOWED18: Uint32Array = (() => {
  const out = new Uint32Array(7);
  for (let prev = 0; prev < 7; prev++) {
    let mask = 0;
    for (let m = 0; m < 18; m++) {
      const f = (m / 3) | 0;
      if (prev < 6) {
        if (f === prev) continue;
        if (prev >= 3 && f === prev - 3) continue;
      }
      mask |= 1 << m;
    }
    out[prev] = mask;
  }
  return out;
})();

// Allowed-move bitmasks over the 10 G1 moves (indices into G1_MOVES),
// same face/opposite-face rule as above.
export const ALLOWED_G1: Uint32Array = (() => {
  const out = new Uint32Array(7);
  for (let prev = 0; prev < 7; prev++) {
    let mask = 0;
    for (let g = 0; g < 10; g++) {
      const f = moveFace(G1_MOVES[g]);
      if (prev < 6) {
        if (f === prev) continue;
        if (prev >= 3 && f === prev - 3) continue;
      }
      mask |= 1 << g;
    }
    out[prev] = mask;
  }
  return out;
})();

export const G1_MASK18: number = (() => {
  let mask = 0;
  for (const m of G1_MOVES) mask |= 1 << m;
  return mask;
})();

// ---------------------------------------------------------------- utilities
class BudgetAbort extends Error {
  constructor() {
    super("budget exceeded");
  }
}
class FoundFirst extends Error {
  constructor() {
    super("first solution found");
  }
}

class Budget {
  used = 0;
  limit: number;
  constructor(limit: number) {
    this.limit = limit;
  }
  tick(): void {
    if (++this.used > this.limit) throw new BudgetAbort();
  }
}

/** Merge consecutive same-face moves; drop pairs that cancel (sum 0 mod 4). */
export function simplifyMoves(moves: number[]): number[] {
  const out: number[] = [];
  for (const m of moves) {
    const f = moveFace(m);
    const p = (m % 3) + 1;
    const top = out.length - 1;
    if (top >= 0 && moveFace(out[top]) === f) {
      const np = ((((out[top] % 3) + 1) + p) % 4);
      if (np === 0) out.pop();
      else out[top] = f * 3 + (np - 1);
    } else {
      out.push(m);
    }
  }
  return out;
}

export function movesToString(moves: number[]): string {
  return moves.map(moveName).join(" ");
}

// ---------------------------------------------------------------- views
// Rotation about the URF-DBL diagonal: (x, y, z) -> (z, x, y). Powers give
// the three choices of "up" axis: U, R, F (in that order).
const R120: number[] = [0, 0, 1, 1, 0, 0, 0, 1, 0];
const ROT_MATS: number[][] = [
  [1, 0, 0, 0, 1, 0, 0, 0, 1],
  R120,
  matMul(R120, R120),
];

function faceOfNormal(n: number[]): number {
  for (let f = 0; f < 6; f++) {
    if (NORMALS[f][0] === n[0] && NORMALS[f][1] === n[1] && NORMALS[f][2] === n[2]) return f;
  }
  throw new Error("faceOfNormal: no face for normal " + n);
}

export interface View {
  /** Cubie state of the cube in this view's frame. */
  cubie: Cubie;
  /** faceMap[viewFace] = original face (inverse of the rotation's face map). */
  faceMap: number[];
  inverse: boolean;
  axis: number;
}

/** Build a single view (viewIdx 0..5: axis = viewIdx>>1, inverse = viewIdx&1). */
export function buildOneView(facelets: string, viewIdx: number): View {
  const ax = viewIdx >> 1;
  const mat = ROT_MATS[ax];
  // phi[origFace] = view face (the face the rotation moves it to).
  const phi = new Array<number>(6);
  for (let f = 0; f < 6; f++) phi[f] = faceOfNormal(matVec(mat, NORMALS[f]));
  // faceMap[viewFace] = orig face (inverse of phi).
  const faceMap = new Array<number>(6);
  for (let f = 0; f < 6; f++) faceMap[phi[f]] = f;
  // The view cube is the CONJUGATE of the original cube by the rotation:
  // rotate the sticker string, then relabel the colours by phi so the
  // centres come back home. Rotating the positions alone (without the
  // relabel) gives P.c for a fixed twisted state P, not the conjugate --
  // it does not even fix the solved cube. With the relabel, the solved
  // cube stays solved and a move (f, p) becomes (phi[f], p).
  const rotated = transformFacelets(facelets, mat);
  let relabeled = "";
  for (let i = 0; i < 54; i++) {
    relabeled += FACE_LETTERS[phi[FACE_LETTERS.indexOf(rotated[i])]];
  }
  const conjugated = parseFacelets(relabeled);
  if ((viewIdx & 1) === 0) return { cubie: conjugated, faceMap, inverse: false, axis: ax };
  return { cubie: inv(conjugated), faceMap, inverse: true, axis: ax };
}

export function buildViews(facelets: string): View[] {
  const views: View[] = [];
  for (let v = 0; v < 6; v++) views.push(buildOneView(facelets, v));
  return views;
}

/** Map a view-frame move sequence back to the original frame. */
export function mapBack(moves: number[], view: View): number[] {
  let ms = moves;
  if (view.inverse) {
    ms = new Array<number>(moves.length);
    for (let i = 0; i < moves.length; i++) ms[i] = moveInverse(moves[moves.length - 1 - i]);
  }
  const out = new Array<number>(ms.length);
  for (let i = 0; i < ms.length; i++) {
    out[i] = view.faceMap[moveFace(ms[i])] * 3 + (ms[i] % 3);
  }
  return out;
}

// ---------------------------------------------------------------- solve state
export interface SolveState {
  facelets: string;
  best: number; // best total length found (31 = none yet)
  bestMoves: number[] | null;
  nodes: number; // total nodes spent on this cube
  p1Nodes: number; // phase-1 DFS nodes
  p2Nodes: number; // phase-2 (tail) DFS nodes
  stageNodes: Record<string, number>;
  stageCalls: Record<string, number>;
  // Every strict improvement: which stage found it and its P1/tail split.
  improvements: { stage: string; p1: number; tail: number; len: number }[];
}

export function newSolveState(facelets: string): SolveState {
  return { facelets, best: 31, bestMoves: null, nodes: 0, p1Nodes: 0, p2Nodes: 0, stageNodes: {}, stageCalls: {}, improvements: [] };
}

export interface CallOpts {
  maxD1: number;
  minD1?: number; // min phase-1 depth (pass2b runs depth 13 only); defaults to h0
  budget: number;
  first: boolean;
  graft: number[]; // graft moves (original frame), [] for plain searches
  /** Suffix graft moves (VIEW frame), appended after the sub-solution.
   * Used by the suffix tail rounds: the searched view cube is the
   * graft state left-multiplied onto the view cube (see suffixTailRound),
   * and the full view-frame solution is sub + suffix. [] for plain and
   * prefix-graft searches. */
  suffix?: number[];
  maxLen: number; // hard cap on the sub-solution length (Infinity = none)
  stage: string; // accounting label
}

interface Call {
  t: AllTables;
  ctx: SolveState;
  view: View;
  opts: CallOpts;
  budget: Budget;
  p1: number; // phase-1 nodes in this call
  p2: number; // phase-2 nodes in this call
  slCache: number; // cached subLimit(call) for dfsP1 (see there)
  slBest: number; // ctx.best value slCache was computed at (-1 = stale)
  p1Depth: number; // P1 depth of the boundary currently being tailed (-1 outside tryTail)
  // View cube start coordinates.
  tw0: number;
  fl0: number;
  sl0: number;
  cp0: number[]; // corner perm array (8)
  ep0: number[]; // edge perm array (12)
  path: Int16Array; // full solution path: P1 moves then tail moves
  // Scratch perm arrays for the tryTail boundary replay (ping-pong).
  cpA: number[];
  cpB: number[];
  epA: number[];
  epB: number[];
}

function subLimit(call: Call): number {
  // Sub-solution length limit.
  const suffixLen = call.opts.suffix?.length ?? 0;
  if (suffixLen > 0) {
    // Suffix graft (plongnb): the raw total is sub + suffix, and it must
    // already beat best without relying on junction saves, i.e.
    // sub <= best - 1 - suffixLen (plongnb's X = best-1-k).
    return Math.min(call.ctx.best - 1 - suffixLen, call.opts.maxLen);
  }
  // Prefix graft / plain search. The full solution is graft + sub,
  // simplified at the junctions. The P1/tail junction inside the sub can
  // save at most 1 move (the last P1 move is a non-G1 quarter turn, the
  // first tail move is a G1 move, so they can merge but never cancel), and
  // the graft/sub junction at most 2. So a sub of raw length L can win
  // only if L <= best - graftLen + (saves). With a graft, saves can reach
  // 2, so allow +1; without a graft the only saving is the P1/tail merge
  // (<= 1), which can at best tie best, never beat it -- so allow +0
  // there.
  const lim = call.ctx.best - call.opts.graft.length + (call.opts.graft.length > 0 ? 1 : 0);
  return Math.min(lim, call.opts.maxLen);
}

function recordSolution(call: Call, viewLen: number): boolean {
  // viewLen = number of moves of the view-frame solution stored in path[0..viewLen).
  const viewMoves: number[] = new Array<number>(viewLen);
  for (let i = 0; i < viewLen; i++) viewMoves[i] = call.path[i];
  // The view-frame solution is sub (+ suffix graft, appended after the
  // sub). The sub/suffix junction is simplified in the view frame, before
  // the frame mapping (for inverse views the mapping reverses the whole
  // sequence, so the junction must already be merged here).
  const sMoves = simplifyMoves([...viewMoves, ...(call.opts.suffix ?? [])]);
  const orig = mapBack(sMoves, call.view);
  const full = simplifyMoves([...call.opts.graft, ...orig]);
  if (full.length >= call.ctx.best) return false;
  if (!verifySolution(call.ctx.facelets, full)) {
    throw new Error(
      `internal error: solution failed verification (len ${full.length}): ${full.map(moveName).join(" ")}`,
    );
  }
  call.ctx.improvements.push({
    stage: call.opts.stage,
    p1: call.p1Depth,
    tail: viewLen - call.p1Depth,
    len: full.length,
  });
  call.ctx.best = full.length;
  call.ctx.bestMoves = full;
  if (call.opts.first) throw new FoundFirst();
  return true;
}

// Phase-2 DFS: exact remaining depth `rem`, absolute path position `pos`.
// Returns true when a solved tail of exactly this depth was found.
function dfsP2(call: Call, cp: number, ep8: number, mid: number, rem: number, prevFace: number, pos: number): boolean {
  call.budget.tick();
  call.p2++;
  const t = call.t;
  const cIdx = cp * 24 + mid;
  const eIdx = ep8 * 24 + mid;
  const dC = t.pCS[cIdx];
  const dE = t.pES[eIdx];
  const dM = t.crossCpEdgeSub[cp * 70 + t.at[ep8]];
  const dU = t.crossEpCornerSub[ep8 * 70 + t.at[cp]];
  let h = dC;
  if (dE > h) h = dE;
  if (dM > h) h = dM;
  if (dU > h) h = dU;
  if (h > rem) return false;
  if (rem === 0) {
    // h == 0 here, so (cp, mid) and (ep8, mid) are solved.
    recordSolution(call, pos);
    return true;
  }
  let allowed = ALLOWED_G1[prevFace];
  if (dC === rem) allowed &= t.maskCe[cIdx];
  if (dE === rem) allowed &= t.maskIe[eIdx];
  const cpM = t.moves.cpMove10;
  const epM = t.moves.epMove10;
  const midM = t.moves.midMove;
  for (let g = 0; g < 10; g++) {
    if ((allowed & (1 << g)) === 0) continue;
    const m = G1_MOVES[g];
    call.path[pos] = m;
    if (
      dfsP2(
        call,
        cpM[cp * 10 + g],
        epM[ep8 * 10 + g],
        midM[mid * 10 + g],
        rem - 1,
        moveFace(m),
        pos + 1,
      )
    ) {
      return true;
    }
  }
  return false;
}

// Called when the P1 search reaches a G1 state at depth `depth`.
function tryTail(call: Call, depth: number): void {
  const t = call.t;
  // Replay the P1 path from the root perms (cp0/ep0) to the boundary.
  // The per-level arrays used to be maintained at every P1 node (20
  // reads+writes per child); replaying once per G1 leaf is far cheaper
  // because leaves are a small fraction of the nodes.
  const mv = MV;
  let cpArr = call.cpA;
  let epArr = call.epA;
  for (let j = 0; j < 8; j++) cpArr[j] = call.cp0[j];
  for (let j = 0; j < 12; j++) epArr[j] = call.ep0[j];
  let cpB = call.cpB;
  let epB = call.epB;
  for (let d = 0; d < depth; d++) {
    const m = call.path[d];
    const mc = mv[m].cp;
    const me = mv[m].ep;
    for (let j = 0; j < 8; j++) cpB[j] = cpArr[mc[j]];
    for (let j = 0; j < 12; j++) epB[j] = epArr[me[j]];
    const tc = cpArr; cpArr = cpB; cpB = tc;
    const te = epArr; epArr = epB; epB = te;
  }
  const cp = encodePerm(cpArr);
  const ep8 = encodePerm(epArr.slice(0, 8));
  const mid = encodePerm(epArr.slice(8, 12).map((x) => x - 8));
  // Invariant guard (added 2026-12-01): tryTail is only ever called on a
  // genuine G1 state, so the boundary perms must be in range. If they are
  // not, the P1 path did not end in G1 and the P2 tables would return
  // `undefined`, which JS comparisons silently ignore -- that failure mode
  // once produced invalid solutions (tail-table slice-convention bug).
  // Fail loudly instead of trusting the bounds.
  if (cp >= 40320 || ep8 >= 40320 || mid >= 24) {
    throw new Error(`internal error: tryTail on non-G1 state (cp ${cp}, ep8 ${ep8}, mid ${mid})`);
  }
  const w0 = t.pCS[cp * 24 + mid];
  const w1 = t.pES[ep8 * 24 + mid];
  const w2 = t.crossCpEdgeSub[cp * 70 + t.at[ep8]];
  const w3 = t.crossEpCornerSub[ep8 * 70 + t.at[cp]];
  const w4 = t.cornerLookup(0, cp);
  let w = w0;
  if (w1 > w) w = w1;
  if (w2 > w) w = w2;
  if (w3 > w) w = w3;
  if (w4 > w) w = w4;
  const tailMax = Math.min(TAIL_MAX, subLimit(call) - depth);
  if (w > tailMax) return;
  call.p1Depth = depth;
  for (let p = w; p <= tailMax; p++) {
    if (dfsP2(call, cp, ep8, mid, p, 6, depth)) {
      call.p1Depth = -1;
      return; // minimal tail for this leaf
    }
  }
  call.p1Depth = -1;
}

// Phase-1 DFS: exact remaining depth `rem`, current P1 depth `depth`,
// cpCode = corner-permutation code at this node (maintained via cpMove18).
// Pruning is max(exP1, _n, xn) in frame 0, plus the corner total bound.
// NOTE (2026-12-01): a three-frame bound -- max of exP1 over the conjugate
// cubes -- was tried and REVERTED. It is invalid: exP1(conjugate) is the
// conjugate's distance to the STANDARD G1, but the remaining P1 moves must
// reach the ROTATED G1, an unrelated quantity; using it prunes valid paths
// (measured: i006's 16 became 19, i008's 17 became 19). The frame-1
// "bound" on rem reduces to exP1(frame 0) by conjugation invariance, so
// there is no free lunch here. See EVAL_REPORT.md.
function dfsP1(call: Call, tw: number, fl: number, sl: number, cpCode: number, rem: number, prevFace: number, depth: number): void {
  call.budget.tick();
  call.p1++;
  const t = call.t;
  const nIdx = tw * N_SLICE + sl;
  const xIdx = fl * N_SLICE + sl;
  const dN = t.pairTwistSlice[nIdx];
  const dX = t.pairFlipSlice[xIdx];
  // Pair bounds first: if they already exceed the remaining depth, the
  // exP1 lookup (canon + conj + fold + a scattered 134 MB read) is
  // provably irrelevant -- h = max(dN, dX, dE) > rem either way. Skipping
  // it on every pair-pruned node, with identical pruning decisions.
  let h = dN > dX ? dN : dX;
  if (h > rem) return;
  const dE = t.exP1Lookup(tw, fl, sl);
  if (dE > h) h = dE;
  if (h > rem) return;
  if (rem === 0) {
    tryTail(call, depth);
    return;
  }
  // Total-length bound from the corner table: the remaining moves
  // (P1 rest + tail) must solve the (corner perm, twist) pair, which takes
  // at least cornerLookup(twist, cp) moves however they are spent. This
  // uses the CURRENT twist (unlike qu-haku v2's Ln, which read twist 0
  // because C[w][0] was never maintained -- see DEEP_STUDY.md section 8.4).
  // subLimit depends only on ctx.best (opts are fixed per call) and best
  // only decreases, so cache it per call and recompute only when best
  // moved -- identical values to subLimit(call) at every node, without
  // the per-node function call and optional-chaining work.
  let sLim = call.slCache;
  if (call.ctx.best !== call.slBest) {
    call.slBest = call.ctx.best;
    sLim = call.slCache = subLimit(call);
  }
  if (depth + t.cornerLookup(tw, cpCode) > sLim) return;
  // Tail table (Q.M.L experiment, 2026-12-01): DISABLED after A/B.
  // The 5-step tail table replaced the last 5 P1 levels with a hash
  // lookup, but in this solver the P1 DFS is already strongly pruned
  // (corner bound + move-mask + pair tables), so the last 5 levels are
  // cheap and the table's per-word tryTail cost dominates: practice
  // 31.2s -> 35.5s, 8-set mean unchanged (817,798, identical lengths),
  // worst set 52.1s -> 81.1s. The table is still built (26ms, ~6.5MB)
  // in case a later experiment wants it, but dfsP1 no longer consults it.
  // See REPORT.md.
  let allowed = ALLOWED18[prevFace];
  if (dN === rem) allowed &= t.maskRe[nIdx];
  if (dX === rem) allowed &= t.maskSe[xIdx];
  if (rem === 1) allowed &= ~G1_MASK18; // last P1 step may not be a G1 move
  const twM = t.moves.twistMove;
  const flM = t.moves.flipMove;
  const slM = t.moves.sliceMove;
  const cpM18 = t.moves.cpMove18;
  for (let m = 0; m < 18; m++) {
    if ((allowed & (1 << m)) === 0) continue;
    call.path[depth] = m;
    dfsP1(
      call,
      twM[tw * 18 + m],
      flM[fl * 18 + m],
      slM[sl * 18 + m],
      cpM18[cpCode * 18 + m],
      rem - 1,
      moveFace(m),
      depth + 1,
    );
  }
}

// One view search: IDA* over P1 depths from the lower bound up to
// min(maxD1, live sub-limit). Returns "found" when first-mode stopped it.
function searchView(t: AllTables, ctx: SolveState, view: View, opts: CallOpts): boolean {
  const coords = coordsOf(view.cubie);
  const call: Call = {
    t,
    ctx,
    view,
    opts,
    budget: new Budget(opts.budget),
    p1: 0,
    p2: 0,
    slCache: 0,
    slBest: -1,
    p1Depth: -1,
    tw0: coords.twist,
    fl0: coords.flip,
    sl0: coords.slice,
    cp0: view.cubie.cp.slice(),
    ep0: view.cubie.ep.slice(),
    path: new Int16Array(32),
    cpA: new Array<number>(8),
    cpB: new Array<number>(8),
    epA: new Array<number>(12),
    epB: new Array<number>(12),
  };
  const h0 = Math.max(
    t.exP1Lookup(call.tw0, call.fl0, call.sl0),
    t.pairTwistSlice[call.tw0 * N_SLICE + call.sl0],
    t.pairFlipSlice[call.fl0 * N_SLICE + call.sl0],
  );
  const nodesBefore = call.budget.used;
  let found = false;
  try {
    const top = Math.min(opts.maxD1, subLimit(call));
    const startD = Math.max(h0, opts.minD1 ?? h0);
    for (let d = startD; d <= top; d++) {
      dfsP1(call, call.tw0, call.fl0, call.sl0, coords.cp, d, 6, 0);
      if (subLimit(call) < d + 1) break; // best shrank: deeper P1 cannot win
    }
  } catch (e) {
    if (e instanceof FoundFirst) found = true;
    else if (!(e instanceof BudgetAbort)) throw e;
  }
  const used = call.budget.used - nodesBefore;
  ctx.nodes += used;
  ctx.p1Nodes += call.p1;
  ctx.p2Nodes += call.p2;
  ctx.stageNodes[opts.stage] = (ctx.stageNodes[opts.stage] ?? 0) + used;
  ctx.stageCalls[opts.stage] = (ctx.stageCalls[opts.stage] ?? 0) + 1;
  return found;
}

// Exported for profiling / testing.
export { tailRound, suffixTailRound, searchView };

// ---------------------------------------------------------------- grafts
// Graft move sequences of length k with the same face pruning as the
// search (no same face twice running, one order per opposite pair).
// k == 1 yields all 18 moves (see the header note on T1).
// With opts.firstNonG1, the FIRST move is restricted to the 8 non-G1
// quarter-turns (T1): this is the suffix-graft enumeration (plongnb's rT),
// where the first move of the graft array is the one adjacent to the
// sub-solution.
export function* grafts(k: number, opts?: { firstNonG1?: boolean }): Generator<number[]> {
  const seq: number[] = new Array<number>(k);
  const ALL18: number[] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17];
  function* rec(pos: number, prevFace: number): Generator<number[]> {
    if (pos === k) {
      yield seq.slice();
      return;
    }
    const cand = opts?.firstNonG1 && pos === 0 ? T1_MOVES : ALL18;
    for (const m of cand) {
      const f = moveFace(m);
      if (prevFace < 6) {
        if (f === prevFace) continue;
        if (prevFace >= 3 && f === prevFace - 3) continue;
      }
      seq[pos] = m;
      yield* rec(pos + 1, f);
    }
  }
  yield* rec(0, 6);
}

/** Phase-1 lower bound h0 for a view cube (max of the exact table and the
 * two pair tables). Cheap: a coordinate parse plus three lookups. */
function h0Of(t: AllTables, view: View): number {
  const c = coordsOf(view.cubie);
  const e = t.exP1Lookup(c.twist, c.flip, c.slice);
  const n = t.pairTwistSlice[c.twist * N_SLICE + c.slice];
  const x = t.pairFlipSlice[c.flip * N_SLICE + c.slice];
  return e > n ? (e > x ? e : x) : (n > x ? n : x);
}

/** Is the graft's last move (the one adjacent to the sub-solution) a
 * non-G1 quarter-turn in this view's frame? The graft is applied to the
 * original cube, but the sub-solution is searched in the view frame, so
 * the junction move must be judged there: it is G1 in the view iff it is
 * a 180-degree move (G1 in every frame) or its face is one of the view's
 * U/D axis faces (faceMap[0] / faceMap[3], the original faces the view
 * puts on U/D). The 8 moves that pass are exactly T1 in the view frame.
 * Restricting the junction to these is what cuts the graft enumeration
 * (plongnb: 18x18x8 instead of 18x18x18 for tail3); it is lossless
 * within the graft+P1 <= 12 envelope (see tailMaxD1) because a G1
 * junction move re-splits across the boundary into a shorter graft with
 * P1+1. Note the restriction is per (graft, view) pair, not per graft:
 * the same last move can be G1 in one view and non-G1 in another. */
function junctionOk(lastMove: number, view: View): boolean {
  if (lastMove % 3 === 1) return false; // 180-degree move: G1 in every frame
  const f = moveFace(lastMove);
  return f !== view.faceMap[0] && f !== view.faceMap[3];
}

export interface TailRoundStats {
  grafts: number;
  pairs: number;
  h0Filtered: number;
  junctionFiltered: number;
  calls: number;
}

export interface TailRoundOpts {
  /** Apply the T1 junction restriction (default true). */
  junctionNonG1?: boolean;
  /** Cap the per-call maxD1 by tailMaxD1(k, live best) (default true). */
  schedule?: boolean;
  /** Stream pairs in enumeration order instead of bucketing by h0
   * (default false). Needed for k = 5: bucketing materialises ~1M grafts
   * before any search runs (~45 s); streaming pays enumeration as it goes
   * and stops early on a win or pool exhaustion. */
  stream?: boolean;
  statsOut?: TailRoundStats;
}

function tailRound(t: AllTables, ctx: SolveState, k: number, perCallBudget: number, callCap: number, maxD1: number, roundBudget: number, opts: TailRoundOpts = {}): number {
  // Returns the number of (graft, view) calls actually made (junction-
  // passing pairs, including ones the h0 pre-check then skips at 0 nodes
  // -- plongnb counts those in its call pool too).
  // Calls are ordered by their phase-1 lower bound h0 (ascending): a graft
  // whose view cube is already close to G1 is far more likely to yield a
  // short sub-solution, so the round's node budget is spent there first
  // instead of on the lexicographic graft order. The order is fully
  // deterministic, so the round is reproducible. Pairs with h0 > maxD1 can
  // never yield a sub-solution and are dropped before any search runs
  // (in stream mode the same check happens inside searchView, which spends
  // 0 nodes when h0 exceeds its top depth).
  // Memory: pairs are NOT stored as objects. Each graft contributes one
  // facelets string; each (graft, view) pair is a single integer
  // graftIdx*6+viewIdx filed into a bucket by its h0 (h0 <= 13, so the
  // buckets replace the sort). Storing full View objects here (364,500 of
  // them for k = 4/5) blew the 2 GB heap on the full practice run.
  const stage = "tail" + k;
  const useSchedule = opts.schedule !== false;
  const useJunction = opts.junctionNonG1 !== false;
  const md0 = useSchedule ? Math.min(maxD1, tailMaxD1(k, ctx.best)) : maxD1;
  const stats = opts.statsOut;
  const origCubie = parseFacelets(ctx.facelets);
  const nodes0 = ctx.nodes;
  let calls = 0;
  const stopped = (): boolean =>
    ctx.best <= 17 || calls >= callCap || ctx.nodes - nodes0 >= roundBudget;
  const doCall = (view: View, graft: number[]): void => {
    // Per-call depth cap follows the live best (plongnb evaluates its f()
    // per call the same way).
    const md = useSchedule ? Math.min(maxD1, tailMaxD1(k, ctx.best)) : maxD1;
    calls++;
    searchView(t, ctx, view, {
      maxD1: md,
      budget: perCallBudget,
      first: false,
      graft,
      maxLen: 31,
      stage,
    });
  };
  if (opts.stream) {
    // Graft-major streaming: build each graft's 6 views once, try its
    // pairs immediately. No buckets, no upfront enumeration cost.
    let graftsN = 0;
    let pairsN = 0;
    let h0F = 0;
    let jF = 0;
    for (const graft of grafts(k)) {
      if (stopped()) break;
      graftsN++;
      const grafted = cubieToFacelets(applyMoves(origCubie, graft));
      const views = buildViews(grafted);
      for (let v = 0; v < 6; v++) {
        if (stopped()) break;
        pairsN++;
        if (useJunction && !junctionOk(graft[k - 1], views[v])) { jF++; continue; }
        const h0 = h0Of(t, views[v]);
        const md = useSchedule ? Math.min(maxD1, tailMaxD1(k, ctx.best)) : maxD1;
        if (h0 > md) { h0F++; calls++; continue; }
        doCall(views[v], graft);
      }
    }
    if (stats) { stats.grafts = graftsN; stats.pairs = pairsN; stats.h0Filtered = h0F; stats.junctionFiltered = jF; stats.calls = calls; }
    return calls;
  }
  const graftedList: string[] = [];
  const graftMoves: number[][] = [];
  const buckets: number[][] = [];
  for (let h = 0; h <= md0; h++) buckets.push([]);
  let h0Filtered = 0;
  let junctionFiltered = 0;
  for (const graft of grafts(k)) {
    const grafted = cubieToFacelets(applyMoves(origCubie, graft));
    const graftIdx = graftedList.length;
    graftedList.push(grafted);
    graftMoves.push(graft);
    const views = buildViews(grafted);
    for (let v = 0; v < 6; v++) {
      if (useJunction && !junctionOk(graft[k - 1], views[v])) { junctionFiltered++; continue; }
      const h0 = h0Of(t, views[v]);
      if (h0 <= md0) buckets[h0].push(graftIdx * 6 + v);
      else h0Filtered++;
    }
  }
  if (stats) {
    stats.grafts = graftedList.length;
    stats.pairs = graftedList.length * 6;
    stats.h0Filtered = h0Filtered;
    stats.junctionFiltered = junctionFiltered;
    stats.calls = 0;
  }
  for (let h = 0; h <= md0; h++) {
    for (const code of buckets[h]) {
      if (stopped()) break;
      const graftIdx = (code / 6) | 0;
      doCall(buildOneView(graftedList[graftIdx], code % 6), graftMoves[graftIdx]);
    }
    if (stopped()) break;
  }
  if (stats) stats.calls = calls;
  return calls;
}

// ---------------------------------------------------------------- suffix grafts
// Suffix tail grafting (plongnb's rT, faithfully ported). The searched cube
// for a (view v, graft t) pair is BF0 = t . viewCube(v): the graft state
// left-multiplied onto the view cube. The sub-solution found there plus
// the graft, sub + t in the view frame, is a solution of the view cube
// (because sub solves t.v, so v.(sub.t) = v.sub.t = id -- checked
// empirically in test/probes/probe-suffix-verify.ts). The full solution is
// mapBack(sub + t, v).
//
// Why this instead of the prefix grafting above: the two formulations
// search DIFFERENT cube sets, and the suffix cubes have short P1
// decompositions where the prefix cubes need P1 = 11. Measured on i008:
// prefix tail3 with maxD1 = 9 finds nothing (1.9M nodes); suffix tail3
// finds the 17 at P1 = 8 (see probe-suffix-verify.ts). The prefix
// formulation needs P1 = 11 for the same win and costs ~113M nodes.
//
// Construction (cubie level, no facelets): BF0 = inv(applyMoves(
// views[v^1].cubie, reverse(t).map(moveInverse))). Proof: (t.v)^-1 =
// v^-1.t^-1, and views[v^1].cubie is v^-1 (same axis, inverse flag
// flipped), so applyMoves(that, t^-1 as a sequence) = v^-1.t^-1 and
// inverting gives t.v. The graft t is a VIEW-frame sequence; its first
// move t[0] (adjacent to the sub) is restricted to T1, as in plongnb.
// The restriction is lossless modulo budgets: if t[0] is G1 it can be
// absorbed into the tail, giving a (k-1)-suffix decomposition with the
// same P1, which the earlier round covers (its maxD1 is >= this round's).
function suffixTailRound(t: AllTables, ctx: SolveState, k: number, perCallBudget: number, callCap: number, maxD1: number, roundBudget: number, opts: TailRoundOpts = {}): number {
  const stage = "tail" + k;
  const useSchedule = opts.schedule !== false;
  const md0 = useSchedule ? Math.min(maxD1, tailMaxD1(k, ctx.best)) : maxD1;
  const stats = opts.statsOut;
  const views = buildViews(ctx.facelets);
  const nodes0 = ctx.nodes;
  let calls = 0;
  const stopped = (): boolean =>
    ctx.best <= 17 || calls >= callCap || ctx.nodes - nodes0 >= roundBudget;
  const doCall = (bf0View: View, graft: number[]): void => {
    const md = useSchedule ? Math.min(maxD1, tailMaxD1(k, ctx.best)) : maxD1;
    calls++;
    searchView(t, ctx, bf0View, {
      maxD1: md,
      budget: perCallBudget,
      first: false,
      graft: [],
      suffix: graft,
      maxLen: 31,
      stage,
    });
  };
  const bf0Of = (graft: number[], v: number): View => {
    const tInvSeq = graft.slice().reverse().map(moveInverse);
    const bf0 = inv(applyMoves(views[v ^ 1].cubie, tInvSeq));
    const base = views[v];
    return { cubie: bf0, faceMap: base.faceMap, inverse: base.inverse, axis: base.axis };
  };
  if (opts.stream) {
    let graftsN = 0;
    let pairsN = 0;
    let h0F = 0;
    for (const graft of grafts(k, { firstNonG1: true })) {
      if (stopped()) break;
      graftsN++;
      for (let v = 0; v < 6; v++) {
        if (stopped()) break;
        pairsN++;
        const bf0View = bf0Of(graft, v);
        const h0 = h0Of(t, bf0View);
        const md = useSchedule ? Math.min(maxD1, tailMaxD1(k, ctx.best)) : maxD1;
        if (h0 > md) { h0F++; calls++; continue; }
        doCall(bf0View, graft);
      }
    }
    if (stats) { stats.grafts = graftsN; stats.pairs = pairsN; stats.h0Filtered = h0F; stats.junctionFiltered = 0; stats.calls = calls; }
    return calls;
  }
  const graftMoves: number[][] = [];
  const buckets: number[][] = [];
  for (let h = 0; h <= md0; h++) buckets.push([]);
  let h0Filtered = 0;
  for (const graft of grafts(k, { firstNonG1: true })) {
    const graftIdx = graftMoves.length;
    graftMoves.push(graft);
    for (let v = 0; v < 6; v++) {
      const h0 = h0Of(t, bf0Of(graft, v));
      if (h0 <= md0) buckets[h0].push(graftIdx * 6 + v);
      else h0Filtered++;
    }
  }
  if (stats) {
    stats.grafts = graftMoves.length;
    stats.pairs = graftMoves.length * 6;
    stats.h0Filtered = h0Filtered;
    stats.junctionFiltered = 0;
    stats.calls = 0;
  }
  for (let h = 0; h <= md0; h++) {
    for (const code of buckets[h]) {
      if (stopped()) break;
      const graftIdx = (code / 6) | 0;
      const v = code % 6;
      doCall(bf0Of(graftMoves[graftIdx], v), graftMoves[graftIdx]);
    }
    if (stopped()) break;
  }
  if (stats) stats.calls = calls;
  return calls;
}

// ---------------------------------------------------------------- full solve
export function solveCube(t: AllTables, facelets: string, opts?: { tail5CallCap?: number; graftMaxD1?: number }): SolveState {
  const graftMaxD1 = opts?.graftMaxD1 ?? GRAFT_MAXD1;
  const ctx = newSolveState(facelets.trim());
  const views = buildViews(ctx.facelets);
  // Pass 1: first solution, P1 <= 11, 200k nodes per view.
  for (const view of views) {
    const found = searchView(t, ctx, view, {
      maxD1: PASS1_MAXD1, budget: PASS1_BUDGET, first: true, graft: [], maxLen: 31, stage: "pass1",
    });
    if (found || ctx.bestMoves) break;
  }
  // Fallback: original view only, P1 <= 13, total <= 26, 2M nodes.
  if (!ctx.bestMoves) {
    searchView(t, ctx, views[0], {
      maxD1: FALLBACK_MAXD1, budget: FALLBACK_BUDGET, first: true, graft: [], maxLen: FALLBACK_MAXLEN, stage: "fallback",
    });
  }
  if (!ctx.bestMoves) {
    throw new Error("no solution found (the fallback should always find one)");
  }
  // Pass 2: exhaustive shortening, P1 <= 12, 2M nodes per view.
  if (ctx.best > 15) {
    for (const view of views) {
      if (ctx.best <= 15) break;
      searchView(t, ctx, view, {
        maxD1: PASS2_MAXD1, budget: PASS2_BUDGET, first: false, graft: [], maxLen: 31, stage: "pass2",
      });
    }
  }
  // Pass 2b: single depth-13 phase-1 pass, only for problems still > 17.
  // (Measured: depth 13 finds i006's 16 directly, P1=13 tail=4, in 10.8M
  // nodes -- where depth 12 + tail grafting needed 550M nodes.)
  // OPT 2026-12-01: widening this to > 16 was TRIED and REVERTED. A/B
  // (OPT_REPORT.md): 13 start-at-17 problems cost ~170M nodes for a
  // single rescue (fc4 i010, 17->16, +6,994 on one set), worst-set time
  // 51.4s -> 57.3s (over the 55s bar); a per-view probe showed i010's 16
  // exists in view 2 only, so no cheap view subset keeps it.
  if (ctx.best > 17) {
    for (const view of views) {
      if (ctx.best <= 17) break;
      searchView(t, ctx, view, {
        maxD1: PASS2B_DEPTH, minD1: PASS2B_DEPTH, budget: PASS2B_BUDGET, first: false, graft: [], maxLen: 31, stage: "pass2b",
      });
    }
  }
  // Suffix tail grafting k = 1..4, only while best > 17. Rounds with a 0
  // budget are skipped entirely (before any graft enumeration).
  for (let k = 1; k <= 4; k++) {
    if (ctx.best <= 17) break;
    if (TAIL_ROUND_BUDGETS[k] <= 0) continue;
    suffixTailRound(t, ctx, k, TAIL_BUDGETS[k], Number.POSITIVE_INFINITY, graftMaxD1, TAIL_ROUND_BUDGETS[k]);
  }
  // Pass 2c lives in main.ts as a separate round AFTER tail5 (see
  // pass2cImprove below), not here: tail5 rescues several 19s far more
  // cheaply, so only the problems still >= 19 after tail5 should pay
  // for a depth-14 pass. Running it here wasted 15M nodes on each
  // tail5-rescuable 19 (fresh1 i002/i003, fc2 i007, fc4 i005) and pushed
  // fc1 to 59s and fc2 to 56.7s in the 15M-cap run.
  // Tail 5 is a separate round (shared call pool across problems); stream it.
  if (opts?.tail5CallCap !== undefined && opts.tail5CallCap > 0 && ctx.best > 17) {
    suffixTailRound(t, ctx, 5, TAIL_BUDGETS[5], opts.tail5CallCap, graftMaxD1, Number.POSITIVE_INFINITY, { stream: true });
  }
  if (!ctx.bestMoves || !verifySolution(ctx.facelets, ctx.bestMoves)) {
    throw new Error("final solution failed verification");
  }
  return ctx;
}

// Tail-5-only continuation for a state produced by solveCube (used by the
// driver after it knows how many problems are still > 17, so the shared
// 3.6M-call pool can be split fairly). Streams (no upfront bucketing:
// k = 5 has ~265k grafts) with the same schedule + junction restriction.
// nodeBudget caps the nodes this call may spend (the driver shares one
// TAIL5_NODE_BUDGET across the set's hard problems).
export function tail5Improve(t: AllTables, ctx: SolveState, callCap: number, graftMaxD1: number = GRAFT_MAXD1, nodeBudget: number = Number.POSITIVE_INFINITY): number {
  if (ctx.best <= 17 || callCap <= 0) return 0;
  return suffixTailRound(t, ctx, 5, TAIL_BUDGETS[5], callCap, graftMaxD1, nodeBudget, { stream: true });
}

// Pass-2c-only continuation for a state produced by solveCube, run by the
// driver AFTER the tail5 round (see the constants above for the cost
// evidence). Only problems still >= 19 after tail5 pay for a depth-14
// pass: tail5 rescues several 19s far more cheaply, and the ones it
// cannot rescue are exactly the ones this pass can win (fresh2 i005 and
// finalcheck1 i009, 19->16 in ~14.5M nodes each). The 15M per-problem cap
// is HARD (the per-view budget is the remaining cap); a full depth-14
// view costs ~18M, so in practice only view 0 is tried. Returns nodes
// spent. Views in index order.
export function pass2cImprove(t: AllTables, ctx: SolveState): number {
  if (ctx.best < 19) return 0;
  const nodes0 = ctx.nodes;
  const views = buildViews(ctx.facelets);
  for (const view of views) {
    if (ctx.best <= 17) break;
    if (ctx.nodes - nodes0 >= PASS2C_PROBLEM_CAP) break;
    const budget = Math.min(PASS2C_VIEW_BUDGET, PASS2C_PROBLEM_CAP - (ctx.nodes - nodes0));
    searchView(t, ctx, view, {
      maxD1: PASS2C_DEPTH, minD1: PASS2C_DEPTH, budget, first: false, graft: [], maxLen: 31, stage: "pass2c",
    });
  }
  return ctx.nodes - nodes0;
}
