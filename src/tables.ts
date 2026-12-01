// src/tables.ts — builds every pruning table used by the solver.
// Written from scratch for this project. No search lives here.
//
// Tables:
//   exP1   exact phase-1 distances on (flip,slice)-orbit x twist,
//          BFS to depth 8, second pass marks exact distance 9,
//          stabilizer fill copies each class distance to every twist
//          slot in its stabilizer orbit (plongnb convention),
//          everything else stored as 10 (unknown, >= 10).
//   corner exact (corner-perm-orbit x twist) distances, BFS to depth 12.
//   pCS/pES = It/Rt: (corner/edge perm x middle perm) BFS, 10 G1 moves.
//   _n / xn: (twist/flip x slice) BFS, 18 moves.
//   Mn / Un: cross PDBs (perm x other-side 4-subset) BFS, 10 G1 moves.
//   re / se / ce / ie: move-mask tables for _n / xn / It / Rt.
// Distances are stored EXACT (0..9 for exP1, 0..~19 elsewhere);
// 255 means "unreached by this BFS" (a pair that never occurs in a real
// cube state, hence never queried). Deterministic: no clock, no randomness.

import { MV, G1_MOVES, type Cubie } from "./model.ts";
import {
  N_FLIP, N_PERM4, N_PERM8, N_SLICE, N_SUBSET, N_TWIST, SUBSETS, SUBSET_IDX,
  buildMoveTables, coordsOf, cubieFromFlipSlice, decodePerm, encodeSlice, subsetOfPerm,
  type MoveTables,
} from "./coord.ts";
import {
  applyJointFlipSlice, buildConjTables, buildOrbitTransitions, buildStabilizerFolds, buildSymmetries,
  foldSpace, type ConjTables, type OrbitInfo, type Sym,
} from "./sym.ts";

export interface TableStats {
  exP1StabFilled: number; // non-canonical twist slots filled by the stabilizer fill
  cornerLayers: number[]; // corner table counts per depth 0..12
  cornerUnreached: number;
  cornerNonCanonical: number; // alias slots: non-min twists under stabilizer
  fsOrbits: number;
  cpOrbits: number;
  fsStabNontrivial: number;
  cpStabNontrivial: number;
  timesMs: Record<string, number>;
  peakRssMB: number;
}

export interface AllTables {
  moves: MoveTables;
  syms: Sym[];
  conj: ConjTables;
  fsOrbit: OrbitInfo;
  cpOrbit: OrbitInfo;
  exP1: Uint8Array;
  corner: Uint8Array;
  pCS: Uint8Array;
  pES: Uint8Array;
  pairTwistSlice: Uint8Array; // _n
  pairFlipSlice: Uint8Array; // xn
  pairCpMid: Uint8Array; // It == pCS (same table object)
  pairEpMid: Uint8Array; // Rt == pES (same table object)
  crossCpEdgeSub: Uint8Array; // Mn
  crossEpCornerSub: Uint8Array; // Un
  maskRe: Uint32Array;
  maskSe: Uint32Array;
  maskCe: Uint16Array;
  maskIe: Uint16Array;
  at: Uint16Array; // perm -> 4-subset index of elements < 4
  subMoveE: Uint16Array; // edge 4-subset x 10 G1 moves
  subMoveC: Uint16Array; // corner 4-subset x 10 G1 moves
  stats: TableStats;
  exP1Lookup: (twist: number, flip: number, slice: number) => number;
  cornerLookup: (twist: number, cp: number) => number;
}

// ---------------------------------------------------------------- tail table
// 5-step phase-1 tail table (yanxiaoxv's Q.M.L idea, reimplemented here on
// our own move tables). All 5-move words that reach G1 exactly on their
// last move, built backwards from the solved phase-1 coordinate
// (twist 0, flip 0, slice 0) and indexed by their starting coordinate
// key = (twist*2048 + flip)*495 + slice. When a phase-1 search has 5
// moves left it looks its coordinate up here instead of walking move by
// move: the last 5 levels dominate the search tree, and the table replaces
// them with a hash lookup plus one tryTail per word.
//
// Deliberate exclusions (same as the reference design):
//   * a word whose starting state is already in G1 is not stored (the
//     backward walk never stores a word whose final backward state is the
//     solved P1 coordinate); such a state is already tailed at a shorter
//     P1 depth by the outer IDA* loop, and the 5-move detours out of G1
//     and back are re-entry words the table does not cover;
//   * a word that passes through G1 before its last step is not stored
//     (the backward walk skips a move whose resulting state is solved P1).
// Both exclusions are completeness losses in principle (a winning
// solution whose P1 prefix re-enters G1 is missed); they are measured by
// the A/B runs, not assumed away. Verified by /tmp/probe-tailtable.ts:
// 256,592 words, all landing in G1 exactly at step 5 with a non-G1 last
// move, and the table's word set equals a brute-force enumeration on 140
// sampled non-G1 states.
export const TAIL_LEN = 5;
export const TAIL_CAP = 300000;
export const TAIL_HASH_BITS = 19;
export const TAIL_HASH_MASK = (1 << TAIL_HASH_BITS) - 1;

export interface TailTable {
  hashKey: Uint32Array; // key+1 per slot, 0 = empty (open addressing, linear probing)
  hashHead: Int32Array; // chain head per slot (index into tailNext/tailCode), 0 = none
  tailNext: Int32Array; // next index in the chain, 0 = end
  tailCode: Uint32Array; // packed word: 5 moves x 5 bits, LSB = first forward move
  count: number;
}

export function tailTableSlot(tt: TailTable, key: number): number {
  let h = Math.imul(key ^ (key >>> 16), 0x45d9f3b);
  h = (h ^ (h >>> 16)) & TAIL_HASH_MASK;
  while (tt.hashKey[h] !== 0 && tt.hashKey[h] !== key + 1) h = (h + 1) & TAIL_HASH_MASK;
  return h;
}

export function buildTailTable(moves: MoveTables): TailTable {
  const { twistMove, flipMove, sliceMove } = moves;
  const tt: TailTable = {
    hashKey: new Uint32Array(TAIL_HASH_MASK + 1),
    hashHead: new Int32Array(TAIL_HASH_MASK + 1),
    tailNext: new Int32Array(TAIL_CAP + 1),
    tailCode: new Uint32Array(TAIL_CAP + 1),
    count: 0,
  };
  const g1 = new Set(G1_MOVES);
  const rec = (t: number, f: number, s: number, depth: number, last: number, code: number): void => {
    if (depth === TAIL_LEN) {
      const key = (t * 2048 + f) * 495 + s;
      const slot = tailTableSlot(tt, key);
      tt.hashKey[slot] = key + 1;
      const idx = ++tt.count;
      if (idx > TAIL_CAP) throw new Error("tail table capacity exceeded");
      tt.tailNext[idx] = tt.hashHead[slot];
      tt.hashHead[slot] = idx;
      tt.tailCode[idx] = code;
      return;
    }
    for (let m = 0; m < 18; m++) {
      const face = (m / 3) | 0;
      if (face === last || face === last + 3) continue;
      if (depth === 0 && g1.has(m)) continue; // last forward move must be non-G1
      const inv = face * 3 + (2 - (m % 3));
      const nt = twistMove[t * 18 + inv];
      const nf = flipMove[f * 18 + inv];
      const ns = sliceMove[s * 18 + inv];
      if (nt === 0 && nf === 0 && ns === 0) continue; // would enter G1 before the last step
      rec(nt, nf, ns, depth + 1, face, (code << 5) | m);
    }
  };
  rec(0, 0, 0, 0, 6, 0);
  return tt;
}

// Generic BFS over a pair of coordinates. State = a*n2 + b.
// moveA/moveB are indexed [coord * nMoves + move]. Root defaults to 0.
export function bfsPair(
  n1: number,
  n2: number,
  nMoves: number,
  moveA: Uint16Array,
  moveB: Uint16Array,
): { dist: Uint8Array; layers: number[] } {
  const total = n1 * n2;
  const dist = new Uint8Array(total).fill(255);
  const queue = new Int32Array(total);
  dist[0] = 0;
  queue[0] = 0;
  let head = 0;
  let tail = 1;
  const layers: number[] = [1];
  while (head < tail) {
    const s = queue[head++];
    const d = dist[s];
    const a = (s / n2) | 0;
    const b = s - a * n2;
    const baseA = a * nMoves;
    const baseB = b * nMoves;
    for (let m = 0; m < nMoves; m++) {
      const ns = moveA[baseA + m] * n2 + moveB[baseB + m];
      if (dist[ns] === 255) {
        const nd = d + 1;
        dist[ns] = nd;
        if (layers[nd] === undefined) layers[nd] = 0;
        layers[nd]++;
        queue[tail++] = ns;
      }
    }
  }
  return { dist, layers };
}

export function buildMask(
  dist: Uint8Array,
  n1: number,
  n2: number,
  nMoves: number,
  moveA: Uint16Array,
  moveB: Uint16Array,
  wide: boolean,
): Uint16Array | Uint32Array {
  const total = n1 * n2;
  const out = wide ? new Uint32Array(total) : new Uint16Array(total);
  for (let s = 0; s < total; s++) {
    const d = dist[s];
    if (d === 0 || d === 255) continue;
    const a = (s / n2) | 0;
    const b = s - a * n2;
    const baseA = a * nMoves;
    const baseB = b * nMoves;
    let mask = 0;
    for (let m = 0; m < nMoves; m++) {
      const ns = moveA[baseA + m] * n2 + moveB[baseB + m];
      if (dist[ns] < d) mask |= 1 << m;
    }
    out[s] = mask;
  }
  return out;
}

// 4-subset move table: subset (of positions holding pieces numbered < 4)
// under a G1 move, for edges (isEdge=true) or corners (isEdge=false).
export function buildSubsetMove(isEdge: boolean): Uint16Array {
  const table = new Uint16Array(N_SUBSET * 10);
  const arr = new Array<number>(8);
  for (let sub = 0; sub < N_SUBSET; sub++) {
    const mask = SUBSETS[sub];
    let a = 0;
    let b = 4;
    for (let i = 0; i < 8; i++) arr[i] = (mask >> i) & 1 ? a++ : b++;
    for (let g = 0; g < 10; g++) {
      const perm = isEdge ? MV[G1_MOVES[g]].ep : MV[G1_MOVES[g]].cp;
      let nmask = 0;
      for (let i = 0; i < 8; i++) if (arr[perm[i]] < 4) nmask |= 1 << i;
      table[sub * 10 + g] = SUBSET_IDX[nmask];
    }
  }
  return table;
}

export function buildAtTable(): Uint16Array {
  const at = new Uint16Array(N_PERM8);
  for (let p = 0; p < N_PERM8; p++) at[p] = subsetOfPerm(decodePerm(p, 8));
  return at;
}

// Combined twist table: twMS[(twist*18 + move)*16 + sym]
// = twist after the move, then conjugated by the symmetry.
function buildTwMS(twistMove: Uint16Array, twC: Uint16Array): Uint16Array {
  const twMS = new Uint16Array(N_TWIST * 18 * 16);
  for (let t = 0; t < N_TWIST; t++) {
    for (let m = 0; m < 18; m++) {
      const t1 = twistMove[t * 18 + m];
      const base = (t * 18 + m) * 16;
      const baseC = t1 * 16;
      for (let s = 0; s < 16; s++) twMS[base + s] = twC[baseC + s];
    }
  }
  return twMS;
}

export function buildAllTables(log: (msg: string) => void): AllTables {
  const timesMs: Record<string, number> = {};
  const t0 = performance.now();
  const lap = (name: string): void => {
    timesMs[name] = performance.now() - t0;
  };

  log("building move tables...");
  const moves = buildMoveTables();
  lap("moveTables");

  log("building D4h symmetries + conjugation tables...");
  const syms = buildSymmetries();
  const conj = buildConjTables(syms);
  lap("symmetries");

  log("folding (flip,slice) orbits (joint action)...");
  const fsOrbit = foldSpace(N_FLIP * N_SLICE, (raw, s) => applyJointFlipSlice(raw, s, conj));
  if (fsOrbit.orbitCount !== 64430) {
    throw new Error(`(flip,slice) orbit count ${fsOrbit.orbitCount}, want 64430`);
  }
  log("folding corner-perm orbits...");
  const cpOrbit = foldSpace(N_PERM8, (raw, s) => conj.cpC[raw * 16 + s]);
  if (cpOrbit.orbitCount !== 2768) {
    throw new Error(`corner-perm orbit count ${cpOrbit.orbitCount}, want 2768`);
  }
  lap("orbits");

  log("building stabilizer folds + orbit transitions...");
  const foldsFS = buildStabilizerFolds(fsOrbit.orbitCount, fsOrbit.stabilizer, conj.twC);
  const foldsCP = buildStabilizerFolds(cpOrbit.orbitCount, cpOrbit.stabilizer, conj.twC);
  let fsStabNontrivial = 0;
  for (const f of foldsFS) if (f) fsStabNontrivial++;
  let cpStabNontrivial = 0;
  for (const f of foldsCP) if (f) cpStabNontrivial++;
  const transFS = buildOrbitTransitions(
    fsOrbit.orbitCount, fsOrbit.rep, fsOrbit.canon, 18,
    (repRaw, m) => {
      const flip = (repRaw / N_SLICE) | 0;
      const slice = repRaw - flip * N_SLICE;
      const c: Cubie = cubieFromFlipSlice(flip, slice);
      // Direct array computation of the moved (flip, slice):
      // newEp[i] = ep[MV[m].ep[i]], newEo[i] = eo[MV[m].ep[i]] ^ MV[m].eo[i].
      const me = MV[m].ep;
      const mo = MV[m].eo;
      const ne = new Array<number>(12);
      for (let i = 0; i < 12; i++) ne[i] = c.ep[me[i]];
      let nflip = 0;
      // flip coord: eo[0..10] base 2 (Horner from high to low)
      const neo = new Array<number>(12);
      for (let i = 0; i < 12; i++) neo[i] = c.eo[me[i]] ^ mo[i];
      for (let i = 10; i >= 0; i--) nflip = nflip * 2 + neo[i];
      // slice coord: positions of pieces >= 8 in ne (Kociemba convention).
      const pos: number[] = [];
      for (let i = 0; i < 12; i++) if (ne[i] >= 8) pos.push(i);
      const nslice = encodeSlice(pos);
      return nflip * N_SLICE + nslice;
    },
  );
  const transCP = buildOrbitTransitions(
    cpOrbit.orbitCount, cpOrbit.rep, cpOrbit.canon, 18,
    (repRaw, m) => {
      const cp = decodePerm(repRaw, 8);
      const mc = MV[m].cp;
      const nc = new Array<number>(8);
      for (let i = 0; i < 8; i++) nc[i] = cp[mc[i]];
      // encodePerm of nc
      let code = 0;
      const used = new Uint8Array(8);
      for (let i = 0; i < 8; i++) {
        let c = 0;
        for (let j = 0; j < nc[i]; j++) if (!used[j]) c++;
        code = code * (8 - i) + c;
        used[nc[i]] = 1;
      }
      return code;
    },
  );
  lap("transitions");

  log("building combined twist move+sym table...");
  const twMS = buildTwMS(moves.twistMove, conj.twC);
  lap("twMS");

  // ---------------------------------------------------------- exP1 BFS
  log("BFS exP1 (depth 8)...");
  const EX_N = fsOrbit.orbitCount * N_TWIST;
  const exP1 = new Uint8Array(EX_N).fill(255);
  exP1[0] = 0;
  const exQueue = new Int32Array(4_000_000);
  exQueue[0] = 0;
  let exHead = 0;
  let exTail = 1;
  const exLayers = [1, 0, 0, 0, 0, 0, 0, 0, 0];
  while (exHead < exTail) {
    const idx = exQueue[exHead++];
    const d = exP1[idx];
    if (d >= 8) continue;
    const o = (idx / N_TWIST) | 0;
    const tw = idx - o * N_TWIST;
    const base = o * 18;
    const twBase = tw * 288;
    for (let m = 0; m < 18; m++) {
      const packed = transFS[base + m];
      const o2 = packed >> 4;
      const s = packed & 15;
      let tw2 = twMS[twBase + m * 16 + s];
      const fold = foldsFS[o2];
      if (fold) tw2 = fold[tw2];
      const idx2 = o2 * N_TWIST + tw2;
      if (exP1[idx2] === 255) {
        const nd = d + 1;
        exP1[idx2] = nd;
        exLayers[nd]++;
        if (nd < 8) {
          if (exTail >= exQueue.length) throw new Error("exP1 BFS queue overflow");
          exQueue[exTail++] = idx2;
        }
      }
    }
  }
  lap("exP1-bfs8");

  // ------------------------------------------------- exP1 second pass: RESTORED (research)
  // Expand every depth-8 state; any still-unreached neighbor is at exact
  // distance 9. Single left-to-right scan is safe: we only expand slots
  // whose CURRENT value is 8, and we only write 9, so a slot written 9
  // is never expanded later in this pass.
  log("exP1 second pass (mark exact distance 9)...");
  let exP1Nine = 0;
  for (let idx = 0; idx < EX_N; idx++) {
    if (exP1[idx] !== 8) continue;
    const o = (idx / N_TWIST) | 0;
    const tw = idx - o * N_TWIST;
    const base = o * 18;
    const twBase = tw * 288;
    for (let m = 0; m < 18; m++) {
      const packed = transFS[base + m];
      const o2 = packed >> 4;
      const s = packed & 15;
      let tw2 = twMS[twBase + m * 16 + s];
      const fold = foldsFS[o2];
      if (fold) tw2 = fold[tw2];
      const idx2 = o2 * N_TWIST + tw2;
      if (exP1[idx2] === 255) {
        exP1[idx2] = 9;
        exP1Nine++;
      }
    }
  }
  lap("exP1-second-pass");
  // Stabilizer fill (plongnb convention). A folded state (orbit o,
  // canonical twist) denotes a whole D4h orbit of unfolded states, so
  // every twist in the stabilizer orbit of the canonical twist denotes
  // the SAME folded state and has the SAME true distance. The BFS above
  // only writes canonical slots, which leaves 2,268,630 non-canonical
  // slots counted as "unknown" and undercounts every layer from depth 4
  // on (465 vs 487 at depth 4, etc.). Copy each canonical slot's final
  // distance (0..9, or 255 for >= 10) to all twists in its stabilizer
  // orbit. This runs after the second pass, so it cannot change any
  // class distance; it only changes how slots are counted. Reading
  // exP1[base + c] is safe in a single pass: c is canonical
  // (fold[c] === c), so canonical slots are never overwritten.
  log("exP1 stabilizer fill (all twist slots in a stabilizer orbit share the class distance)...");
  let exP1StabFilled = 0;
  for (let o = 0; o < fsOrbit.orbitCount; o++) {
    const fold = foldsFS[o];
    if (!fold) continue;
    const base = o * N_TWIST;
    for (let t = 0; t < N_TWIST; t++) {
      const c = fold[t];
      if (c !== t) {
        exP1[base + t] = exP1[base + c];
        exP1StabFilled++;
      }
    }
  }
  lap("exP1-stab-fill");

  // (No 255 -> 9 conversion pass here, and no histogram -- speed round
  // 2026-12-01, Variant D.) The old code did a full 140.9M-slot pass to
  // convert unreached (255) slots to 9 and count the histogram (1.1s of
  // build, pure diagnostics). Instead the conversion is LAZY, inside
  // exP1Lookup below: a 255 slot reads as 9. That is the same admissible
  // bound (true distance >= 9), and the extra comparison costs ~nothing
  // next to the scattered 134 MB read it guards. The histogram is now
  // computed only by the test (which scans the table itself).
  lap("exP1-histogram");

  // ---------------------------------------------------------- corner table
  log("BFS corner table (depth 12)...");
  const CP_N = cpOrbit.orbitCount * N_TWIST;
  const corner = new Uint8Array(CP_N).fill(255);
  corner[0] = 0;
  const cpQueue = new Int32Array(CP_N);
  cpQueue[0] = 0;
  let cpHead = 0;
  let cpTail = 1;
  const cornerLayers: number[] = [1];
  while (cpHead < cpTail) {
    const idx = cpQueue[cpHead++];
    const d = corner[idx];
    if (d >= 12) continue;
    const o = (idx / N_TWIST) | 0;
    const tw = idx - o * N_TWIST;
    const base = o * 18;
    const twBase = tw * 288;
    for (let m = 0; m < 18; m++) {
      const packed = transCP[base + m];
      const o2 = packed >> 4;
      const s = packed & 15;
      let tw2 = twMS[twBase + m * 16 + s];
      const fold = foldsCP[o2];
      if (fold) tw2 = fold[tw2];
      const idx2 = o2 * N_TWIST + tw2;
      if (corner[idx2] === 255) {
        const nd = d + 1;
        corner[idx2] = nd;
        if (cornerLayers[nd] === undefined) cornerLayers[nd] = 0;
        cornerLayers[nd]++;
        cpQueue[cpTail++] = idx2;
      }
    }
  }
  let cornerUnreached = 0;
  for (let i = 0; i < CP_N; i++) if (corner[i] === 255) cornerUnreached++;
  // Non-canonical alias slots: in an orbit with a non-trivial stabilizer,
  // only the minimal twist of each stabilizer orbit is a genuine folded
  // state; the other twists are aliases that must NEVER be reached (the
  // lookup folds the twist first). The BFS must reach exactly the
  // genuine states, so unreached must equal the alias count.
  let cornerNonCanonical = 0;
  for (let o = 0; o < cpOrbit.orbitCount; o++) {
    const fold = foldsCP[o];
    if (!fold) continue;
    for (let t = 0; t < N_TWIST; t++) if (fold[t] !== t) cornerNonCanonical++;
  }
  if (cornerLayers[12] !== 0 && cornerLayers[12] !== undefined) {
    throw new Error(`corner table has ${cornerLayers[12]} states at depth 12, want 0`);
  }
  if (cornerUnreached !== cornerNonCanonical) {
    throw new Error(
      `corner table: ${cornerUnreached} unreached states, want exactly the ${cornerNonCanonical} non-canonical aliases`,
    );
  }
  for (let i = 0; i <= 12; i++) if (cornerLayers[i] === undefined) cornerLayers[i] = 0;
  lap("corner-table");

  // ---------------------------------------------------------- phase-2 + pair tables
  log("BFS phase-2 tables pCS/pES (= It/Rt)...");
  const pCS = bfsPair(N_PERM8, N_PERM4, 10, moves.cpMove10, moves.midMove).dist;
  const pES = bfsPair(N_PERM8, N_PERM4, 10, moves.epMove10, moves.midMove).dist;
  lap("phase2");

  log("BFS pair tables _n / xn...");
  const pairTwistSlice = bfsPair(N_TWIST, N_SLICE, 18, moves.twistMove, moves.sliceMove).dist;
  const pairFlipSlice = bfsPair(N_FLIP, N_SLICE, 18, moves.flipMove, moves.sliceMove).dist;
  lap("pair-p1");

  // Cross PDBs Mn / Un RESTORED (speed round 2026-12-01, Variant B
  // reverted): dropping them cost +5.65M nodes (+7% search, ~+1.4s) to
  // save 0.61s of build -- the Mn/Un bounds do real work in tryTail's
  // early exit and in dfsP2. Net loss, so they stay.
  log("building subset tables + cross PDBs Mn / Un...");
  const at = buildAtTable();
  const subMoveE = buildSubsetMove(true);
  const subMoveC = buildSubsetMove(false);
  const crossCpEdgeSub = bfsPair(N_PERM8, N_SUBSET, 10, moves.cpMove10, subMoveE).dist;
  const crossEpCornerSub = bfsPair(N_PERM8, N_SUBSET, 10, moves.epMove10, subMoveC).dist;
  lap("cross-pdb");

  log("building move-mask tables...");
  const maskRe = buildMask(pairTwistSlice, N_TWIST, N_SLICE, 18, moves.twistMove, moves.sliceMove, true) as Uint32Array;
  const maskSe = buildMask(pairFlipSlice, N_FLIP, N_SLICE, 18, moves.flipMove, moves.sliceMove, true) as Uint32Array;
  const maskCe = buildMask(pCS, N_PERM8, N_PERM4, 10, moves.cpMove10, moves.midMove, false) as Uint16Array;
  const maskIe = buildMask(pES, N_PERM8, N_PERM4, 10, moves.epMove10, moves.midMove, false) as Uint16Array;
  lap("masks");

  const exP1Lookup = (twist: number, flip: number, slice: number): number => {
    const c = fsOrbit.canon[flip * N_SLICE + slice];
    const o = c >> 4;
    const s = c & 15;
    let tw = conj.twC[twist * 16 + s];
    const fold = foldsFS[o];
    if (fold) tw = fold[tw];
    // Lazy 255 -> 10 (research, second pass restored): after the second
    // pass every unreached slot is at true distance >= 10.
    const v = exP1[o * N_TWIST + tw];
    return v === 255 ? 10 : v;
  };
  const cornerLookup = (twist: number, cp: number): number => {
    const c = cpOrbit.canon[cp];
    const o = c >> 4;
    const s = c & 15;
    let tw = conj.twC[twist * 16 + s];
    const fold = foldsCP[o];
    if (fold) tw = fold[tw];
    return corner[o * N_TWIST + tw];
  };

  // 5-step tail table REMOVED (speed round 2026-12-01): the Q.M.L A/B
  // showed querying it makes the solver SLOWER (practice 31.2s -> 35.5s,
  // worst set 52.1s -> 81.1s), so dfsP1 no longer consults it; building
  // it anyway cost 26ms and ~6.5MB for nothing. buildTailTable stays
  // exported above for experiments, but nothing builds it now.
  const peakRssMB = process.memoryUsage().rss / (1024 * 1024);
  const stats: TableStats = {
    exP1StabFilled,
    cornerLayers,
    cornerUnreached,
    cornerNonCanonical,
    fsOrbits: fsOrbit.orbitCount,
    cpOrbits: cpOrbit.orbitCount,
    fsStabNontrivial,
    cpStabNontrivial,
    timesMs,
    peakRssMB,
  };
  return {
    moves, syms, conj, fsOrbit, cpOrbit, exP1, corner, pCS, pES,
    pairTwistSlice, pairFlipSlice, pairCpMid: pCS, pairEpMid: pES,
    crossCpEdgeSub, crossEpCornerSub,
    maskRe, maskSe, maskCe, maskIe, at, subMoveE, subMoveC,
    stats, exP1Lookup, cornerLookup,
  };
}

// Re-export coordsOf for convenience of the test script.
export { coordsOf };
