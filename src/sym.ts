// src/sym.ts — D4h 16-element symmetry group, conjugation tables and
// orbit folding. Written from scratch for this project.
//
// The group is generated from three generators (as 3x3 integer matrices):
//   SU4: +90 deg rotation about the U axis (y)
//   SF2: 180 deg rotation about the F axis (z)
//   SLR: mirror x -> -x (determinant -1)
// Closure under composition gives 16 elements: the full D4h group that
// keeps the U/D axis as a set.
//
// ACTION (conjugation). A symmetry g acts on a cube state by relabelling
// faces: a move (face f, power p) becomes (face g(f), power p) for a
// rotation and (face g(f), power 4-p) for a mirror. On cubie arrays this
// is (rho = position permutation of g, dir = det g = +/-1):
//   newCp[i] = rhoC[ cp[ rhoCinv[i] ] ]
//   newCo[i] = dir * co[ rhoCinv[i] ]            (mod 3; no delta)
//   newEp[i] = rhoE[ ep[ rhoEinv[i] ] ]
//   newEo[i] = eo[ rhoEinv[i] ] ^ toggle(i)
// where toggle(i) is 0 unless g swaps the F/B axis with the R/L axis, in
// which case toggle(i) = sliceHas(rhoEinv[i]) ^ (rhoEinv[i] >= 8):
// whether the edge sitting at rhoEinv[i] is a middle-layer piece, xor
// whether that position is a middle-layer position. (A middle piece's
// primary F/B sticker lands on an R/L face under such a symmetry, so its
// flip, measured against the F/B convention, toggles exactly when piece
// type and position type disagree.) Hence the flip transfer is NOT a
// function of flip alone: (flip, slice) must be folded JOINTLY, with the
// toggle derived from the slice. This was verified empirically against
// move conjugation on random states (see test/test-tables.ts).
//
// NOTE on naive alternatives: the "move pieces" action
// (newCp[rho(p)] = cp[p], ...) does NOT preserve the cube group (it flips
// the corner/edge parity relation for 90-degree U rotations), and a
// mirrored facelet string is not even parseable as cubies (mirrors
// reverse corner chirality). Conjugation is the correct action.

import {
  CORNER_POS, EDGE_POS, MAT_ID, MV, NORMALS,
  matDet, matEq, matMul, matVec, mul, solvedCubie,
  type Cubie,
} from "./model.ts";
import {
  N_FLIP, N_PERM8, N_SLICE, N_TWIST, decodeFlip, decodePerm, decodeSlice,
  decodeTwist, encodeFlip, encodePerm, encodeSlice, encodeTwist,
} from "./coord.ts";

export interface Sym {
  mat: number[];
  det: number;
  dir: number; // +1 rotation, -1 mirror
  swap: boolean; // true iff g maps the F/B axis onto the R/L axis
  sigmaC: number[]; // 8: corner position -> corner position (rho)
  sigmaE: number[]; // 12: edge position -> edge position (rho)
  sigmaCInv: number[];
  sigmaEInv: number[];
}

const SU4 = [0, 0, 1, 0, 1, 0, -1, 0, 0]; // (x,y,z) -> (z,y,-x)
const SF2 = [-1, 0, 0, 0, -1, 0, 0, 0, 1]; // (x,y,z) -> (-x,-y,z)
const SLR = [-1, 0, 0, 0, 1, 0, 0, 0, 1]; // (x,y,z) -> (-x,y,z)

function posIndexC(p: [number, number, number]): number {
  for (let i = 0; i < 8; i++) {
    if (CORNER_POS[i][0] === p[0] && CORNER_POS[i][1] === p[1] && CORNER_POS[i][2] === p[2]) return i;
  }
  throw new Error("posIndexC: no corner at " + p);
}
function posIndexE(p: [number, number, number]): number {
  for (let i = 0; i < 12; i++) {
    if (EDGE_POS[i][0] === p[0] && EDGE_POS[i][1] === p[1] && EDGE_POS[i][2] === p[2]) return i;
  }
  throw new Error("posIndexE: no edge at " + p);
}
function invPerm(p: number[]): number[] {
  const q = new Array<number>(p.length);
  for (let i = 0; i < p.length; i++) q[p[i]] = i;
  return q;
}
function faceOfNormal(n: number[]): number {
  for (let f = 0; f < 6; f++) {
    if (NORMALS[f][0] === n[0] && NORMALS[f][1] === n[1] && NORMALS[f][2] === n[2]) return f;
  }
  throw new Error("faceOfNormal: no face for normal " + n);
}

// The move (face f, power p) conjugated by symmetry s.
export function conjMove(m: number, sym: Sym): number {
  const f = (m / 3) | 0;
  const p = m % 3;
  const nf = faceOfNormal(matVec(sym.mat, NORMALS[f]));
  const np = sym.det === 1 ? p : 2 - p;
  return nf * 3 + np;
}

export function buildSymmetries(): Sym[] {
  const mats: number[][] = [MAT_ID.slice()];
  const seen = new Set<string>([MAT_ID.join(",")]);
  let grew = true;
  const gens = [SU4, SF2, SLR];
  while (grew) {
    grew = false;
    for (const g of mats.slice()) {
      for (const gen of gens) {
        const h = matMul(gen, g);
        const key = h.join(",");
        if (!seen.has(key)) {
          seen.add(key);
          mats.push(h);
          grew = true;
        }
      }
    }
  }
  if (mats.length !== 16) throw new Error(`buildSymmetries: got ${mats.length} elements, want 16`);
  mats.sort((a, b) => {
    for (let i = 0; i < 9; i++) if (a[i] !== b[i]) return a[i] - b[i];
    return 0;
  });
  const syms: Sym[] = [];
  for (const m of mats) {
    const det = matDet(m);
    if (det !== 1 && det !== -1) throw new Error("buildSymmetries: bad determinant " + det);
    const sigmaC = new Array<number>(8);
    const sigmaE = new Array<number>(12);
    for (let i = 0; i < 8; i++) sigmaC[i] = posIndexC(matVec(m, CORNER_POS[i]));
    for (let i = 0; i < 12; i++) sigmaE[i] = posIndexE(matVec(m, EDGE_POS[i]));
    // swap: F normal (0,0,1) maps to a normal with |x| == 1.
    const fImg = matVec(m, NORMALS[2]);
    const swap = fImg[0] !== 0;
    syms.push({
      mat: m, det, dir: det, swap,
      sigmaC, sigmaE,
      sigmaCInv: invPerm(sigmaC), sigmaEInv: invPerm(sigmaE),
    });
  }
  let idIdx = -1;
  for (let i = 0; i < 16; i++) if (matEq(syms[i].mat, MAT_ID)) idIdx = i;
  if (idIdx < 0) throw new Error("buildSymmetries: no identity element");
  if (idIdx !== 0) {
    const tmp = syms[0];
    syms[0] = syms[idIdx];
    syms[idIdx] = tmp;
  }
  // Self-check: the conjugation action must agree with move conjugation
  // on every single move and every product of two moves.
  for (const s of syms) {
    for (let m = 0; m < 18; m++) {
      const got = applySymCubie(MV[m], s);
      const want = MV[conjMove(m, s)];
      if (!cubieEqLoose(got, want)) {
        throw new Error(`buildSymmetries: action mismatch on single move ${m}`);
      }
    }
    for (let a = 0; a < 18; a++) {
      for (let b = 0; b < 18; b++) {
        const c = mul(MV[b], MV[a]);
        const got = applySymCubie(c, s);
        let want = solvedCubie();
        want = mul(MV[conjMove(b, s)], mul(MV[conjMove(a, s)], want));
        if (!cubieEqLoose(got, want)) {
          throw new Error(`buildSymmetries: action mismatch on moves ${a},${b}`);
        }
      }
    }
  }
  return syms;
}

function cubieEqLoose(a: Cubie, b: Cubie): boolean {
  for (let i = 0; i < 8; i++) if (a.cp[i] !== b.cp[i] || a.co[i] !== b.co[i]) return false;
  for (let i = 0; i < 12; i++) if (a.ep[i] !== b.ep[i] || a.eo[i] !== b.eo[i]) return false;
  return true;
}

// Conjugation action of a symmetry on a cubie state.
export function applySymCubie(c: Cubie, s: Sym): Cubie {
  const cp = new Array<number>(8);
  const co = new Array<number>(8);
  const ep = new Array<number>(12);
  const eo = new Array<number>(12);
  for (let i = 0; i < 8; i++) {
    const p = s.sigmaCInv[i];
    cp[i] = s.sigmaC[c.cp[p]];
    let v = s.dir * c.co[p];
    v %= 3;
    if (v < 0) v += 3;
    co[i] = v;
  }
  for (let i = 0; i < 12; i++) {
    const p = s.sigmaEInv[i];
    ep[i] = s.sigmaE[c.ep[p]];
    let e = c.eo[p];
    if (s.swap) {
      const isMidPiece = c.ep[p] >= 8 ? 1 : 0;
      const isMidPos = p >= 8 ? 1 : 0;
      e ^= isMidPiece ^ isMidPos;
    }
    eo[i] = e;
  }
  return { cp, co, ep, eo };
}

// ---------------------------------------------------------------- conjugation tables
export interface ConjTables {
  twC: Uint16Array; // 2187 x 16: twist under conjugation (pure function)
  flP: Uint16Array; // 2048 x 16: flip bits permuted (WITHOUT the slice toggle)
  slC: Uint16Array; // 495 x 16: slice positions permuted by sigma
  cpC: Uint16Array; // 40320 x 16: corner perm under conjugation (pure)
  sliceMask12: Uint16Array; // 495: 12-bit mask of the slice positions
  swap: Uint8Array; // 16: swap flag per symmetry
}

export function buildConjTables(syms: Sym[]): ConjTables {
  const twC = new Uint16Array(N_TWIST * 16);
  for (let t = 0; t < N_TWIST; t++) {
    const co = decodeTwist(t);
    for (let s = 0; s < 16; s++) {
      const sym = syms[s];
      const nc = new Array<number>(8);
      for (let i = 0; i < 8; i++) {
        let v = sym.dir * co[sym.sigmaCInv[i]];
        v %= 3;
        if (v < 0) v += 3;
        nc[i] = v;
      }
      twC[t * 16 + s] = encodeTwist(nc);
    }
  }
  const flP = new Uint16Array(N_FLIP * 16);
  for (let f = 0; f < N_FLIP; f++) {
    const eo = decodeFlip(f);
    for (let s = 0; s < 16; s++) {
      const sym = syms[s];
      const ne = new Array<number>(12);
      for (let i = 0; i < 12; i++) ne[i] = eo[sym.sigmaEInv[i]];
      flP[f * 16 + s] = encodeFlip(ne);
    }
  }
  const slC = new Uint16Array(N_SLICE * 16);
  const sliceMask12 = new Uint16Array(N_SLICE);
  for (let s0 = 0; s0 < N_SLICE; s0++) {
    const pos = decodeSlice(s0);
    let mask = 0;
    for (const p of pos) mask |= 1 << p;
    sliceMask12[s0] = mask;
    for (let s = 0; s < 16; s++) {
      const sym = syms[s];
      const np = pos.map((p) => sym.sigmaE[p]).sort((a, b) => a - b);
      slC[s0 * 16 + s] = encodeSlice(np);
    }
  }
  const cpC = new Uint16Array(N_PERM8 * 16);
  for (let p = 0; p < N_PERM8; p++) {
    const cp = decodePerm(p, 8);
    for (let s = 0; s < 16; s++) {
      const sym = syms[s];
      const nc = new Array<number>(8);
      for (let i = 0; i < 8; i++) nc[i] = sym.sigmaC[cp[sym.sigmaCInv[i]]];
      cpC[p * 16 + s] = encodePerm(nc);
    }
  }
  const swap = new Uint8Array(16);
  for (let s = 0; s < 16; s++) swap[s] = syms[s].swap ? 1 : 0;
  return { twC, flP, slC, cpC, sliceMask12, swap };
}

// Joint action on a (flip, slice) raw state (raw = flip*495 + slice).
// The flip transfer needs the slice (toggle), so this cannot be split.
export function applyJointFlipSlice(raw: number, s: number, conj: ConjTables): number {
  const flip = (raw / N_SLICE) | 0;
  const slice = raw - flip * N_SLICE;
  const newSlice = conj.slC[slice * 16 + s];
  let newFlip = conj.flP[flip * 16 + s];
  if (conj.swap[s]) {
    // toggle mask over positions 0..10 (flip coordinate bits):
    // sliceMask12[newSlice] ^ 0xF00 (middle positions), low 11 bits.
    newFlip ^= (conj.sliceMask12[newSlice] ^ 0xf00) & 0x7ff;
  }
  return newFlip * N_SLICE + newSlice;
}

// ---------------------------------------------------------------- orbit folding
export interface OrbitInfo {
  canon: Int32Array; // raw -> orbit*16 + sym taking raw to its representative
  rep: Int32Array; // orbit -> representative raw state
  stabilizer: Uint32Array; // orbit -> bitmask of syms fixing the representative
  orbitCount: number;
}

export function foldSpace(size: number, apply: (raw: number, s: number) => number): OrbitInfo {
  const orbitOf = new Int32Array(size).fill(-1);
  const repList: number[] = [];
  const stabList: number[] = [];
  const images = new Array<number>(16);
  for (let raw = 0; raw < size; raw++) {
    if (orbitOf[raw] >= 0) continue;
    for (let s = 0; s < 16; s++) images[s] = apply(raw, s);
    let repRaw = images[0];
    for (let s = 1; s < 16; s++) if (images[s] < repRaw) repRaw = images[s];
    const orbit = repList.length;
    repList.push(repRaw);
    for (let s = 0; s < 16; s++) orbitOf[images[s]] = orbit;
    let stab = 0;
    for (let s = 0; s < 16; s++) if (apply(repRaw, s) === repRaw) stab |= 1 << s;
    stabList.push(stab);
  }
  const orbitCount = repList.length;
  const rep = Int32Array.from(repList);
  const stabilizer = Uint32Array.from(stabList);
  const canon = new Int32Array(size);
  for (let raw = 0; raw < size; raw++) {
    const o = orbitOf[raw];
    const r = rep[o];
    let sFound = -1;
    for (let s = 0; s < 16; s++) {
      if (apply(raw, s) === r) {
        sFound = s;
        break;
      }
    }
    if (sFound < 0) throw new Error(`foldSpace: no symmetry takes ${raw} to rep ${r}`);
    canon[raw] = o * 16 + sFound;
  }
  return { canon, rep, stabilizer, orbitCount };
}

// Orbit transition table: for each orbit representative and each move,
// the (orbit, sym) of the moved state, packed as orbit*16 + sym.
// moveFn(repRaw, move) must return the raw state after the move.
export function buildOrbitTransitions(
  orbitCount: number,
  rep: Int32Array,
  canon: Int32Array,
  nMoves: number,
  moveFn: (repRaw: number, move: number) => number,
): Int32Array {
  const trans = new Int32Array(orbitCount * nMoves);
  for (let o = 0; o < orbitCount; o++) {
    for (let m = 0; m < nMoves; m++) {
      trans[o * nMoves + m] = canon[moveFn(rep[o], m)];
    }
  }
  return trans;
}

// Stabilizer twist folding: for each orbit with a non-trivial stabilizer,
// fold[orbit] maps a twist to the smallest twist in its stabilizer orbit.
// Returns an array indexed by orbit, null where the stabilizer is trivial.
export function buildStabilizerFolds(
  orbitCount: number,
  stabilizer: Uint32Array,
  twC: Uint16Array,
): (Uint16Array | null)[] {
  const folds: (Uint16Array | null)[] = new Array(orbitCount).fill(null);
  for (let o = 0; o < orbitCount; o++) {
    const stab = stabilizer[o];
    if (stab === 1) continue; // only the identity fixes the rep
    const fold = new Uint16Array(N_TWIST);
    for (let t = 0; t < N_TWIST; t++) {
      let best = t;
      for (let s = 0; s < 16; s++) {
        if ((stab >> s) & 1) {
          const v = twC[t * 16 + s];
          if (v < best) best = v;
        }
      }
      fold[t] = best;
    }
    folds[o] = fold;
  }
  return folds;
}
