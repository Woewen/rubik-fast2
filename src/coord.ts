// src/coord.ts — coordinates (twist/flip/slice/permutations/subsets)
// and their move tables. Written from scratch for this project.
//
// Conventions (Kociemba):
//   twist: co[0..6] base 3, co[7] is the check digit (sum == 0 mod 3).
//   flip:  eo[0..10] base 2, eo[11] is the check digit (sum == 0 mod 2).
//   slice: positions of the 4 middle edges (pieces FR,FL,BL,BR = 8..11)
//          among the 12 edge positions, combinatorial (binomial) code.
//   perm:  Lehmer (factorial) code of an 8- or 4-permutation.
//   subset: which 4 of 8 positions hold the pieces numbered < 4 (70 masks).

import { MV, G1_MOVES, type Cubie, solvedCubie } from "./model.ts";

export const N_TWIST = 2187;
export const N_FLIP = 2048;
export const N_SLICE = 495;
export const N_PERM8 = 40320;
export const N_PERM4 = 24;
export const N_SUBSET = 70;

const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880, 3628800, 39916800, 479001600];
export function cnk(n: number, k: number): number {
  if (k < 0 || k > n) return 0;
  if (k === 0 || k === n) return 1;
  let r = 1;
  for (let i = 0; i < k; i++) r = (r * (n - i)) / (i + 1);
  return Math.round(r);
}

// ---------------------------------------------------------------- twist/flip
export function encodeTwist(co: number[]): number {
  let t = 0;
  for (let i = 6; i >= 0; i--) t = t * 3 + co[i];
  return t;
}
export function decodeTwist(t: number): number[] {
  const co = new Array<number>(8).fill(0);
  let sum = 0;
  for (let i = 0; i < 7; i++) {
    co[i] = t % 3;
    t = (t / 3) | 0;
    sum += co[i];
  }
  co[7] = (3 - (sum % 3)) % 3;
  return co;
}
export function encodeFlip(eo: number[]): number {
  let f = 0;
  for (let i = 10; i >= 0; i--) f = f * 2 + eo[i];
  return f;
}
export function decodeFlip(f: number): number[] {
  const eo = new Array<number>(12).fill(0);
  let sum = 0;
  for (let i = 0; i < 11; i++) {
    eo[i] = f % 2;
    f = (f / 2) | 0;
    sum += eo[i];
  }
  eo[11] = sum % 2;
  return eo;
}

// ---------------------------------------------------------------- slice
// Combinatorial code with the Kociemba convention: the solved state has
// slice 0. Positions are counted from the back: with sorted positions
// p[0]<p[1]<p[2]<p[3], let q[j] = 11 - p[3-j] (sorted ascending);
// rank = sum_j C(q[j], j+1). So p = [8,9,10,11] (solved) gives rank 0.
export function encodeSlice(positions: number[]): number {
  let s = 0;
  for (let j = 0; j < 4; j++) s += cnk(11 - positions[3 - j], j + 1);
  return s;
}
export function decodeSlice(s: number): number[] {
  const q = new Array<number>(4);
  let rest = s;
  for (let k = 4; k >= 1; k--) {
    let p = k - 1;
    while (cnk(p + 1, k) <= rest) p++;
    q[k - 1] = p;
    rest -= cnk(p, k);
  }
  return [11 - q[3], 11 - q[2], 11 - q[1], 11 - q[0]];
}
export function sliceOfEp(ep: number[]): number {
  const pos: number[] = [];
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) pos.push(i);
  return encodeSlice(pos);
}

// ---------------------------------------------------------------- permutations
export function encodePerm(a: number[]): number {
  const n = a.length;
  const used = new Uint8Array(n);
  let code = 0;
  for (let i = 0; i < n; i++) {
    let c = 0;
    for (let j = 0; j < a[i]; j++) if (!used[j]) c++;
    code = code * (n - i) + c;
    used[a[i]] = 1;
  }
  return code;
}
export function decodePerm(code: number, n: number): number[] {
  const avail: number[] = [];
  for (let i = 0; i < n; i++) avail.push(i);
  const a = new Array<number>(n);
  let rest = code;
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const c = (rest / f) | 0;
    rest -= c * f;
    a[i] = avail.splice(c, 1)[0];
  }
  return a;
}

// ---------------------------------------------------------------- 4-subsets of 8
export const SUBSETS: number[] = [];
export const SUBSET_IDX = new Int16Array(256).fill(-1);
{
  for (let mask = 0; mask < 256; mask++) {
    let bits = 0;
    for (let i = 0; i < 8; i++) if ((mask >> i) & 1) bits++;
    if (bits === 4) {
      SUBSET_IDX[mask] = SUBSETS.length;
      SUBSETS.push(mask);
    }
  }
}
// Subset index of "positions of the elements numbered < 4" in an 8-perm.
export function subsetOfPerm(a: number[]): number {
  let mask = 0;
  for (let i = 0; i < 8; i++) if (a[i] < 4) mask |= 1 << i;
  return SUBSET_IDX[mask];
}

// ---------------------------------------------------------------- coordinates of a cubie
export function coordsOf(c: Cubie): {
  twist: number;
  flip: number;
  slice: number;
  cp: number;
  ep8: number;
  mid: number;
} {
  return {
    twist: encodeTwist(c.co),
    flip: encodeFlip(c.eo),
    slice: sliceOfEp(c.ep),
    cp: encodePerm(c.cp),
    ep8: encodePerm(c.ep.slice(0, 8)),
    mid: encodePerm(c.ep.slice(8, 12).map((x) => x - 8)),
  };
}

// ---------------------------------------------------------------- move tables
export interface MoveTables {
  twistMove: Uint16Array; // 2187 x 18
  flipMove: Uint16Array; // 2048 x 18
  sliceMove: Uint16Array; // 495 x 18
  cpMove18: Uint16Array; // 40320 x 18
  cpMove10: Uint16Array; // 40320 x 10 (G1)
  epMove10: Uint16Array; // 40320 x 10 (G1, first 8 edges)
  midMove: Uint16Array; // 24 x 10 (G1)
}

export function buildMoveTables(): MoveTables {
  // twist: newCo[i] = (co[MV[m].cp[i]] + MV[m].co[i]) % 3  (cp is identity)
  const twistMove = new Uint16Array(N_TWIST * 18);
  for (let t = 0; t < N_TWIST; t++) {
    const co = decodeTwist(t);
    for (let m = 0; m < 18; m++) {
      const mp = MV[m].cp;
      const mc = MV[m].co;
      const nc = new Array<number>(8);
      for (let i = 0; i < 8; i++) nc[i] = (co[mp[i]] + mc[i]) % 3;
      twistMove[t * 18 + m] = encodeTwist(nc);
    }
  }
  // flip: newEo[i] = eo[MV[m].ep[i]] ^ MV[m].eo[i]
  const flipMove = new Uint16Array(N_FLIP * 18);
  for (let f = 0; f < N_FLIP; f++) {
    const eo = decodeFlip(f);
    for (let m = 0; m < 18; m++) {
      const mp = MV[m].ep;
      const me = MV[m].eo;
      const ne = new Array<number>(12);
      for (let i = 0; i < 12; i++) ne[i] = eo[mp[i]] ^ me[i];
      flipMove[f * 18 + m] = encodeFlip(ne);
    }
  }
  // slice: newEp[i] = ep[MV[m].ep[i]]
  const sliceMove = new Uint16Array(N_SLICE * 18);
  for (let s = 0; s < N_SLICE; s++) {
    const pos = decodeSlice(s);
    const ep = new Array<number>(12);
    const inSlice = new Uint8Array(12);
    for (const p of pos) inSlice[p] = 1;
    let a = 0;
    let b = 8;
    for (let i = 0; i < 12; i++) ep[i] = inSlice[i] ? b++ : a++;
    for (let m = 0; m < 18; m++) {
      const me = MV[m].ep;
      const ne = new Array<number>(12);
      for (let i = 0; i < 12; i++) ne[i] = ep[me[i]];
      sliceMove[s * 18 + m] = sliceOfEp(ne);
    }
  }
  // corner perm, 18 moves: newCp[i] = cp[MV[m].cp[i]]
  const cpMove18 = new Uint16Array(N_PERM8 * 18);
  for (let p = 0; p < N_PERM8; p++) {
    const cp = decodePerm(p, 8);
    for (let m = 0; m < 18; m++) {
      const mc = MV[m].cp;
      const nc = new Array<number>(8);
      for (let i = 0; i < 8; i++) nc[i] = cp[mc[i]];
      cpMove18[p * 18 + m] = encodePerm(nc);
    }
  }
  // G1 tables (10 moves)
  const cpMove10 = new Uint16Array(N_PERM8 * 10);
  const epMove10 = new Uint16Array(N_PERM8 * 10);
  for (let p = 0; p < N_PERM8; p++) {
    const cp = decodePerm(p, 8);
    for (let g = 0; g < 10; g++) {
      const m = G1_MOVES[g];
      const mc = MV[m].cp;
      const nc = new Array<number>(8);
      for (let i = 0; i < 8; i++) nc[i] = cp[mc[i]];
      cpMove10[p * 10 + g] = encodePerm(nc);
    }
  }
  for (let p = 0; p < N_PERM8; p++) {
    const ep = decodePerm(p, 8);
    for (let g = 0; g < 10; g++) {
      const m = G1_MOVES[g];
      const me = MV[m].ep;
      const ne = new Array<number>(8);
      for (let i = 0; i < 8; i++) ne[i] = ep[me[i]];
      epMove10[p * 10 + g] = encodePerm(ne);
    }
  }
  const midMove = new Uint16Array(N_PERM4 * 10);
  for (let p = 0; p < N_PERM4; p++) {
    const mid = decodePerm(p, 4);
    for (let g = 0; g < 10; g++) {
      const m = G1_MOVES[g];
      const me = MV[m].ep;
      const nm = new Array<number>(4);
      for (let i = 0; i < 4; i++) nm[i] = mid[me[8 + i] - 8];
      midMove[p * 10 + g] = encodePerm(nm);
    }
  }
  return { twistMove, flipMove, sliceMove, cpMove18, cpMove10, epMove10, midMove };
}

// Cubie with a given (flip, slice) and everything else solved.
// Used to build orbit transitions.
export function cubieFromFlipSlice(flip: number, slice: number): Cubie {
  const c = solvedCubie();
  c.eo = decodeFlip(flip);
  const pos = decodeSlice(slice);
  const inSlice = new Uint8Array(12);
  for (const p of pos) inSlice[p] = 1;
  let a = 0;
  let b = 8;
  for (let i = 0; i < 12; i++) c.ep[i] = inSlice[i] ? b++ : a++;
  return c;
}
