// src/model.ts — cubie model of the 3x3 cube.
//
// Written from scratch for this project. The 18 moves are DERIVED from
// 3D geometry (rotate the stickers of one layer), never hand-typed as
// permutation tables. Facelet order is the Kociemba order:
// faces U,R,F,D,L,B, each face row-major with the layout fixed by the
// UP/RIGHT vectors below (verified against the standard corner names
// U1=UBL, R1=URF, F1=UFL, D1=DFL, L1=UBL, B1=UBR).
//
// A cubie state is { cp, co, ep, eo }:
//   cp[i] = corner piece at corner position i, co[i] = its twist (0..2)
//   ep[i] = edge piece at edge position i,   eo[i] = its flip (0/1)
// Positions (Kociemba order):
//   corners: URF UFL ULB UBR DFR DLF DBL DRB
//   edges:   UR UF UL UB DR DF DL DB FR FL BL BR
// Composition mul(a, b) applies b FIRST, then a.

export const FACE_LETTERS = "URFDLB";
export const NUM_MOVES = 18;
// G1 moves: U/D any power, R/L/F/B 180 degrees (move indices into MV).
export const G1_MOVES = [0, 1, 2, 9, 10, 11, 4, 7, 13, 16];

export interface Cubie {
  cp: number[];
  co: number[];
  ep: number[];
  eo: number[];
}

// ---------------------------------------------------------------- geometry
type Vec = [number, number, number];
type Mat = number[]; // 3x3 row-major

export const NORMALS: Vec[] = [
  [0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0], [0, 0, -1],
];
// "Up" and "right" direction of each face, as seen looking at that face
// from outside with the cube in the standard orientation.
const UPS: Vec[] = [
  [0, 0, -1], [0, 1, 0], [0, 1, 0], [0, 0, 1], [0, 1, 0], [0, 1, 0],
];
const RIGHTS: Vec[] = [
  [1, 0, 0], [0, 0, -1], [1, 0, 0], [1, 0, 0], [0, 0, 1], [-1, 0, 0],
];

export function dot3(a: Vec, b: Vec): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
export function cross3(a: Vec, b: Vec): Vec {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}
export function matVec(m: Mat, v: Vec): Vec {
  return [
    m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
    m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
    m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
  ];
}
export function matMul(a: Mat, b: Mat): Mat {
  // (a*b) * v = a * (b * v): apply b first, then a.
  const o = new Array<number>(9);
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      o[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
    }
  }
  return o;
}
export function matDet(m: Mat): number {
  return (
    m[0] * (m[4] * m[8] - m[5] * m[7]) -
    m[1] * (m[3] * m[8] - m[5] * m[6]) +
    m[2] * (m[3] * m[7] - m[4] * m[6])
  );
}
export function matEq(a: Mat, b: Mat): boolean {
  for (let i = 0; i < 9; i++) if (a[i] !== b[i]) return false;
  return true;
}
export const MAT_ID: Mat = [1, 0, 0, 0, 1, 0, 0, 0, 1];

// 90-degree clockwise rotation about `axis`, seen from outside looking
// along +axis towards the origin: v' = axis*(axis.v) - (axis x v).
export function rot90cw(v: Vec, axis: Vec): Vec {
  const cr = cross3(axis, v);
  const d = dot3(axis, v);
  return [axis[0] * d - cr[0], axis[1] * d - cr[1], axis[2] * d - cr[2]];
}

// Sticker geometry: sticker i has a 3D position and an outward normal.
export const STICKER_POS: Vec[] = [];
export const STICKER_NOR: Vec[] = [];
export function stickerIndex(pos: Vec, face: number): number {
  const row = 1 - dot3(pos, UPS[face]);
  const col = 1 + dot3(pos, RIGHTS[face]);
  return face * 9 + row * 3 + col;
}
{
  for (let f = 0; f < 6; f++) {
    for (let a = -1; a <= 1; a++) {
      for (let b = -1; b <= 1; b++) {
        const pos: Vec = [
          NORMALS[f][0] + a * UPS[f][0] + b * RIGHTS[f][0],
          NORMALS[f][1] + a * UPS[f][1] + b * RIGHTS[f][1],
          NORMALS[f][2] + a * UPS[f][2] + b * RIGHTS[f][2],
        ];
        const idx = stickerIndex(pos, f);
        STICKER_POS[idx] = pos;
        STICKER_NOR[idx] = NORMALS[f];
      }
    }
  }
}

// Permute a 54-char facelet string by a 3x3 integer matrix (a symmetry or
// a rotation): sticker i (position p, normal n) moves to (M p, M n).
export function transformFacelets(s: string, m: Mat): string {
  const out = new Array<string>(54);
  for (let i = 0; i < 54; i++) {
    const p2 = matVec(m, STICKER_POS[i]);
    const n2 = matVec(m, STICKER_NOR[i]);
    let face = -1;
    for (let f = 0; f < 6; f++) {
      if (NORMALS[f][0] === n2[0] && NORMALS[f][1] === n2[1] && NORMALS[f][2] === n2[2]) {
        face = f;
        break;
      }
    }
    if (face < 0) throw new Error("transformFacelets: bad normal");
    out[stickerIndex(p2, face)] = s[i];
  }
  return out.join("");
}

// ---------------------------------------------------------------- cubies
export const CORNER_POS: Vec[] = [
  [1, 1, 1], [-1, 1, 1], [-1, 1, -1], [1, 1, -1],
  [1, -1, 1], [-1, -1, 1], [-1, -1, -1], [1, -1, -1],
];
export const CORNER_FACES: number[][] = [
  [0, 1, 2], [0, 2, 4], [0, 4, 5], [0, 5, 1],
  [3, 2, 1], [3, 4, 2], [3, 5, 4], [3, 1, 5],
];
export const CORNER_NAMES = ["URF", "UFL", "ULB", "UBR", "DFR", "DLF", "DBL", "DRB"];
export const EDGE_POS: Vec[] = [
  [1, 1, 0], [0, 1, 1], [-1, 1, 0], [0, 1, -1],
  [1, -1, 0], [0, -1, 1], [-1, -1, 0], [0, -1, -1],
  [1, 0, 1], [-1, 0, 1], [-1, 0, -1], [1, 0, -1],
];
export const EDGE_FACES: number[][] = [
  [0, 1], [0, 2], [0, 4], [0, 5],
  [3, 1], [3, 2], [3, 4], [3, 5],
  [2, 1], [2, 4], [5, 4], [5, 1],
];
export const EDGE_NAMES = ["UR", "UF", "UL", "UB", "DR", "DF", "DL", "DB", "FR", "FL", "BL", "BR"];

function rotations(name: string): string[] {
  const out: string[] = [];
  for (let i = 0; i < name.length; i++) out.push(name.slice(i) + name.slice(0, i));
  return out;
}
const CORNER_MAP = new Map<string, [number, number]>();
const EDGE_MAP = new Map<string, [number, number]>();
{
  CORNER_NAMES.forEach((nm, piece) => {
    rotations(nm).forEach((r, ori) => CORNER_MAP.set(r, [piece, ori]));
  });
  EDGE_NAMES.forEach((nm, piece) => {
    rotations(nm).forEach((r, ori) => EDGE_MAP.set(r, [piece, ori]));
  });
}

export function solvedCubie(): Cubie {
  return {
    cp: [0, 1, 2, 3, 4, 5, 6, 7],
    co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  };
}
export const SOLVED_FACELETS = "UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB";

export function isSolved(c: Cubie): boolean {
  for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  return true;
}

export function parseFacelets(s: string): Cubie {
  if (s.length !== 54) throw new Error(`parseFacelets: length ${s.length}, want 54`);
  const counts = [0, 0, 0, 0, 0, 0];
  for (let i = 0; i < 54; i++) {
    const f = FACE_LETTERS.indexOf(s[i]);
    if (f < 0) throw new Error(`parseFacelets: bad letter '${s[i]}' at ${i}`);
    counts[f]++;
  }
  for (let f = 0; f < 6; f++) {
    if (counts[f] !== 9) throw new Error(`parseFacelets: face ${FACE_LETTERS[f]} appears ${counts[f]} times, want 9`);
  }
  const cp = new Array<number>(8);
  const co = new Array<number>(8);
  const ep = new Array<number>(12);
  const eo = new Array<number>(12);
  for (let i = 0; i < 8; i++) {
    let key = "";
    for (let k = 0; k < 3; k++) {
      key += s[stickerIndex(CORNER_POS[i], CORNER_FACES[i][k])];
    }
    const hit = CORNER_MAP.get(key);
    if (!hit) throw new Error(`parseFacelets: invalid corner at position ${i}: '${key}'`);
    cp[i] = hit[0];
    co[i] = hit[1];
  }
  for (let i = 0; i < 12; i++) {
    let key = "";
    for (let k = 0; k < 2; k++) {
      key += s[stickerIndex(EDGE_POS[i], EDGE_FACES[i][k])];
    }
    const hit = EDGE_MAP.get(key);
    if (!hit) throw new Error(`parseFacelets: invalid edge at position ${i}: '${key}'`);
    ep[i] = hit[0];
    eo[i] = hit[1];
  }
  // Parity / orientation-sum checks: each piece exactly once is implied
  // by the maps above only if the multiset is right; check sums and parity.
  let coSum = 0;
  for (let i = 0; i < 8; i++) coSum += co[i];
  if (coSum % 3 !== 0) throw new Error("parseFacelets: corner twist sum not 0 mod 3");
  let eoSum = 0;
  for (let i = 0; i < 12; i++) eoSum += eo[i];
  if (eoSum % 2 !== 0) throw new Error("parseFacelets: edge flip sum not 0 mod 2");
  if (permParity(cp) !== permParity(ep)) {
    throw new Error("parseFacelets: corner/edge permutation parity mismatch");
  }
  return { cp, co, ep, eo };
}

export function permParity(p: number[]): number {
  let inv = 0;
  for (let i = 0; i < p.length; i++) {
    for (let j = i + 1; j < p.length; j++) if (p[i] > p[j]) inv++;
  }
  return inv % 2;
}

export function cubieToFacelets(c: Cubie): string {
  // Centers never move: start from the solved string, overwrite cubies.
  const out = SOLVED_FACELETS.split("");
  for (let i = 0; i < 8; i++) {
    const name = CORNER_NAMES[c.cp[i]];
    const ori = c.co[i];
    for (let k = 0; k < 3; k++) {
      out[stickerIndex(CORNER_POS[i], CORNER_FACES[i][k])] = name[(k + ori) % 3];
    }
  }
  for (let i = 0; i < 12; i++) {
    const name = EDGE_NAMES[c.ep[i]];
    const ori = c.eo[i];
    for (let k = 0; k < 2; k++) {
      out[stickerIndex(EDGE_POS[i], EDGE_FACES[i][k])] = name[(k + ori) % 2];
    }
  }
  return out.join("");
}

// mul(a, b): apply b FIRST, then a. Verified against facelet ground
// truth (rotate the layer's stickers and parse): mul(MV[m], C) is
// exactly "do C, then move m".
//   cp'[i] = b.cp[a.cp[i]],  co'[i] = (b.co[a.cp[i]] + a.co[i]) % 3
//   ep'[i] = b.ep[a.ep[i]],  eo'[i] = b.eo[a.ep[i]] ^ a.eo[i]
// (The move's orientation delta is indexed by the destination position;
// the state's orientation is indexed by the piece the move brings in.)
export function mul(a: Cubie, b: Cubie): Cubie {
  const cp = new Array<number>(8);
  const co = new Array<number>(8);
  const ep = new Array<number>(12);
  const eo = new Array<number>(12);
  for (let i = 0; i < 8; i++) {
    cp[i] = b.cp[a.cp[i]];
    co[i] = (b.co[a.cp[i]] + a.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    ep[i] = b.ep[a.ep[i]];
    eo[i] = b.eo[a.ep[i]] ^ a.eo[i];
  }
  return { cp, co, ep, eo };
}

export function inv(c: Cubie): Cubie {
  const cp = new Array<number>(8);
  const co = new Array<number>(8);
  const ep = new Array<number>(12);
  const eo = new Array<number>(12);
  for (let i = 0; i < 8; i++) {
    cp[c.cp[i]] = i;
    co[c.cp[i]] = (3 - c.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    ep[c.ep[i]] = i;
    eo[c.ep[i]] = c.eo[i];
  }
  return { cp, co, ep, eo };
}

export function cubieEq(a: Cubie, b: Cubie): boolean {
  for (let i = 0; i < 8; i++) if (a.cp[i] !== b.cp[i] || a.co[i] !== b.co[i]) return false;
  for (let i = 0; i < 12; i++) if (a.ep[i] !== b.ep[i] || a.eo[i] !== b.eo[i]) return false;
  return true;
}

// ---------------------------------------------------------------- moves
// Rotate the facelet string of one layer: stickers whose position lies on
// the face's plane (dot(pos, axis) == 1) are rotated `power` times by 90
// degrees clockwise seen from outside that face.
function rotateLayerString(s: string, face: number, power: number): string {
  const axis = NORMALS[face];
  const out = s.split("");
  for (let i = 0; i < 54; i++) {
    const pos = STICKER_POS[i];
    if (dot3(pos, axis) !== 1) continue;
    let p: Vec = pos;
    let n: Vec = STICKER_NOR[i];
    for (let k = 0; k < power; k++) {
      p = rot90cw(p, axis);
      n = rot90cw(n, axis);
    }
    let nf = -1;
    for (let f = 0; f < 6; f++) {
      if (NORMALS[f][0] === n[0] && NORMALS[f][1] === n[1] && NORMALS[f][2] === n[2]) {
        nf = f;
        break;
      }
    }
    out[stickerIndex(p, nf)] = s[i];
  }
  return out.join("");
}

export const MV: Cubie[] = [];
{
  for (let f = 0; f < 6; f++) {
    for (let p = 1; p <= 3; p++) {
      MV.push(parseFacelets(rotateLayerString(SOLVED_FACELETS, f, p)));
    }
  }
}

export function moveFace(m: number): number {
  return (m / 3) | 0;
}
export function movePower(m: number): number {
  return (m % 3) + 1;
}
export function moveInverse(m: number): number {
  return m - (m % 3) + (2 - (m % 3));
}
export function moveName(m: number): string {
  const suffix = ["", "2", "'"][m % 3];
  return FACE_LETTERS[(m / 3) | 0] + suffix;
}
export function moveFromName(name: string): number {
  const f = FACE_LETTERS.indexOf(name[0]);
  if (f < 0) throw new Error(`bad move name '${name}'`);
  const p = name.length === 1 ? 1 : name[1] === "2" ? 2 : name[1] === "'" ? 3 : -1;
  if (p < 0) throw new Error(`bad move name '${name}'`);
  return f * 3 + (p - 1);
}

export function applyMoves(c: Cubie, moves: number[]): Cubie {
  let cur = c;
  for (const m of moves) cur = mul(MV[m], cur);
  return cur;
}

// Independent solution check: apply the move sequence to the input cube
// and test whether the result is solved.
export function verifySolution(facelets: string, moves: number[]): boolean {
  const start = parseFacelets(facelets);
  return isSolved(applyMoves(start, moves));
}
