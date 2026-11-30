// Rubik's Cube solver for make.fun bounty rubiks-cube-solver-01-run-20261129.
//
// An original implementation of Herbert Kociemba's two-phase algorithm,
// written from scratch for this entry. It uses the published algorithm's
// structure (cubie coordinates, move tables, pruning tables, IDA* search)
// with all code, tables and search logic written here by the author.
//
// Rules the entry must obey (from the bounty):
//  - One program, main.ts at the repo root, Node 22, standard library only.
//  - Whole repo at most 1 MiB. This file is the whole repo.
//  - One run answers all 10 instances in at most 60 s for the set.
//  - Two executions must write the same bytes: the search is budgeted by
//    WORK (a fixed number of search nodes), never by the wall clock, and
//    the program reads no clock, no randomness and no environment value
//    as a source of variation. Every run of the same input therefore
//    produces the same output bytes.
//  - A solution is scored 200 + 800 * min(1, par / moves)^2 per instance,
//    par = scramble length - 2 (14..16). Shorter is better; the house
//    baseline (two-phase 1.0.0, first solution of at most 22 moves) scores
//    about 565 on the practice set, so this solver keeps searching below
//    22 moves for as long as its node budget allows.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------------------
// Cube model. Faces in Kociemba order U, R, F, D, L, B; a facelet string is
// 54 letters, nine per face, read row by row as the face is seen from
// outside with U up. Corners URF, UFL, ULB, UBR, DFR, DLF, DBL, DRB;
// edges UR, UF, UL, UB, DR, DF, DL, DB, FR, FL, BL, BR.
// ---------------------------------------------------------------------------
const FACES = 'URFDLB';
const MOVE_NAMES = ['U', "U2", "U'", 'R', 'R2', "R'", 'F', 'F2', "F'", 'D', 'D2', "D'", 'L', 'L2', "L'", 'B', 'B2', "B'"];
// Opposite face of each face (U<->D, R<->L, F<->B), for move-order pruning.
const OPPOSITE = [3, 4, 5, 0, 1, 2];

const faceIdx = (face: string, n: number): number => 9 * FACES.indexOf(face) + n - 1;
const CORNER_FACELET: number[][] = [
  [faceIdx('U', 9), faceIdx('R', 1), faceIdx('F', 3)],
  [faceIdx('U', 7), faceIdx('F', 1), faceIdx('L', 3)],
  [faceIdx('U', 1), faceIdx('L', 1), faceIdx('B', 3)],
  [faceIdx('U', 3), faceIdx('B', 1), faceIdx('R', 3)],
  [faceIdx('D', 3), faceIdx('F', 9), faceIdx('R', 7)],
  [faceIdx('D', 1), faceIdx('L', 9), faceIdx('F', 7)],
  [faceIdx('D', 7), faceIdx('B', 9), faceIdx('L', 7)],
  [faceIdx('D', 9), faceIdx('R', 9), faceIdx('B', 7)],
];
const EDGE_FACELET: number[][] = [
  [faceIdx('U', 6), faceIdx('R', 2)],
  [faceIdx('U', 8), faceIdx('F', 2)],
  [faceIdx('U', 4), faceIdx('L', 2)],
  [faceIdx('U', 2), faceIdx('B', 2)],
  [faceIdx('D', 6), faceIdx('R', 8)],
  [faceIdx('D', 2), faceIdx('F', 8)],
  [faceIdx('D', 4), faceIdx('L', 8)],
  [faceIdx('D', 8), faceIdx('B', 8)],
  [faceIdx('F', 6), faceIdx('R', 4)],
  [faceIdx('F', 4), faceIdx('L', 6)],
  [faceIdx('B', 6), faceIdx('L', 4)],
  [faceIdx('B', 4), faceIdx('R', 6)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

// The six quarter-turn face moves as cubie permutations and orientation
// changes. Convention: after the move, the cubie now at position `to` is
// the one that was at position cp[to], and its orientation gains co[to]
// (corners, mod 3) / eo[to] (edges, mod 2).
const BASIC_CP: number[][] = [
  [3, 0, 1, 2, 4, 5, 6, 7],
  [4, 1, 2, 0, 7, 5, 6, 3],
  [1, 5, 2, 3, 0, 4, 6, 7],
  [0, 1, 2, 3, 5, 6, 7, 4],
  [0, 2, 6, 3, 4, 1, 5, 7],
  [0, 1, 3, 7, 4, 5, 2, 6],
];
const BASIC_CO: number[][] = [
  [0, 0, 0, 0, 0, 0, 0, 0],
  [2, 0, 0, 1, 1, 0, 0, 2],
  [1, 2, 0, 0, 2, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 2, 0, 0, 2, 1, 0],
  [0, 0, 1, 2, 0, 0, 2, 1],
];
const BASIC_EP: number[][] = [
  [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11],
  [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0],
  [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11],
  [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11],
  [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11],
  [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7],
];
const BASIC_EO: number[][] = [
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1],
];

// Compose two moves: apply A, then B. (A then B).cp[to] = A.cp[B.cp[to]],
// and the orientation deltas add along the same path.
function composeMove(aCp: number[], aCo: number[], aEp: number[], aEo: number[],
                     bCp: number[], bCo: number[], bEp: number[], bEo: number[]) {
  const cp = new Array<number>(8);
  const co = new Array<number>(8);
  const ep = new Array<number>(12);
  const eo = new Array<number>(12);
  for (let to = 0; to < 8; to++) {
    const from = bCp[to];
    cp[to] = aCp[from];
    co[to] = (aCo[from] + bCo[to]) % 3;
  }
  for (let to = 0; to < 12; to++) {
    const from = bEp[to];
    ep[to] = aEp[from];
    eo[to] = (aEo[from] + bEo[to]) % 2;
  }
  return { cp, co, ep, eo };
}

// The 18 moves: move m = face * 3 + power, power 0 = quarter turn,
// 1 = half turn, 2 = counter-quarter. A half turn is the quarter turn
// applied twice; a counter-quarter, three times.
const MOVE_CP: number[][] = [];
const MOVE_CO: number[][] = [];
const MOVE_EP: number[][] = [];
const MOVE_EO: number[][] = [];
for (let f = 0; f < 6; f++) {
  const q = { cp: BASIC_CP[f], co: BASIC_CO[f], ep: BASIC_EP[f], eo: BASIC_EO[f] };
  const h = composeMove(q.cp, q.co, q.ep, q.eo, q.cp, q.co, q.ep, q.eo);
  const c = composeMove(h.cp, h.co, h.ep, h.eo, q.cp, q.co, q.ep, q.eo);
  MOVE_CP.push(q.cp, h.cp, c.cp);
  MOVE_CO.push(q.co, h.co, c.co);
  MOVE_EP.push(q.ep, h.ep, c.ep);
  MOVE_EO.push(q.eo, h.eo, c.eo);
}

// A cube in cubie form.
interface Cubie {
  cp: number[];
  co: number[];
  ep: number[];
  eo: number[];
}

function solvedCubie(): Cubie {
  return {
    cp: [0, 1, 2, 3, 4, 5, 6, 7],
    co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  };
}

function applyMove(c: Cubie, m: number): void {
  const cp = new Array<number>(8);
  const co = new Array<number>(8);
  const ep = new Array<number>(12);
  const eo = new Array<number>(12);
  const mCp = MOVE_CP[m];
  const mCo = MOVE_CO[m];
  const mEp = MOVE_EP[m];
  const mEo = MOVE_EO[m];
  for (let to = 0; to < 8; to++) {
    const from = mCp[to];
    cp[to] = c.cp[from];
    co[to] = (c.co[from] + mCo[to]) % 3;
  }
  for (let to = 0; to < 12; to++) {
    const from = mEp[to];
    ep[to] = c.ep[from];
    eo[to] = (c.eo[from] + mEo[to]) % 2;
  }
  c.cp = cp;
  c.co = co;
  c.ep = ep;
  c.eo = eo;
}

function isSolved(c: Cubie): boolean {
  for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  return true;
}

// The cube a facelet string names, or null when it names no cube.
function fromFacelets(s: string): Cubie | null {
  if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
  const c = solvedCubie();
  const seenC = new Set<number>();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const col1 = s[CORNER_FACELET[i][(ori + 1) % 3]];
    const col2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
    const j = CORNER_COLOR.findIndex(
      (cc) => cc[0] === s[CORNER_FACELET[i][ori]] && cc[1] === col1 && cc[2] === col2,
    );
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j);
    c.cp[i] = j;
    c.co[i] = ori;
  }
  const seenE = new Set<number>();
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]];
    const b = s[EDGE_FACELET[i][1]];
    let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b);
    let o = 0;
    if (j < 0) {
      j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a);
      o = 1;
    }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j);
    c.ep[i] = j;
    c.eo[i] = o;
  }
  return c;
}

// ---------------------------------------------------------------------------
// Coordinates. Phase 1 tracks corner twist (3^7 = 2187), edge flip
// (2^11 = 2048) and the middle-slice combination (C(12,4) = 495); a cube is
// in the phase-1 subgroup G1 exactly when all three are at their solved
// value. Phase 2 tracks corner permutation (8! = 40320), the permutation
// of the eight U/D edges (8! = 40320) and the permutation of the four
// middle edges (4! = 24).
// ---------------------------------------------------------------------------
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
const POW3 = [1, 3, 9, 27, 81, 243, 729, 2187];
const POW2 = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048];
// Binomial coefficients C[n][k] for n <= 12, k <= 4.
const BINOM: number[][] = [];
for (let n = 0; n <= 12; n++) {
  BINOM.push([1]);
  for (let k = 1; k <= 4; k++) {
    BINOM[n].push(n < k ? 0 : n === k ? 1 : BINOM[n - 1][k - 1] + BINOM[n - 1][k]);
  }
}

function twistOf(co: number[]): number {
  let t = 0;
  for (let i = 0; i < 7; i++) t += co[i] * POW3[6 - i];
  return t;
}
function decodeTwist(t: number, co: number[]): void {
  let sum = 0;
  for (let i = 6; i >= 0; i--) {
    co[i] = t % 3;
    sum += co[i];
    t = (t / 3) | 0;
  }
  co[7] = (3 - (sum % 3)) % 3;
}
function flipOf(eo: number[]): number {
  let f = 0;
  for (let i = 0; i < 11; i++) f += eo[i] * POW2[10 - i];
  return f;
}
function decodeFlip(f: number, eo: number[]): void {
  let sum = 0;
  for (let i = 10; i >= 0; i--) {
    eo[i] = f % 2;
    sum += eo[i];
    f = (f / 2) | 0;
  }
  eo[11] = sum % 2;
}
// Combination rank (colex order) of the four positions holding middle edges.
function sliceOf(ep: number[]): number {
  const pos: number[] = [];
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) pos.push(i);
  return BINOM[pos[0]][1] + BINOM[pos[1]][2] + BINOM[pos[2]][3] + BINOM[pos[3]][4];
}
function decodeSlice(s: number, pos: number[]): void {
  let r = s;
  for (let k = 4; k >= 1; k--) {
    let n = k - 1;
    while (BINOM[n + 1][k] <= r) n++;
    pos[k - 1] = n;
    r -= BINOM[n][k];
  }
}
// Factorial-number-system rank of a permutation of 0..n-1.
function permRank(p: number[], n: number): number {
  let r = 0;
  for (let i = 0; i < n; i++) {
    let c = 0;
    for (let j = i + 1; j < n; j++) if (p[j] < p[i]) c++;
    r += c * FACT[n - 1 - i];
  }
  return r;
}
function permUnrank(r: number, n: number, p: number[]): void {
  const avail: number[] = [];
  for (let i = 0; i < n; i++) avail.push(i);
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const idx = (r / f) | 0;
    r -= idx * f;
    p[i] = avail.splice(idx, 1)[0];
  }
}
function cornerPermOf(cp: number[]): number {
  return permRank(cp, 8);
}
// In G1 the eight U/D edges occupy positions 0..7; their permutation rank.
function edgePermUDOf(ep: number[]): number {
  return permRank(ep.slice(0, 8), 8);
}
// In G1 the four middle edges occupy positions 8..11; their permutation rank.
function middlePermOf(ep: number[]): number {
  return permRank([ep[8] - 8, ep[9] - 8, ep[10] - 8, ep[11] - 8], 4);
}

// The ten moves of the phase-2 subgroup G1, as indices into the 18 moves:
// U, U2, U', D, D2, D', R2, L2, F2, B2.
const P2_MOVES = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];

// Move tables, built once at startup. twistMove[tw * 18 + m] and friends.
let TWIST_MOVE: Uint16Array;
let FLIP_MOVE: Uint16Array;
let SLICE_MOVE: Uint16Array;
let CP_MOVE: Uint16Array;
let EP_MOVE: Uint16Array;
let M_MOVE: Uint16Array;
// Pruning tables: the fewest moves that solve one coordinate alone.
let TWIST_PRUN: Int8Array;
let FLIP_PRUN: Int8Array;
let SLICE_PRUN: Int8Array;
let CP_PRUN: Int8Array;
let EP_PRUN: Int8Array;
let M_PRUN: Int8Array;
// Combined phase-1 pruning tables: (slice, twist) and (slice, flip).
// A combined table bounds the true phase-1 distance far more tightly than
// the separate tables do (their maxima are only 5..7, while a random cube
// needs about 10..11 phase-1 moves), so the phase-1 search explores far
// fewer nodes. Indexed slice * 2187 + twist and slice * 2048 + flip.
let SLICE_TWIST_PRUN: Int8Array;
let SLICE_FLIP_PRUN: Int8Array;
// Combined phase-2 pruning tables: (corner perm, middle perm) and
// (U/D edge perm, middle perm). The separate phase-2 tables bound the
// true phase-2 distance only loosely, so the phase-2 search burns most
// of the node budget; the combined tables are far tighter.
// Indexed cp * 24 + mp and ep * 24 + mp.
let CP_MP_PRUN: Int8Array;
let EP_MP_PRUN: Int8Array;
const SLICE_SOLVED = 494; // slice rank of positions {8, 9, 10, 11}

function buildTables(): void {
  const co = new Array<number>(8);
  const eo = new Array<number>(12);
  const pos = new Array<number>(4);
  const p8 = new Array<number>(8);
  const p4 = new Array<number>(4);

  TWIST_MOVE = new Uint16Array(2187 * 18);
  for (let tw = 0; tw < 2187; tw++) {
    decodeTwist(tw, co);
    for (let m = 0; m < 18; m++) {
      const mCp = MOVE_CP[m];
      const mCo = MOVE_CO[m];
      const nc = new Array<number>(8);
      for (let to = 0; to < 8; to++) nc[to] = (co[mCp[to]] + mCo[to]) % 3;
      TWIST_MOVE[tw * 18 + m] = twistOf(nc);
    }
  }
  FLIP_MOVE = new Uint16Array(2048 * 18);
  for (let fl = 0; fl < 2048; fl++) {
    decodeFlip(fl, eo);
    for (let m = 0; m < 18; m++) {
      const mEp = MOVE_EP[m];
      const mEo = MOVE_EO[m];
      const ne = new Array<number>(12);
      for (let to = 0; to < 12; to++) ne[to] = (eo[mEp[to]] + mEo[to]) % 2;
      FLIP_MOVE[fl * 18 + m] = flipOf(ne);
    }
  }
  SLICE_MOVE = new Uint16Array(495 * 18);
  for (let sl = 0; sl < 495; sl++) {
    decodeSlice(sl, pos);
    const inSlice = new Array<boolean>(12).fill(false);
    for (let k = 0; k < 4; k++) inSlice[pos[k]] = true;
    for (let m = 0; m < 18; m++) {
      const mEp = MOVE_EP[m];
      const np: number[] = [];
      for (let to = 0; to < 12; to++) if (inSlice[mEp[to]]) np.push(to);
      SLICE_MOVE[sl * 18 + m] =
        BINOM[np[0]][1] + BINOM[np[1]][2] + BINOM[np[2]][3] + BINOM[np[3]][4];
    }
  }
  CP_MOVE = new Uint16Array(40320 * 10);
  for (let cp = 0; cp < 40320; cp++) {
    permUnrank(cp, 8, p8);
    for (let k = 0; k < 10; k++) {
      const mCp = MOVE_CP[P2_MOVES[k]];
      const np = new Array<number>(8);
      for (let to = 0; to < 8; to++) np[to] = p8[mCp[to]];
      CP_MOVE[cp * 10 + k] = permRank(np, 8);
    }
  }
  EP_MOVE = new Uint16Array(40320 * 10);
  for (let ep = 0; ep < 40320; ep++) {
    permUnrank(ep, 8, p8);
    for (let k = 0; k < 10; k++) {
      const mEp = MOVE_EP[P2_MOVES[k]];
      const np = new Array<number>(8);
      for (let to = 0; to < 8; to++) np[to] = p8[mEp[to]];
      EP_MOVE[ep * 10 + k] = permRank(np, 8);
    }
  }
  M_MOVE = new Uint16Array(24 * 10);
  for (let mp = 0; mp < 24; mp++) {
    permUnrank(mp, 4, p4);
    for (let k = 0; k < 10; k++) {
      const mEp = MOVE_EP[P2_MOVES[k]];
      const np = new Array<number>(4);
      for (let to = 0; to < 4; to++) np[to] = p4[mEp[8 + to] - 8];
      M_MOVE[mp * 10 + k] = permRank(np, 4);
    }
  }

  // Pruning tables by breadth-first search from the solved coordinate.
  const bfs = (size: number, nMoves: number, move: Uint16Array, goal: number): Int8Array => {
    const dist = new Int8Array(size).fill(-1);
    dist[goal] = 0;
    const queue = new Int32Array(size);
    let head = 0;
    let tail = 0;
    queue[tail++] = goal;
    while (head < tail) {
      const s = queue[head++];
      const d = dist[s];
      for (let m = 0; m < nMoves; m++) {
        const ns = move[s * nMoves + m];
        if (dist[ns] === -1) {
          dist[ns] = d + 1;
          queue[tail++] = ns;
        }
      }
    }
    return dist;
  };
  TWIST_PRUN = bfs(2187, 18, TWIST_MOVE, 0);
  FLIP_PRUN = bfs(2048, 18, FLIP_MOVE, 0);
  SLICE_PRUN = bfs(495, 18, SLICE_MOVE, SLICE_SOLVED);
  CP_PRUN = bfs(40320, 10, CP_MOVE, 0);
  EP_PRUN = bfs(40320, 10, EP_MOVE, 0);
  M_PRUN = bfs(24, 10, M_MOVE, 0);

  // Combined phase-1 pruning tables by breadth-first search over the
  // combined coordinates, composing the separate move tables on the fly.
  SLICE_TWIST_PRUN = new Int8Array(495 * 2187).fill(-1);
  {
    const goal = SLICE_SOLVED * 2187;
    const q = new Int32Array(495 * 2187);
    let head = 0;
    let tail = 0;
    SLICE_TWIST_PRUN[goal] = 0;
    q[tail++] = goal;
    while (head < tail) {
      const s = q[head++];
      const sl = (s / 2187) | 0;
      const tw = s % 2187;
      const d = SLICE_TWIST_PRUN[s];
      for (let m = 0; m < 18; m++) {
        const ns = SLICE_MOVE[sl * 18 + m] * 2187 + TWIST_MOVE[tw * 18 + m];
        if (SLICE_TWIST_PRUN[ns] === -1) {
          SLICE_TWIST_PRUN[ns] = d + 1;
          q[tail++] = ns;
        }
      }
    }
  }
  SLICE_FLIP_PRUN = new Int8Array(495 * 2048).fill(-1);
  {
    const goal = SLICE_SOLVED * 2048;
    const q = new Int32Array(495 * 2048);
    let head = 0;
    let tail = 0;
    SLICE_FLIP_PRUN[goal] = 0;
    q[tail++] = goal;
    while (head < tail) {
      const s = q[head++];
      const sl = (s / 2048) | 0;
      const fl = s % 2048;
      const d = SLICE_FLIP_PRUN[s];
      for (let m = 0; m < 18; m++) {
        const ns = SLICE_MOVE[sl * 18 + m] * 2048 + FLIP_MOVE[fl * 18 + m];
        if (SLICE_FLIP_PRUN[ns] === -1) {
          SLICE_FLIP_PRUN[ns] = d + 1;
          q[tail++] = ns;
        }
      }
    }
  }

  // Combined phase-2 pruning tables, by breadth-first search over the
  // combined coordinates, composing the separate move tables on the fly.
  CP_MP_PRUN = new Int8Array(40320 * 24).fill(-1);
  {
    const q = new Int32Array(40320 * 24);
    let head = 0;
    let tail = 0;
    CP_MP_PRUN[0] = 0;
    q[tail++] = 0;
    while (head < tail) {
      const s = q[head++];
      const cp = (s / 24) | 0;
      const mp = s % 24;
      const d = CP_MP_PRUN[s];
      for (let k = 0; k < 10; k++) {
        const ns = CP_MOVE[cp * 10 + k] * 24 + M_MOVE[mp * 10 + k];
        if (CP_MP_PRUN[ns] === -1) {
          CP_MP_PRUN[ns] = d + 1;
          q[tail++] = ns;
        }
      }
    }
  }
  EP_MP_PRUN = new Int8Array(40320 * 24).fill(-1);
  {
    const q = new Int32Array(40320 * 24);
    let head = 0;
    let tail = 0;
    EP_MP_PRUN[0] = 0;
    q[tail++] = 0;
    while (head < tail) {
      const s = q[head++];
      const ep = (s / 24) | 0;
      const mp = s % 24;
      const d = EP_MP_PRUN[s];
      for (let k = 0; k < 10; k++) {
        const ns = EP_MOVE[ep * 10 + k] * 24 + M_MOVE[mp * 10 + k];
        if (EP_MP_PRUN[ns] === -1) {
          EP_MP_PRUN[ns] = d + 1;
          q[tail++] = ns;
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Search. Node-budgeted (deterministic) IDA* in both phases.
//
// The whole run is budgeted by WORK, never by the wall clock, so two
// executions of the same input write the same bytes: a fixed number of
// search nodes per cube, drawn from one global pool, and no use of the
// clock, randomness or environment anywhere in the search.
// ---------------------------------------------------------------------------
const TOTAL_NODE_BUDGET = 100000000;
const PER_CUBE_NODE_CAP = 10000000;

let nodesUsed = 0;
let searchLimit = 0;
let searchAborted = false;

function phase2Heuristic(cp: number, ep: number, mp: number): number {
  const a = CP_MP_PRUN[cp * 24 + mp];
  const b = EP_MP_PRUN[ep * 24 + mp];
  return a > b ? a : b;
}

// Phase-2 depth-first search with a fixed depth limit. Returns true when
// the path array holds a solution of length <= the limit.
function dfsPhase2(
  cp: number, ep: number, mp: number, depthLeft: number, prevFace: number, path: number[],
): boolean {
  if (++nodesUsed >= searchLimit) {
    searchAborted = true;
    return false;
  }
  if (cp === 0 && ep === 0 && mp === 0) return true;
  if (phase2Heuristic(cp, ep, mp) > depthLeft) return false;
  if (depthLeft === 0) return false;
  for (let k = 0; k < 10; k++) {
    const m = P2_MOVES[k];
    const face = (m / 3) | 0;
    if (face === prevFace) continue;
    if (prevFace >= 0 && face === OPPOSITE[prevFace] && face < prevFace) continue;
    path.push(m);
    if (dfsPhase2(CP_MOVE[cp * 10 + k], EP_MOVE[ep * 10 + k], M_MOVE[mp * 10 + k], depthLeft - 1, face, path)) return true;
    path.pop();
    if (searchAborted) return false;
  }
  return false;
}

// Phase-1 enumeration: depth-first search for phase-1 solutions of length
// exactly `target`. For each one it calls onSolution; a true return stops
// the enumeration. A branch that reaches G1 early is pruned: any extension
// of it is the same solution padded, and the unpadded form is tried at its
// own depth, where phase 2 gets strictly more room.
function dfsPhase1(
  tw: number, fl: number, sl: number, depthLeft: number, prevFace: number,
  path: number[], onSolution: (p1: number[]) => boolean,
): boolean {
  if (++nodesUsed >= searchLimit) {
    searchAborted = true;
    return false;
  }
  if (tw === 0 && fl === 0 && sl === SLICE_SOLVED) {
    if (depthLeft === 0) return onSolution(path.slice());
    return false;
  }
  const h1 = SLICE_TWIST_PRUN[sl * 2187 + tw];
  const h2 = SLICE_FLIP_PRUN[sl * 2048 + fl];
  if ((h1 > h2 ? h1 : h2) > depthLeft) return false;
  if (depthLeft === 0) return false;
  for (let m = 0; m < 18; m++) {
    const face = (m / 3) | 0;
    if (face === prevFace) continue;
    if (prevFace >= 0 && face === OPPOSITE[prevFace] && face < prevFace) continue;
    path.push(m);
    if (dfsPhase1(TWIST_MOVE[tw * 18 + m], FLIP_MOVE[fl * 18 + m], SLICE_MOVE[sl * 18 + m], depthLeft - 1, face, path, onSolution)) return true;
    path.pop();
    if (searchAborted) return false;
  }
  return false;
}

// Single-pass branch-and-bound search. Phase-1 solutions are enumerated
// once, by increasing depth; for each, phase 2 is tried with increasing
// depth, but only while the total would beat the best solution found so
// far. As better solutions are found the bound tightens and prunes the
// rest of the search. This avoids re-enumerating phase 1 for every target
// length, which is what makes a naive "try 22, then 21, then 20, ..."
// loop spend its whole budget re-doing the same work.
function solveCube(cube: Cubie, nodeCap: number): number[] | null {
  searchLimit = Math.min(nodesUsed + nodeCap, TOTAL_NODE_BUDGET);
  searchAborted = false;
  const tw0 = twistOf(cube.co);
  const fl0 = flipOf(cube.eo);
  const sl0 = sliceOf(cube.ep);
  let best: number[] | null = null;
  let bestLen = 31; // worse than any solution we will accept (at most 30)
  for (let d1 = 0; d1 < bestLen && d1 <= 12 && !searchAborted; d1++) {
    // A fresh path per depth: when the enumeration aborts early the path
    // is left non-empty, and reusing it would corrupt the next depth.
    const path: number[] = [];
    dfsPhase1(tw0, fl0, sl0, d1, -1, path, (p1: number[]) => {
      if (searchAborted) return true;
      if (d1 >= bestLen) return true; // no total from this depth can improve
      const g1: Cubie = { cp: cube.cp.slice(), co: cube.co.slice(), ep: cube.ep.slice(), eo: cube.eo.slice() };
      for (const m of p1) applyMove(g1, m);
      const cp = cornerPermOf(g1.cp);
      const ep = edgePermUDOf(g1.ep);
      const mp = middlePermOf(g1.ep);
      const d2min = phase2Heuristic(cp, ep, mp);
      for (let d2 = d2min; d1 + d2 < bestLen; d2++) {
        const p2path: number[] = [];
        if (dfsPhase2(cp, ep, mp, d2, -1, p2path)) {
          best = p1.concat(p2path);
          bestLen = best.length;
          break; // a deeper d2 can only be longer for this phase-1 solution
        }
        if (searchAborted) return true;
      }
      return false; // keep enumerating phase-1 solutions
    });
  }
  return best;
}

// ---------------------------------------------------------------------------
// Entry point.
// ---------------------------------------------------------------------------
function main(): void {
  buildTables();
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  for (const id of readdirSync(I).sort()) {
    const facelets = readFileSync(join(I, id, 'cube.txt'), 'utf8').trim();
    const cube = fromFacelets(facelets);
    const moves = cube ? solveCube(cube, PER_CUBE_NODE_CAP) : null;
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), (moves ?? []).map((m) => MOVE_NAMES[m]).join(' ') + '\n');
  }
}

main();
