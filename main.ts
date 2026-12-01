// Rubik's Cube solver for make.fun bounty rubiks-cube-solver-01-run-20261129.
//
// An original implementation of Herbert Kociemba's two-phase algorithm,
// written from scratch for this entry, with three strengthenings over a
// plain two-phase search:
//
//  1. The search runs in six orientations of the same cube: the three
//     choices of phase-1 axis (UD, RL, FB subgroups, reached by rotating
//     the whole cube) crossed with the cube and its inverse. Short
//     solutions that one orientation's search tree reaches only late are
//     often early in another's, so the best over all six is much shorter
//     than any single orientation finds in the same node budget.
//  2. Both phases order their candidate moves by the child's heuristic
//     value, so good solutions surface early and the branch-and-bound
//     bound tightens fast.
//  3. The node budget is allocated adaptively: a first pass solves every
//     cube, then the remaining budget goes in chunks to whichever cube
//     currently has the longest solution, where extra search buys the
//     most score.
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
//    about 565 on the practice set, so this solver keeps searching for
//    shorter solutions for as long as its node budget allows. A solution
//    of 14 moves or fewer scores the full 1,000 on every instance, so the
//    search stops improving a cube once it reaches 14.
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

function cloneCubie(c: Cubie): Cubie {
  return { cp: c.cp.slice(), co: c.co.slice(), ep: c.ep.slice(), eo: c.eo.slice() };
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

// The inverse cube: the state that undoes c. With the convention above,
// position `to` of the inverse holds the cubie that c moved away from
// `to`, untwisted by the amount c twisted it.
function invertCubie(c: Cubie): Cubie {
  const inv = solvedCubie();
  for (let to = 0; to < 8; to++) {
    const p = c.cp.indexOf(to);
    inv.cp[to] = p;
    inv.co[to] = (3 - c.co[p]) % 3;
  }
  for (let to = 0; to < 12; to++) {
    const p = c.ep.indexOf(to);
    inv.ep[to] = p;
    inv.eo[to] = c.eo[p];
  }
  return inv;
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

// The facelet string a cubie cube shows.
function toFacelets(c: Cubie): string {
  const out = new Array<string>(54);
  for (let i = 0; i < 6; i++) out[9 * i + 4] = FACES[i];
  for (let i = 0; i < 8; i++) {
    for (let n = 0; n < 3; n++) out[CORNER_FACELET[i][(n + c.co[i]) % 3]] = CORNER_COLOR[c.cp[i]][n];
  }
  for (let i = 0; i < 12; i++) {
    for (let n = 0; n < 2; n++) out[EDGE_FACELET[i][(n + c.eo[i]) % 2]] = EDGE_COLOR[c.ep[i]][n];
  }
  return out.join('');
}

// ---------------------------------------------------------------------------
// Whole-cube rotations, for solving in the three phase-1 axes. Each
// facelet has a 3D position and an outward normal on the unit cube; a
// rotation matrix permutes facelets by (position, normal). Solving the
// rotated cube and mapping each solution move's face back through the
// inverse face permutation solves the original cube, because a rotation
// preserves turn handedness.
// ---------------------------------------------------------------------------
const FACELET_POS: number[][] = [];
const FACELET_NOR: number[][] = [];
{
  // (row, col) within a face, n = row * 3 + col + 1. Axes: x right (R+),
  // y up (U+), z out of the F face (F+). The net is the one in the cube
  // model's header: U with B at the top and F at the bottom, D with F at
  // the top, side faces with U at the top.
  const put = (face: number, pos: (r: number, c: number) => number[], nor: number[]): void => {
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        FACELET_POS[face * 9 + r * 3 + c] = pos(r, c);
        FACELET_NOR[face * 9 + r * 3 + c] = nor;
      }
    }
  };
  put(0, (r, c) => [c - 1, 1, r - 1], [0, 1, 0]); // U: row 0 toward B
  put(1, (r, c) => [1, 1 - r, 1 - c], [1, 0, 0]); // R: col 0 toward F
  put(2, (r, c) => [c - 1, 1 - r, 1], [0, 0, 1]); // F
  put(3, (r, c) => [c - 1, -1, 1 - r], [0, -1, 0]); // D: row 0 toward F
  put(4, (r, c) => [-1, 1 - r, c - 1], [-1, 0, 0]); // L: col 0 toward B
  put(5, (r, c) => [1 - c, 1 - r, -1], [0, 0, -1]); // B: col 0 toward R
}

interface Rotation {
  faceletPerm: number[]; // rotated[faceletPerm[i]] = original[i]
  faceMapBack: number[]; // face in rotated frame -> face in original frame
}

function buildRotation(m: number[][]): Rotation {
  const key = (p: number[], n: number[]): string => p.join(',') + '|' + n.join(',');
  const byKey = new Map<string, number>();
  for (let i = 0; i < 54; i++) byKey.set(key(FACELET_POS[i], FACELET_NOR[i]), i);
  const apply = (v: number[]): number[] => [
    m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
    m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
    m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
  ];
  const faceletPerm = new Array<number>(54);
  for (let i = 0; i < 54; i++) {
    const j = byKey.get(key(apply(FACELET_POS[i]), apply(FACELET_NOR[i])));
    if (j === undefined) throw new Error('rotation does not permute facelets');
    faceletPerm[i] = j;
  }
  // Face f has normal NOR[f*9+4] (its centre). The rotated cube's face f'
  // shows what was face f when R sends f's normal to f''s normal.
  const faceMapBack = new Array<number>(6);
  for (let f = 0; f < 6; f++) {
    const n = apply(FACELET_NOR[f * 9 + 4]);
    for (let g = 0; g < 6; g++) {
      const gn = FACELET_NOR[g * 9 + 4];
      if (gn[0] === n[0] && gn[1] === n[1] && gn[2] === n[2]) faceMapBack[g] = f;
    }
  }
  return { faceletPerm, faceMapBack };
}

// Identity, a quarter turn about the F-B axis (UD axis becomes RL), and a
// quarter turn about the R-L axis (UD axis becomes FB).
const ROTATIONS: Rotation[] = [
  buildRotation([[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
  buildRotation([[0, -1, 0], [1, 0, 0], [0, 0, 1]]),
  buildRotation([[1, 0, 0], [0, 0, -1], [0, 1, 0]]),
];

function rotateCubie(c: Cubie, rot: Rotation): Cubie {
  const s = toFacelets(c);
  const out = new Array<string>(54);
  for (let i = 0; i < 54; i++) out[rot.faceletPerm[i]] = s[i];
  // The rotation permutes the centre stickers; relabel colours so every
  // centre again names its own face, which is the standard notation the
  // solver reads. The relabelled cube is the conjugate of c by the
  // rotation, and its solutions map back face by face.
  const colorMap: Record<string, string> = {};
  for (let f = 0; f < 6; f++) colorMap[out[9 * f + 4]] = FACES[f];
  const relabeled = out.map((ch) => colorMap[ch]).join('');
  const rc = fromFacelets(relabeled);
  if (!rc) throw new Error('rotated cube does not parse');
  return rc;
}

// Map a solution found on the rotated (and possibly inverted) cube back
// to moves on the original cube.
function mapSolutionBack(moves: number[], rot: Rotation, inverted: boolean): number[] {
  let ms = moves.map((m) => rot.faceMapBack[(m / 3) | 0] * 3 + (m % 3));
  if (inverted) {
    ms = ms.reverse().map((m) => {
      const p = m % 3;
      return ((m / 3) | 0) * 3 + (p === 1 ? 1 : 2 - p);
    });
  }
  return ms;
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
const P2_FACE = P2_MOVES.map((m) => (m / 3) | 0);

// Move tables, built once at startup. twistMove[tw * 18 + m] and friends.
let TWIST_MOVE: Uint16Array;
let FLIP_MOVE: Uint16Array;
let SLICE_MOVE: Uint16Array;
let CP_MOVE: Uint16Array;
let CP18_MOVE: Uint16Array;
let EP_MOVE: Uint16Array;
let M_MOVE: Uint16Array;
// Combined pruning tables: exact BFS distances of coordinate pairs. The
// phase-1 heuristic is the max of (slice,twist), (slice,flip) and
// (twist,flip); the phase-2 heuristic is the max of (corner perm, middle
// perm) and (U/D edge perm, middle perm). Pair tables bound the true
// distance far more tightly than single-coordinate tables do.
let SLICE_TWIST_PRUN: Int8Array;
let SLICE_FLIP_PRUN: Int8Array;
let TWIST_FLIP_PRUN: Int8Array;
let CP_MP_PRUN: Int8Array;
let EP_MP_PRUN: Int8Array;
// CPMIN[cp]: the smallest (corner perm, middle perm) distance over all
// middle perms — a cheap phase-2 lower bound from the corner coordinate
// alone, used to filter G1 arrivals before computing edge coordinates.
let CPMIN: Int8Array;
const SLICE_SOLVED = 494; // slice rank of positions {8, 9, 10, 11}

// ---------------------------------------------------------------------------
// Phase-1 symmetries and the exact phase-1 distance table.
//
// The symmetries of the phase-1 problem are the cube symmetries that
// preserve the U-D axis (for corner orientation) and the F-B axis (for
// slice-edge orientation): the 8 diagonal sign symmetries. Each acts
// on the phase-1 coordinates (twist, flip, slice) independently,
// fixes the goal, and conjugates moves to moves, so the phase-1
// distance of a state equals the distance of its symmetry class. A
// breadth-first search over symmetry classes of the full coordinate
// triple therefore yields the EXACT phase-1 distance as a heuristic —
// far tighter than the pairwise tables, whose slack multiplies the
// enumeration tree several-fold per move of slack.
//
// A class is represented canonically: among the symmetries minimizing
// the (flip, slice) pair, the one minimizing the transformed twist.
// The table is indexed [canonical twist][flip-slice class]. The BFS
// runs to a depth cap; states beyond it fall back to the pairwise
// bound (still admissible: their true distance exceeds the cap).
// ---------------------------------------------------------------------------
const P1_BFS_DEPTH = 8;
let SYM_TWIST: Uint16Array[] = [];
let SYM_FLIP: Uint16Array[] = [];
let SYM_SLICE: Uint16Array[] = [];
let FS_CLASS: Int32Array;
let FS_SYMS: Int32Array; // bitmask of the symmetries minimizing each fs
let FS_REP_FL: Int32Array;
let FS_REP_SL: Int32Array;
let FS_NCLASSES = 0;
let TW_FSR: Int8Array;

function buildSymmetries(): void {
  // Corner and edge position vectors, from any facelet of the position.
  const cornerVec: number[][] = [];
  for (let p = 0; p < 8; p++) cornerVec.push(FACELET_POS[CORNER_FACELET[p][0]]);
  const edgeVec: number[][] = [];
  for (let p = 0; p < 12; p++) edgeVec.push(FACELET_POS[EDGE_FACELET[p][0]]);
  const vecEq = (a: number[], b: number[]): boolean => a[0] === b[0] && a[1] === b[1] && a[2] === b[2];
  // The 8 diagonal sign matrices: the symmetries preserving each axis
  // line. The geometric action permutes cubies by position and
  // transforms orientations by tracking the primary sticker's normal.
  const mats: number[][][] = [];
  for (const sx of [1, -1]) {
    for (const sy of [1, -1]) {
      for (const sz of [1, -1]) {
        mats.push([
          [sx, 0, 0],
          [0, sy, 0],
          [0, 0, sz],
        ]);
      }
    }
  }
  SYM_TWIST = [];
  SYM_FLIP = [];
  SYM_SLICE = [];
  const co = new Array<number>(8);
  const co2 = new Array<number>(8);
  const eo = new Array<number>(12);
  const eo2 = new Array<number>(12);
  const pos = new Array<number>(4);
  for (const m of mats) {
    const apply = (v: number[]): number[] => [
      m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
      m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
      m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ];
    const cornerMap = new Array<number>(8);
    const coMap: number[][] = [];
    for (let p = 0; p < 8; p++) {
      const v = apply(cornerVec[p]);
      let q = 0;
      while (!vecEq(cornerVec[q], v)) q++;
      cornerMap[p] = q;
      coMap.push([0, 0, 0]);
      for (let c = 0; c < 3; c++) {
        const n = apply(FACELET_NOR[CORNER_FACELET[p][c]]);
        let k = 0;
        while (!vecEq(FACELET_NOR[CORNER_FACELET[q][k]], n)) k++;
        coMap[p][c] = k;
      }
    }
    const edgeMap = new Array<number>(12);
    const eoMap: number[][] = [];
    for (let p = 0; p < 12; p++) {
      const v = apply(edgeVec[p]);
      let q = 0;
      while (!vecEq(edgeVec[q], v)) q++;
      edgeMap[p] = q;
      eoMap.push([0, 0]);
      for (let c = 0; c < 2; c++) {
        const n = apply(FACELET_NOR[EDGE_FACELET[p][c]]);
        let k = 0;
        while (!vecEq(FACELET_NOR[EDGE_FACELET[q][k]], n)) k++;
        eoMap[p][c] = k;
      }
    }
    const symTw = new Uint16Array(2187);
    for (let tw = 0; tw < 2187; tw++) {
      decodeTwist(tw, co);
      for (let p = 0; p < 8; p++) co2[cornerMap[p]] = coMap[p][co[p]];
      symTw[tw] = twistOf(co2);
    }
    const symFl = new Uint16Array(2048);
    for (let fl = 0; fl < 2048; fl++) {
      decodeFlip(fl, eo);
      for (let p = 0; p < 12; p++) eo2[edgeMap[p]] = eoMap[p][eo[p]];
      symFl[fl] = flipOf(eo2);
    }
    const symSl = new Uint16Array(495);
    for (let sl = 0; sl < 495; sl++) {
      decodeSlice(sl, pos);
      const np = pos.map((p) => edgeMap[p]).sort((a, b) => a - b);
      symSl[sl] = BINOM[np[0]][1] + BINOM[np[1]][2] + BINOM[np[2]][3] + BINOM[np[3]][4];
    }
    SYM_TWIST.push(symTw);
    SYM_FLIP.push(symFl);
    SYM_SLICE.push(symSl);
  }
}

function buildFlipSliceClasses(): void {
  const total = 2048 * 495;
  FS_CLASS = new Int32Array(total);
  FS_SYMS = new Int32Array(total);
  const classIdOf = new Map<number, number>();
  const reps: number[] = [];
  for (let fl = 0; fl < 2048; fl++) {
    for (let sl = 0; sl < 495; sl++) {
      let best = Infinity;
      let mask = 0;
      for (let s = 0; s < 8; s++) {
        const v = SYM_FLIP[s][fl] * 495 + SYM_SLICE[s][sl];
        if (v < best) {
          best = v;
          mask = 1 << s;
        } else if (v === best) {
          mask |= 1 << s;
        }
      }
      let id = classIdOf.get(best);
      if (id === undefined) {
        id = reps.length;
        classIdOf.set(best, id);
        reps.push(best);
      }
      const fs = fl * 495 + sl;
      FS_CLASS[fs] = id;
      FS_SYMS[fs] = mask;
    }
  }
  FS_NCLASSES = reps.length;
  FS_REP_FL = new Int32Array(FS_NCLASSES);
  FS_REP_SL = new Int32Array(FS_NCLASSES);
  for (let c = 0; c < FS_NCLASSES; c++) {
    FS_REP_FL[c] = (reps[c] / 495) | 0;
    FS_REP_SL[c] = reps[c] % 495;
  }
}

// Canonical representative of a phase-1 state: (twist, class) after
// the symmetry minimizing (flipSlice, twist) lexicographically.
function canonP1(tw: number, fs: number, out: number[]): void {
  let mask = FS_SYMS[fs];
  let bestTw = Infinity;
  while (mask !== 0) {
    const s = 31 - Math.clz32(mask & -mask);
    const t = SYM_TWIST[s][tw];
    if (t < bestTw) bestTw = t;
    mask &= mask - 1;
  }
  out[0] = bestTw;
  out[1] = FS_CLASS[fs];
}

function buildPhase1Distance(): void {
  TW_FSR = new Int8Array(2187 * FS_NCLASSES).fill(-1);
  const nc = FS_NCLASSES;
  // Precompute per (class, move) the successor class and the packed
  // minimizing symmetries of the successor flip-slice pair, so a BFS
  // transition is a handful of lookups.
  const fsMoveClass = new Int32Array(nc * 18);
  const fsMoveSyms = new Int32Array(nc * 18);
  for (let c = 0; c < nc; c++) {
    const flBase = FS_REP_FL[c] * 18;
    const slBase = FS_REP_SL[c] * 18;
    for (let m = 0; m < 18; m++) {
      const fs1 = FLIP_MOVE[flBase + m] * 495 + SLICE_MOVE[slBase + m];
      fsMoveClass[c * 18 + m] = FS_CLASS[fs1];
      fsMoveSyms[c * 18 + m] = FS_SYMS[fs1];
    }
  }
  const goalClass = FS_CLASS[SLICE_SOLVED]; // fl=0, sl=494 -> fs=494
  TW_FSR[goalClass] = 0;
  let frontier = new Int32Array(1 << 20);
  let next = new Int32Array(1 << 20);
  frontier[0] = goalClass;
  let fCount = 1;
  for (let depth = 0; depth < P1_BFS_DEPTH && fCount > 0; depth++) {
    let nCount = 0;
    for (let i = 0; i < fCount; i++) {
      const idx = frontier[i];
      const tw = (idx / nc) | 0;
      const c = idx % nc;
      const twBase = tw * 18;
      const cBase = c * 18;
      for (let m = 0; m < 18; m++) {
        const tw1 = TWIST_MOVE[twBase + m];
        let mask = fsMoveSyms[cBase + m];
        let bestTw = Infinity;
        while (mask !== 0) {
          const s = 31 - Math.clz32(mask & -mask);
          const t = SYM_TWIST[s][tw1];
          if (t < bestTw) bestTw = t;
          mask &= mask - 1;
        }
        const nidx = bestTw * nc + fsMoveClass[cBase + m];
        if (TW_FSR[nidx] < 0) {
          TW_FSR[nidx] = depth + 1;
          if (nCount >= next.length) {
            const grown = new Int32Array(next.length * 2);
            grown.set(next);
            next = grown;
          }
          next[nCount++] = nidx;
        }
      }
    }
    const swap = frontier;
    frontier = next;
    next = swap;
    fCount = nCount;
  }
}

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
  CP18_MOVE = new Uint16Array(40320 * 18);
  for (let cp = 0; cp < 40320; cp++) {
    permUnrank(cp, 8, p8);
    for (let k = 0; k < 10; k++) {
      const mCp = MOVE_CP[P2_MOVES[k]];
      const np = new Array<number>(8);
      for (let to = 0; to < 8; to++) np[to] = p8[mCp[to]];
      CP_MOVE[cp * 10 + k] = permRank(np, 8);
    }
    // Corner-permutation transitions under all 18 moves, so phase 1 can
    // carry the corner coordinate along and read the phase-2 coordinates
    // off at G1 arrivals without replaying moves on a cubie copy.
    for (let m = 0; m < 18; m++) {
      const mCp = MOVE_CP[m];
      const np = new Array<number>(8);
      for (let to = 0; to < 8; to++) np[to] = p8[mCp[to]];
      CP18_MOVE[cp * 18 + m] = permRank(np, 8);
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

  // Combined pruning tables by BFS over combined coordinates, composing
  // the separate move tables on the fly. `pair` builds the table for
  // coordinates (a, b) with the given sizes, move tables and move count;
  // the goal is (goalA, goalB).
  const pair = (
    sizeA: number, sizeB: number, nMoves: number,
    moveA: Uint16Array, moveB: Uint16Array, goalA: number, goalB: number,
  ): Int8Array => {
    const dist = new Int8Array(sizeA * sizeB).fill(-1);
    const goal = goalA * sizeB + goalB;
    const q = new Int32Array(sizeA * sizeB);
    let head = 0;
    let tail = 0;
    dist[goal] = 0;
    q[tail++] = goal;
    while (head < tail) {
      const s = q[head++];
      const a = (s / sizeB) | 0;
      const b = s % sizeB;
      const d = dist[s];
      const aBase = a * nMoves;
      const bBase = b * nMoves;
      for (let m = 0; m < nMoves; m++) {
        const ns = moveA[aBase + m] * sizeB + moveB[bBase + m];
        if (dist[ns] === -1) {
          dist[ns] = d + 1;
          q[tail++] = ns;
        }
      }
    }
    return dist;
  };
  SLICE_TWIST_PRUN = pair(495, 2187, 18, SLICE_MOVE, TWIST_MOVE, SLICE_SOLVED, 0);
  SLICE_FLIP_PRUN = pair(495, 2048, 18, SLICE_MOVE, FLIP_MOVE, SLICE_SOLVED, 0);
  TWIST_FLIP_PRUN = pair(2187, 2048, 18, TWIST_MOVE, FLIP_MOVE, 0, 0);
  CP_MP_PRUN = pair(40320, 24, 10, CP_MOVE, M_MOVE, 0, 0);
  EP_MP_PRUN = pair(40320, 24, 10, EP_MOVE, M_MOVE, 0, 0);
  CPMIN = new Int8Array(40320);
  for (let cp = 0; cp < 40320; cp++) {
    let mn = 99;
    for (let mp = 0; mp < 24; mp++) {
      const v = CP_MP_PRUN[cp * 24 + mp];
      if (v < mn) mn = v;
    }
    CPMIN[cp] = mn;
  }

  // Exact phase-1 distances via symmetry classes (needs the move
  // tables above).
  buildSymmetries();
  buildFlipSliceClasses();
  buildPhase1Distance();
}

// Exact phase-1 distance from the symmetry-class table; states beyond
// the BFS depth cap fall back to the pairwise bound (their true
// distance exceeds the cap, so the fallback stays admissible).
const canonScratch = [0, 0];
function phase1Heuristic(tw: number, fl: number, sl: number): number {
  canonP1(tw, fl * 495 + sl, canonScratch);
  const v = TW_FSR[canonScratch[0] * FS_NCLASSES + canonScratch[1]];
  if (v >= 0) return v;
  const a = SLICE_TWIST_PRUN[sl * 2187 + tw];
  const b = SLICE_FLIP_PRUN[sl * 2048 + fl];
  const c = TWIST_FLIP_PRUN[tw * 2048 + fl];
  const m = a > b ? (a > c ? a : c) : (b > c ? b : c);
  return m > P1_BFS_DEPTH + 1 ? m : P1_BFS_DEPTH + 1;
}

function phase2Heuristic(cp: number, ep: number, mp: number): number {
  const a = CP_MP_PRUN[cp * 24 + mp];
  const b = EP_MP_PRUN[ep * 24 + mp];
  return a > b ? a : b;
}

// ---------------------------------------------------------------------------
// Search. Node-budgeted (deterministic) depth-first search in both phases,
// with candidates ordered by child heuristic. The whole run is budgeted
// by WORK, never by the wall clock, so two executions of the same input
// write the same bytes.
// ---------------------------------------------------------------------------
let nodesUsed = 0;
let nodeLimit = 0;
let aborted = false;

const MAX_DEPTH = 20;

// Phase-2 search state, indexed by depth. Candidate lists carry the
// child coordinates computed at generation time, so descending does not
// recompute them.
const p2cp = new Int32Array(MAX_DEPTH + 1);
const p2ep = new Int32Array(MAX_DEPTH + 1);
const p2mp = new Int32Array(MAX_DEPTH + 1);
const p2face = new Int32Array(MAX_DEPTH + 1);
const p2path = new Int32Array(MAX_DEPTH + 1);
const p2next = new Int32Array(MAX_DEPTH + 1);
const p2candN = new Int32Array(MAX_DEPTH + 1);
const p2cand: Int32Array[] = [];
const p2candH: Int32Array[] = [];
const p2candCp: Int32Array[] = [];
const p2candEp: Int32Array[] = [];
const p2candMp: Int32Array[] = [];
for (let d = 0; d <= MAX_DEPTH; d++) {
  p2cand.push(new Int32Array(10));
  p2candH.push(new Int32Array(10));
  p2candCp.push(new Int32Array(10));
  p2candEp.push(new Int32Array(10));
  p2candMp.push(new Int32Array(10));
}
let p2foundLen = -1;

// Phase-2 transposition memo: states already proven to have no solution
// within a given remaining depth are not re-explored. The key packs the
// coordinates and the previous face (move restrictions depend on it);
// the value is the largest remaining depth at which the state failed.
// Entries are generation-stamped per search, and collisions only ever
// lose pruning power, never correctness.
const MEMO_SIZE = 1 << 21;
const MEMO_MASK = MEMO_SIZE - 1;
const memoKey = new Float64Array(MEMO_SIZE);
const memoDepth = new Int32Array(MEMO_SIZE);
const memoGen = new Int32Array(MEMO_SIZE);
let memoGeneration = 0;

function memoIndex(key: number): number {
  const lo = key % 4294967296;
  const hi = Math.floor(key / 4294967296);
  return (Math.imul(lo, 2654435761) ^ Math.imul(hi, 40503)) & MEMO_MASK;
}

function memoKeyOf(cp: number, ep: number, mp: number, prevFace: number): number {
  return ((cp * 40320 + ep) * 24 + mp) * 7 + (prevFace + 1);
}

// True when this state is already known to fail with at least `room`
// moves remaining.
function memoHit(cp: number, ep: number, mp: number, prevFace: number, room: number): boolean {
  const key = memoKeyOf(cp, ep, mp, prevFace);
  let idx = memoIndex(key);
  for (let probe = 0; probe < 8; probe++) {
    if (memoGen[idx] !== memoGeneration) return false;
    if (memoKey[idx] === key) return memoDepth[idx] >= room;
    idx = (idx + 1) & MEMO_MASK;
  }
  return false;
}

function memoStore(cp: number, ep: number, mp: number, prevFace: number, room: number): void {
  const key = memoKeyOf(cp, ep, mp, prevFace);
  let idx = memoIndex(key);
  for (let probe = 0; probe < 8; probe++) {
    if (memoGen[idx] !== memoGeneration || memoKey[idx] === key) {
      if (memoGen[idx] === memoGeneration && memoKey[idx] === key && memoDepth[idx] >= room) return;
      memoGen[idx] = memoGeneration;
      memoKey[idx] = key;
      memoDepth[idx] = room;
      return;
    }
    idx = (idx + 1) & MEMO_MASK;
  }
  memoGen[idx] = memoGeneration;
  memoKey[idx] = key;
  memoDepth[idx] = room;
}

// Generate the ordered candidate list for the phase-2 node at depth d.
// Returns false when the node has no candidate within the bound.
function p2Enter(d: number, limit: number): boolean {
  // Phase-2 nodes cost several times a phase-1 node (candidate
  // ordering plus memo probes), so they are weighted in the budget.
  nodesUsed += 3;
  if (nodesUsed >= nodeLimit) {
    aborted = true;
    return false;
  }
  const cp = p2cp[d];
  const ep = p2ep[d];
  const mp = p2mp[d];
  if (d >= limit) return false;
  const prevFace = p2face[d];
  // The memo pays off only with several moves of room left.
  if (limit - d > 2 && memoHit(cp, ep, mp, prevFace, limit - d)) return false;
  const cand = p2cand[d];
  const candH = p2candH[d];
  const candCp = p2candCp[d];
  const candEp = p2candEp[d];
  const candMp = p2candMp[d];
  const cpBase = cp * 10;
  const epBase = ep * 10;
  const mpBase = mp * 10;
  const room = limit - d - 1;
  let n = 0;
  for (let k = 0; k < 10; k++) {
    const face = P2_FACE[k];
    if (face === prevFace) continue;
    if (prevFace >= 0 && face === OPPOSITE[prevFace] && face < prevFace) continue;
    const ncp = CP_MOVE[cpBase + k];
    const nep = EP_MOVE[epBase + k];
    const nmp = M_MOVE[mpBase + k];
    const a = CP_MP_PRUN[ncp * 24 + nmp];
    const b = EP_MP_PRUN[nep * 24 + nmp];
    const h = a > b ? a : b;
    if (h > room) continue;
    // Insertion sort by child heuristic, ties by move index.
    let i = n;
    while (i > 0 && candH[i - 1] > h) {
      cand[i] = cand[i - 1];
      candH[i] = candH[i - 1];
      candCp[i] = candCp[i - 1];
      candEp[i] = candEp[i - 1];
      candMp[i] = candMp[i - 1];
      i--;
    }
    cand[i] = k;
    candH[i] = h;
    candCp[i] = ncp;
    candEp[i] = nep;
    candMp[i] = nmp;
    n++;
  }
  p2candN[d] = n;
  p2next[d] = 0;
  if (n === 0 && limit - d > 2) memoStore(cp, ep, mp, prevFace, limit - d);
  return n > 0;
}

// Depth-limited phase-2 DFS. On success p2path[1..p2foundLen] holds the
// solution moves (18-move indices).
function phase2Search(cp0: number, ep0: number, mp0: number, limitIn: number): boolean {
  // No phase-2 solution needs more than 18 moves (the subgroup's diameter).
  const limit = Math.min(limitIn, 18);
  p2foundLen = -1;
  memoGeneration++;
  p2cp[0] = cp0;
  p2ep[0] = ep0;
  p2mp[0] = mp0;
  p2face[0] = -1;
  if (cp0 === 0 && ep0 === 0 && mp0 === 0) {
    p2foundLen = 0;
    return true;
  }
  if (!p2Enter(0, limit)) return false;
  let d = 0;
  while (d >= 0) {
    if (aborted) return false;
    if (p2next[d] >= p2candN[d]) {
      // Subtree exhausted without a solution: memoize the failure.
      if (limit - d > 2) memoStore(p2cp[d], p2ep[d], p2mp[d], p2face[d], limit - d);
      d--;
      continue;
    }
    const ci = p2next[d]++;
    const k = p2cand[d][ci];
    const nd = d + 1;
    p2cp[nd] = p2candCp[d][ci];
    p2ep[nd] = p2candEp[d][ci];
    p2mp[nd] = p2candMp[d][ci];
    p2face[nd] = P2_FACE[k];
    p2path[nd] = P2_MOVES[k];
    if (p2cp[nd] === 0 && p2ep[nd] === 0 && p2mp[nd] === 0) {
      nodesUsed += 3;
      if (nodesUsed >= nodeLimit) {
        aborted = true;
        return false;
      }
      p2foundLen = nd;
      return true;
    }
    if (p2Enter(nd, limit)) {
      d = nd;
    }
    // else: pruned or no candidates; stay at depth d and try the next.
  }
  return false;
}

// ---------------------------------------------------------------------------
// Phase-1 enumeration as a resumable state machine. The DFS state lives
// in flat arrays inside the state object, so an orientation's search can
// pause at a budget boundary and resume later without re-enumerating
// anything. Candidate lists carry child coordinates computed at
// generation time. The corner and edge permutations are not tracked per
// node; at a G1 arrival they are recovered by replaying the path, and
// most arrivals are filtered out by a corner-only bound before the edge
// replay runs.
// ---------------------------------------------------------------------------
const MOVE_FACE = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5];

// One collected G1 arrival: its phase-1 moves and phase-2 coordinates.
interface Arrival {
  h2: number;
  cp: number;
  ep: number;
  mp: number;
  moves: number[];
}

interface P1State {
  cube: Cubie;
  rootCp: number;
  target: number;
  started: boolean;
  done: boolean;
  d: number;
  tw: Int32Array;
  fl: Int32Array;
  sl: Int32Array;
  face: Int32Array;
  path: Int32Array;
  next: Int32Array;
  candN: Int32Array;
  cand: Int32Array;
  candTw: Int32Array;
  candFl: Int32Array;
  candSl: Int32Array;
  candH: Int32Array;
  arrivals: Arrival[];
}

function newP1State(cube: Cubie): P1State {
  return {
    cube,
    rootCp: cornerPermOf(cube.cp),
    target: 0,
    started: false,
    done: false,
    d: 0,
    tw: new Int32Array(MAX_DEPTH + 1),
    fl: new Int32Array(MAX_DEPTH + 1),
    sl: new Int32Array(MAX_DEPTH + 1),
    face: new Int32Array(MAX_DEPTH + 1),
    path: new Int32Array(MAX_DEPTH + 1),
    next: new Int32Array(MAX_DEPTH + 1),
    candN: new Int32Array(MAX_DEPTH + 1),
    cand: new Int32Array((MAX_DEPTH + 1) * 18),
    candTw: new Int32Array((MAX_DEPTH + 1) * 18),
    candFl: new Int32Array((MAX_DEPTH + 1) * 18),
    candSl: new Int32Array((MAX_DEPTH + 1) * 18),
    candH: new Int32Array((MAX_DEPTH + 1) * 18),
    arrivals: [],
  };
}

function p1Reset(st: P1State, target: number): void {
  st.target = target;
  st.started = false;
  st.done = false;
  st.d = 0;
  st.arrivals = [];
  st.tw[0] = twistOf(st.cube.co);
  st.fl[0] = flipOf(st.cube.eo);
  st.sl[0] = sliceOf(st.cube.ep);
  st.face[0] = -1;
}

function p1AtG1(st: P1State, d: number): boolean {
  return st.tw[d] === 0 && st.fl[d] === 0 && st.sl[d] === SLICE_SOLVED;
}

// Generate the candidate list for the node at depth d, ordered by
// child heuristic (most promising first, so a budget pause mid-
// enumeration still leaves good arrivals collected). The heuristic
// bound filters children that cannot reach G1 within the target
// depth. Returns false when no candidate survives.
function p1Gen(st: P1State, d: number): boolean {
  if (d >= st.target) return false;
  const tw = st.tw[d];
  const fl = st.fl[d];
  const sl = st.sl[d];
  const prevFace = st.face[d];
  const base = d * 18;
  const room = st.target - d - 1;
  const twBase = tw * 18;
  const flBase = fl * 18;
  const slBase = sl * 18;
  let n = 0;
  for (let m = 0; m < 18; m++) {
    const face = MOVE_FACE[m];
    if (face === prevFace) continue;
    if (prevFace >= 0 && face === OPPOSITE[prevFace] && face < prevFace) continue;
    const ntw = TWIST_MOVE[twBase + m];
    const nfl = FLIP_MOVE[flBase + m];
    const nsl = SLICE_MOVE[slBase + m];
    // Cheap pairwise prefilter (small, cache-resident tables) before
    // the exact lookup into the large distance table.
    if (SLICE_TWIST_PRUN[nsl * 2187 + ntw] > room) continue;
    if (SLICE_FLIP_PRUN[nsl * 2048 + nfl] > room) continue;
    if (TWIST_FLIP_PRUN[ntw * 2048 + nfl] > room) continue;
    const h = phase1Heuristic(ntw, nfl, nsl);
    if (h > room) continue;
    let i = n;
    while (i > 0 && st.candH[base + i - 1] > h) {
      st.cand[base + i] = st.cand[base + i - 1];
      st.candTw[base + i] = st.candTw[base + i - 1];
      st.candFl[base + i] = st.candFl[base + i - 1];
      st.candSl[base + i] = st.candSl[base + i - 1];
      st.candH[base + i] = st.candH[base + i - 1];
      i--;
    }
    st.cand[base + i] = m;
    st.candTw[base + i] = ntw;
    st.candFl[base + i] = nfl;
    st.candSl[base + i] = nsl;
    st.candH[base + i] = h;
    n++;
  }
  st.candN[d] = n;
  st.next[d] = 0;
  return n > 0;
}

// Record a G1 arrival at depth d, if its phase-2 heuristic is within
// the bound (arrivals above the bound can never improve the incumbent
// at this depth).
function p1Emit(st: P1State, d: number, limit2Bound: number): void {
  let cp = st.rootCp;
  for (let i = 1; i <= d; i++) cp = CP18_MOVE[cp * 18 + st.path[i]];
  if (CPMIN[cp] > limit2Bound) return;
  const epArr = new Int32Array(12);
  for (let i = 0; i < 12; i++) epArr[i] = st.cube.ep[i];
  const tmp = new Int32Array(12);
  for (let i = 1; i <= d; i++) {
    const mEp = MOVE_EP[st.path[i]];
    for (let to = 0; to < 12; to++) tmp[to] = epArr[mEp[to]];
    epArr.set(tmp);
  }
  let epUD = 0;
  for (let i = 0; i < 8; i++) {
    let c = 0;
    for (let j = i + 1; j < 8; j++) if (epArr[j] < epArr[i]) c++;
    epUD += c * FACT[7 - i];
  }
  let mp = 0;
  for (let i = 0; i < 4; i++) {
    let c = 0;
    for (let j = i + 1; j < 4; j++) if (epArr[8 + j] < epArr[8 + i]) c++;
    mp += c * FACT[3 - i];
  }
  const h2 = phase2Heuristic(cp, epUD, mp);
  if (h2 > limit2Bound) return;
  const moves: number[] = [];
  for (let i = 1; i <= d; i++) moves.push(st.path[i]);
  st.arrivals.push({ h2, cp, ep: epUD, mp, moves });
  // Keep memory bounded: periodically compact to the most promising
  // arrivals. Early in a cube's search the bound is loose and arrivals
  // number in the millions; only the smallest-h2 ones can matter.
  if (st.arrivals.length >= 40000) {
    st.arrivals.sort((a, b) => a.h2 - b.h2);
    st.arrivals.length = 8000;
  }
}

// Run the enumeration until the node budget (nodeLimit) is spent or the
// enumeration completes. Pausing is clean: the state resumes exactly
// where it stopped.
function p1Step(st: P1State, limit2Bound: number): void {
  if (!st.started) {
    st.started = true;
    nodesUsed++;
      if (st.target === 0) {
      if (p1AtG1(st, 0)) p1Emit(st, 0, limit2Bound);
      st.done = true;
      return;
    }
    if (!p1Gen(st, 0)) {
      st.done = true;
      return;
    }
    st.d = 0;
  }
  let d = st.d;
  while (d >= 0) {
    if (nodesUsed >= nodeLimit) {
      st.d = d;
      return;
    }
    if (st.next[d] >= st.candN[d]) {
      d--;
      continue;
    }
    const base = d * 18;
    const ci = st.next[d]++;
    const m = st.cand[base + ci];
    const nd = d + 1;
    st.tw[nd] = st.candTw[base + ci];
    st.fl[nd] = st.candFl[base + ci];
    st.sl[nd] = st.candSl[base + ci];
    st.face[nd] = MOVE_FACE[m];
    st.path[nd] = m;
    nodesUsed++;
      if (p1AtG1(st, nd)) {
      if (nd === st.target) p1Emit(st, nd, limit2Bound);
      // Reached G1 before the target depth: extensions are the same
      // solution padded, and the unpadded form is enumerated at its own
      // depth with strictly more phase-2 room. Do not descend.
      continue;
    }
    if (p1Gen(st, nd)) {
      d = nd;
    }
  }
  st.done = true;
}

// The six orientations of a cube: three axes, each as the cube and its
// inverse. Prepared once per cube.
interface Orientation {
  cube: Cubie;
  rot: Rotation;
  inverted: boolean;
}

function orientationsOf(cube: Cubie): Orientation[] {
  const out: Orientation[] = [];
  for (const rot of ROTATIONS) {
    const rc = rotateCubie(cube, rot);
    out.push({ cube: rc, rot, inverted: false });
    out.push({ cube: invertCubie(rc), rot, inverted: true });
  }
  return out;
}

// One orientation's resumable search: phase-1 depths ascending; for
// each depth, enumeration collects arrivals, then phase 2 works them
// in heuristic order. Only solutions strictly shorter than the
// incumbent are accepted.
interface OrientSearch {
  o: Orientation;
  p1: P1State;
  d1: number;
  d1max: number;
  phase: number; // 0 = enumerating, 1 = phase 2 over arrivals, 2 = done
  // Phase-2 work state: arrivals are tried with a per-call node cap;
  // arrivals whose proof exceeds the cap are deferred to a later pass
  // with a larger cap, so one hard arrival cannot starve the rest.
  work: Arrival[];
  nextWork: Arrival[];
  cursor: number;
  cap: number;
}

function newOrientSearch(o: Orientation): OrientSearch {
  const p1 = newP1State(o.cube);
  const lb1 = phase1Heuristic(twistOf(o.cube.co), flipOf(o.cube.eo), sliceOf(o.cube.ep));
  p1Reset(p1, lb1);
  // Phase-1 depths beyond lb1 + 5 (or 13) cost enormous enumeration
  // for arrivals that can only win with a near-zero phase 2; the
  // budget is better spent on other orientations and cubes.
  return { o, p1, d1: lb1, d1max: Math.min(13, lb1 + 5), phase: 0, work: [], nextWork: [], cursor: 0, cap: 0 };
}

// Advance one orientation within the current nodeLimit, improving on
// `best`. Returns the improved solution (mapped back to the original
// cube) or null.
function stepOrient(os: OrientSearch, best: number): { sol: number[]; len: number } | null {
  let improved: { sol: number[]; len: number } | null = null;
  while (nodesUsed < nodeLimit && os.phase !== 2) {
    if (os.d1 > os.d1max || os.d1 >= best) {
      os.phase = 2;
      break;
    }
    if (os.phase === 0) {
      p1Step(os.p1, best - 1 - os.d1);
      if (os.p1.done) {
        os.p1.arrivals.sort((a, b) => a.h2 - b.h2);
        os.work = os.p1.arrivals;
        os.nextWork = [];
        os.cursor = 0;
        os.cap = 40000;
        os.phase = 1;
      } else {
        break; // budget spent mid-enumeration; resume next slice
      }
    } else {
      const sliceLimit = nodeLimit;
      let budgetSpent = false;
      while (os.cursor < os.work.length) {
        const a = os.work[os.cursor];
        const limit2 = best - 1 - os.d1;
        if (a.h2 > limit2) {
          os.cursor = os.work.length; // sorted: the rest fail too
          break;
        }
        if (nodesUsed >= sliceLimit) {
          budgetSpent = true;
          break;
        }
              nodeLimit = Math.min(sliceLimit, nodesUsed + os.cap);
        const found = phase2Search(a.cp, a.ep, a.mp, limit2);
        nodeLimit = sliceLimit;
        if (aborted) {
          aborted = false;
          if (nodesUsed >= sliceLimit) {
            budgetSpent = true;
            break; // cursor stays: retry this arrival next slice
          }
          os.nextWork.push(a); // proof exceeded the cap: defer
          os.cursor++;
          continue;
        }
        os.cursor++;
        if (found) {
          const sol = a.moves.slice();
          for (let i = 1; i <= p2foundLen; i++) sol.push(p2path[i]);
          best = sol.length;
          improved = { sol: mapSolutionBack(sol, os.o.rot, os.o.inverted), len: best };
          if (best <= os.d1 + 1) os.cursor = os.work.length;
        }
      }
      if (budgetSpent) break;
      if (os.cursor >= os.work.length) {
        if (os.nextWork.length > 0) {
          // Next pass over deferred arrivals with a larger cap. The
          // final pass is uncapped (bounded only by the slice budget).
          const limit2 = best - 1 - os.d1;
          os.work = os.nextWork.filter((a) => a.h2 <= limit2);
          os.nextWork = [];
          os.cursor = 0;
          os.cap = os.cap >= 10000000 ? Number.MAX_SAFE_INTEGER : os.cap * 16;
          if (os.work.length === 0) {
            os.d1++;
            if (os.d1 > os.d1max || os.d1 >= best) {
              os.phase = 2;
              break;
            }
            p1Reset(os.p1, os.d1);
            os.phase = 0;
          }
        } else {
          os.d1++;
          if (os.d1 > os.d1max || os.d1 >= best) {
            os.phase = 2;
            break;
          }
          p1Reset(os.p1, os.d1);
          os.phase = 0;
        }
      }
    }
  }
  return improved;
}

// Advance one cube's six orientation searches within a node budget, in
// rounds of growing slices so diversity comes early and depth later.
// The searches persist across calls, so a later call continues exactly
// where the previous one stopped.
function advanceCube(
  searches: OrientSearch[], budget: number,
  best: number, bestSol: number[] | null,
): { sol: number[] | null; len: number } {
  const end = nodesUsed + budget;
  let slice = Math.max(150000, Math.floor(budget / 24));
  while (nodesUsed < end && best > 14) {
    let anyActive = false;
    for (const os of searches) {
      if (os.phase === 2) continue;
      anyActive = true;
      nodeLimit = Math.min(end, nodesUsed + slice);
      const r = stepOrient(os, best);
      if (r && r.len < best) {
        best = r.len;
        bestSol = r.sol;
      }
      if (nodesUsed >= end || best <= 14) break;
    }
    if (!anyActive) break;
    slice *= 2;
  }
  return { sol: bestSol, len: best };
}

// Entry point. Budget: a fixed total number of search nodes for the set,
// sized to finish well inside the 60 s wall on one CPU. The first pass
// gives every cube an equal share; the second pass spends the rest in
// chunks on the cube with the longest current solution.
// ---------------------------------------------------------------------------
const TOTAL_NODE_BUDGET = 45000000;

function main(): void {
  buildTables();
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  interface Job {
    id: string;
    searches: OrientSearch[] | null;
    sol: number[] | null;
    len: number;
    exhausted: boolean;
  }
  const jobs: Job[] = [];
  for (const id of ids) {
    const facelets = readFileSync(join(I, id, 'cube.txt'), 'utf8').trim();
    const cube = fromFacelets(facelets);
    jobs.push({
      id,
      searches: cube ? orientationsOf(cube).map(newOrientSearch) : null,
      sol: null,
      len: 31,
      exhausted: false,
    });
  }
  const solvable = jobs.filter((j) => j.searches !== null);
  if (solvable.length > 0) {
    // First pass: 30% of the budget split evenly; the rest is spent
    // adaptively on the cubes that are still longest.
    const firstShare = Math.floor(TOTAL_NODE_BUDGET * 0.3 / solvable.length);
    for (const j of solvable) {
      const before = nodesUsed;
      const r = advanceCube(j.searches as OrientSearch[], firstShare, j.len, j.sol);
      j.sol = r.sol;
      j.len = r.len;
      if (nodesUsed === before) j.exhausted = true;
    }
    // Second pass: chunks to the longest current solution.
    const chunk = Math.max(400000, Math.floor(TOTAL_NODE_BUDGET / 40));
    while (nodesUsed < TOTAL_NODE_BUDGET) {
      let target: Job | null = null;
      for (const j of solvable) {
        if (j.len <= 14 || j.exhausted) continue;
        if (target === null || j.len > target.len) target = j;
      }
      if (target === null) break;
      const before = nodesUsed;
      const r = advanceCube(
        target.searches as OrientSearch[],
        Math.min(chunk, TOTAL_NODE_BUDGET - nodesUsed),
        target.len,
        target.sol,
      );
      target.sol = r.sol;
      target.len = r.len;
      if (nodesUsed === before) target.exhausted = true;
    }
  }
  for (const j of jobs) {
    mkdirSync(join(O, j.id), { recursive: true });
    writeFileSync(join(O, j.id, 'solution.txt'), (j.sol ?? []).map((m) => MOVE_NAMES[m]).join(' ') + '\n');
  }
}

main();
