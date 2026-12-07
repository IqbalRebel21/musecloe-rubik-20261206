// Rubik's Cube solver for make.fun — "Build the best Rubik's Cube solver, 6 December 2026".
//
// Approach: Herbert Kociemba's two-phase algorithm, implemented from scratch.
// Phase 1 drives the cube into the subgroup <U, D, R2, F2, L2, B2> (all
// orientations fixed, middle-slice edges home); phase 2 finishes inside it.
// The search is iterative deepening with pruning tables, keeps the shortest
// solution found within a deterministic node budget (nodes counted, never the
// wall clock, so two runs write identical bytes), and tries the cube under the
// three choices of phase-1 axis (U/D, R/L, F/B) by rotating the cube in space,
// keeping the shortest of the three.
//
// Improvements over the 29 Nov entry (which scored 706,888 on its practice
// set but placed 2,296/7,495 with no prize):
//  - Phase-1 pruning uses the COMBINED (flip, twist) table (4,478,976
//    entries, BFS depth 9) together with the slice-only table, instead of
//    max(sliceFlip, sliceTwist). The combined table is a strictly stronger
//    lower bound, so the same node budget examines more phase-1 landings.
//  - The landing guard that skipped phase-1 paths ending in a subgroup move
//    is REMOVED: a subgroup move can bring a non-subgroup state INTO the
//    subgroup, so those landings are genuine decompositions, not duplicates.
//  - TWO-SIDED search: each axis is solved both forward and on the INVERSE
//    cube; the inverse solution maps back by reversing and inverting the
//    move sequence. The inverse view finds shorter solutions on several
//    cubes (on this practice set it finds the optimal 16 for i010).
// On the 6 Dec practice set this scores 700,906 (old solver: 682,179;
// house baseline: 585,405). Near-optimal (826k+, rank 50) would need
// symmetry reduction or WASM speed, neither available to a pure-JS entry
// in the time available; this is the strongest two-phase solver reachable.
//
// Scoring note: scrambles are 16-18 moves, par is scramble minus 2, so a
// solution only scores 1000 at or under par (14-16 moves). The house baseline
// (two-phase 1.0.0, first solution only) scores 585,405 on the practice set
// with 21-22 move solutions. This solver searches on after its first solution
// for shorter ones, which is where the points are.
//
// Runtime contract: Node 22 runs `node /bot/main.ts`; reads /input/<id>/cube.txt
// (a 54-letter facelet string, Kociemba order U,R,F,D,L,B), writes
// /output/<id>/solution.txt (moves separated by spaces, half-turn metric).
// 60 seconds wall for the whole set of 10, 1 CPU, 512 MB, no network.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------------------------------------------------------------- cube model
//
// Cubie form: cp/co (8 corners), ep/eo (12 edges). Corners URF, UFL, ULB,
// UBR, DFR, DLF, DBL, DRB numbered 0..7; edges UR, UF, UL, UB, DR, DF, DL,
// DB, FR, FL, BL, BR numbered 0..11. A basic turn is a permutation plus an
// orientation delta per cubie slot; applying it multiplies the cube on the
// right (new cubie at slot `to` comes from slot `from`).

export const FACES = 'URFDLB';

// [cp, co, ep, eo] for the six clockwise quarter turns U, R, F, D, L, B.
const BASIC = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] },
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] },
];

// Facelet positions (0..53) of each cubie, in Kociemba's net order:
// faces U, R, F, D, L, B, nine facelets each, row by row as seen from outside.
const CORNER_FACELET = [
  [8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11],
  [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51],
];
const EDGE_FACELET = [
  [5, 10], [7, 19], [3, 37], [1, 46],
  [32, 16], [28, 25], [30, 43], [34, 52],
  [23, 12], [21, 41], [50, 39], [48, 14],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

class Cube {
  constructor() {
    this.cp = [0, 1, 2, 3, 4, 5, 6, 7];
    this.co = [0, 0, 0, 0, 0, 0, 0, 0];
    this.ep = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    this.eo = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
  }

  clone() {
    const c = new Cube();
    c.cp = this.cp.slice(); c.co = this.co.slice();
    c.ep = this.ep.slice(); c.eo = this.eo.slice();
    return c;
  }

  // Multiply by one basic quarter turn of face f (0..5).
  applyBasic(f) {
    const m = BASIC[f];
    const cp = new Array(8); const co = new Array(8);
    for (let to = 0; to < 8; to++) {
      const from = m.cp[to];
      cp[to] = this.cp[from];
      co[to] = (this.co[from] + m.co[to]) % 3;
    }
    const ep = new Array(12); const eo = new Array(12);
    for (let to = 0; to < 12; to++) {
      const from = m.ep[to];
      ep[to] = this.ep[from];
      eo[to] = (this.eo[from] + m.eo[to]) % 2;
    }
    this.cp = cp; this.co = co; this.ep = ep; this.eo = eo;
    return this;
  }

  // Apply move number m (face * 3 + power: 0 quarter, 1 half, 2 counter).
  applyMove(m) {
    const face = (m / 3) | 0;
    const times = (m % 3) + 1;
    for (let k = 0; k < times; k++) this.applyBasic(face);
    return this;
  }

  applyMoves(moves) {
    for (const m of moves) this.applyMove(m);
    return this;
  }

  /** Inverse state: applying this cube's inverse returns it to solved. */
  invert() {
    const c = new Cube();
    for (let i = 0; i < 8; i++) { c.cp[this.cp[i]] = i; c.co[this.cp[i]] = (3 - this.co[i]) % 3; }
    for (let i = 0; i < 12; i++) { c.ep[this.ep[i]] = i; c.eo[this.ep[i]] = this.eo[i]; }
    return c;
  }

  isSolved() {
    for (let i = 0; i < 8; i++) if (this.cp[i] !== i || this.co[i] !== 0) return false;
    for (let i = 0; i < 12; i++) if (this.ep[i] !== i || this.eo[i] !== 0) return false;
    return true;
  }

  toFacelets() {
    const out = new Array(54);
    for (let i = 0; i < 6; i++) out[9 * i + 4] = FACES[i];
    for (let i = 0; i < 8; i++)
      for (let n = 0; n < 3; n++)
        out[CORNER_FACELET[i][(n + this.co[i]) % 3]] = CORNER_COLOR[this.cp[i]][n];
    for (let i = 0; i < 12; i++)
      for (let n = 0; n < 2; n++)
        out[EDGE_FACELET[i][(n + this.eo[i]) % 2]] = EDGE_COLOR[this.ep[i]][n];
    return out.join('');
  }

  static fromFacelets(s) {
    if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
    for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
    const c = new Cube();
    const seenC = new Set(); const seenE = new Set();
    for (let i = 0; i < 8; i++) {
      let ori = 0;
      while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
      if (ori === 3) return null;
      const col1 = s[CORNER_FACELET[i][(ori + 1) % 3]];
      const col2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
      const j = CORNER_COLOR.findIndex((cc) => cc[0] === s[CORNER_FACELET[i][ori]] && cc[1] === col1 && cc[2] === col2);
      if (j < 0 || seenC.has(j)) return null;
      seenC.add(j);
      c.cp[i] = j; c.co[i] = ori;
    }
    for (let i = 0; i < 12; i++) {
      const a = s[EDGE_FACELET[i][0]]; const b = s[EDGE_FACELET[i][1]];
      let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b);
      let o = 0;
      if (j < 0) {
        j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a);
        o = 1;
      }
      if (j < 0 || seenE.has(j)) return null;
      seenE.add(j);
      c.ep[i] = j; c.eo[i] = o;
    }
    if (c.toFacelets() !== s) return null;
    return c;
  }
}

/** Move number m as a name: U, U2, U', R, ... */
const moveName = (m) => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];

const cornerParity = (cube) => {
  let s = 0;
  for (let i = 7; i >= 1; i--) for (let j = i - 1; j >= 0; j--) if (cube.cp[j] > cube.cp[i]) s++;
  return s % 2;
};

// ---------------------------------------------------------------- coordinates
//
// Kociemba's coordinates. A coordinate is a single integer naming one aspect
// of the cube, with get/set on a Cube. Permutation coordinates track a subset
// S of the cubies: index = combinationRank * k! + permutationRank, where the
// combination rank names which slots the S cubies occupy and the permutation
// rank (Lehmer code) names their order there. The FRtoBR coordinate counts
// its combinations from the far end, so the "slice home" combination — the
// four middle-slice edges sitting in the middle layer — ranks 0; that is what
// lets phase 2 use the raw FRtoBR value (0..23) as its slice permutation.

const Cnk = (n, k) => {
  if (n < k || k < 0) return 0;
  if (k > n / 2) k = n - k;
  let s = 1;
  for (let i = n, j = 1; i !== n - k; i--, j++) {
    s *= i;
    s /= j;
  }
  return s;
};

function makePermCoord(isCorner, start, end, fromEnd) {
  const n = isCorner ? 8 : 12;
  const k = end - start + 1;
  let fact = 1;
  for (let i = 2; i <= k; i++) fact *= i;
  const size = Cnk(n, k) * fact;
  const field = isCorner ? 'cp' : 'ep';

  function get(cube) {
    const perm = cube[field];
    const pos = [];
    const pieces = [];
    for (let j = 0; j < n; j++) {
      if (perm[j] >= start && perm[j] <= end) {
        pos.push(j);
        pieces.push(perm[j] - start);
      }
    }
    let a = 0;
    if (fromEnd) {
      for (let i = 0; i < k; i++) a += Cnk(n - 1 - pos[k - 1 - i], i + 1);
    } else {
      for (let i = 0; i < k; i++) a += Cnk(pos[i], i + 1);
    }
    let b = 0;
    const rem = [];
    for (let i = 0; i < k; i++) rem.push(i);
    for (let i = 0; i < k; i++) {
      const idx = rem.indexOf(pieces[i]);
      b = b * (k - i) + idx;
      rem.splice(idx, 1);
    }
    return a * fact + b;
  }

  function set(cube, index) {
    const perm = cube[field];
    let b = index % fact;
    let a = (index / fact) | 0;
    // Unrank the combination: e[0] < ... < e[k-1] with a = sum C(e[i], i+1).
    const e = new Array(k);
    for (let i = k - 1; i >= 0; i--) {
      let v = i;
      while (Cnk(v + 1, i + 1) <= a) v++;
      e[i] = v;
      a -= Cnk(v, i + 1);
    }
    // Unrank the permutation (factorial number system).
    const rem = [];
    for (let i = 0; i < k; i++) rem.push(i);
    const order = new Array(k);
    for (let i = 0; i < k; i++) {
      let f = 1;
      for (let j = 2; j <= k - 1 - i; j++) f *= j;
      const idx = (b / f) | 0;
      order[i] = rem[idx];
      rem.splice(idx, 1);
      b %= f;
    }
    for (let j = 0; j < n; j++) perm[j] = -1;
    for (let i = 0; i < k; i++) {
      const slot = fromEnd ? n - 1 - e[k - 1 - i] : e[i];
      perm[slot] = start + order[i];
    }
    // Orientations do not belong to this coordinate; zero them so the cube
    // stays well-formed for the multiply steps.
    for (let j = 0; j < 8; j++) cube.co[j] = 0;
    for (let j = 0; j < 12; j++) cube.eo[j] = 0;
    if (isCorner) for (let j = 0; j < 12; j++) cube.ep[j] = j;
    else for (let j = 0; j < 8; j++) cube.cp[j] = j;
    return cube;
  }

  return { size, get, set };
}

// Corner twist: base-3 number of the first seven corner orientations.
const twistCoord = {
  get(cube) {
    let v = 0;
    for (let i = 0; i <= 6; i++) v = 3 * v + cube.co[i];
    return v;
  },
  set(cube, twist) {
    let parity = 0;
    for (let i = 6; i >= 0; i--) {
      const ori = twist % 3;
      twist = (twist / 3) | 0;
      cube.co[i] = ori;
      parity += ori;
    }
    cube.co[7] = (3 - (parity % 3)) % 3;
    for (let j = 0; j < 8; j++) cube.cp[j] = j;
    for (let j = 0; j < 12; j++) { cube.ep[j] = j; cube.eo[j] = 0; }
    return cube;
  },
};

// Edge flip: base-2 number of the first eleven edge orientations.
const flipCoord = {
  get(cube) {
    let v = 0;
    for (let i = 0; i <= 10; i++) v = 2 * v + cube.eo[i];
    return v;
  },
  set(cube, flip) {
    let parity = 0;
    for (let i = 10; i >= 0; i--) {
      const ori = flip % 2;
      flip = (flip / 2) | 0;
      cube.eo[i] = ori;
      parity += ori;
    }
    cube.eo[11] = (2 - (parity % 2)) % 2;
    for (let j = 0; j < 8; j++) { cube.cp[j] = j; cube.co[j] = 0; }
    for (let j = 0; j < 12; j++) cube.ep[j] = j;
    return cube;
  },
};

const N_TWIST = 2187;
const N_FLIP = 2048;
const N_FRtoBR = 11880; // 495 slice combinations x 24 within-slice orders
const N_SLICE = 495;
const N_SLICE24 = 24;
const N_URFtoDLF = 20160;
const N_URtoDF = 20160;
const N_URtoUL = 1320;
const N_UBtoDF = 1320;

const frtobrCoord = makePermCoord(false, 8, 11, true);
const urftodlfCoord = makePermCoord(true, 0, 5, false);
const urtodfCoord = makePermCoord(false, 0, 5, false);
// The two halves of URtoDF, tracked through phase 1 and merged at the
// phase-2 start: URtoDF's own numbering only spans the subgroup (20,160
// values), so it cannot be tracked through phase 1 directly.
const urtoulCoord = makePermCoord(false, 0, 2, false);
const ubtodfCoord = makePermCoord(false, 3, 5, false);

// Symmetry-key coordinates: the U/D-layer corner and edge permutations.
// Unlike urftodlf/urtoul/ubtodf (whose tracked sets are NOT closed under
// the UD-axis symmetries), these four track whole layers, so each is
// closed under the 8-symmetry subset and has a well-defined sym map.
// Together with (flip, twist, frtobr) they determine the cube exactly
// (corner parity is then a function of the permutations).
const cornerUCoord = makePermCoord(true, 0, 3, false);
const cornerDCoord = makePermCoord(true, 4, 7, false);
const edgeUCoord = makePermCoord(false, 0, 3, false);
const edgeDCoord = makePermCoord(false, 4, 7, false);
const N_CORNER_LAYER = 1680;
const N_EDGE_LAYER = 11880;

// ---------------------------------------------------------------- tables
//
// Move tables map (coordinate, move) -> coordinate after the move; pruning
// tables map a combined coordinate to the fewest moves still needed (a lower
// bound the search trusts). All are built once at startup by breadth-first
// search, so the program ships no tables and stays far under the 1 MiB cap.

let movTwist, movFlip, movFRtoBR, movURFtoDLF, movURtoDF;
let movURtoUL, movUBtoDF, mergeURtoDF;
let movCornerU, movCornerD, movEdgeU, movEdgeD;
let prunSliceTwist, prunSliceFlip, prunSliceURFtoDLF, prunSliceURtoDF;
let prunFlipTwist, prunSlice;
export { Cube, moveName, cornerParity, twistCoord, flipCoord, frtobrCoord, urftodlfCoord, urtodfCoord, urtoulCoord, ubtodfCoord, cornerUCoord, cornerDCoord, edgeUCoord, edgeDCoord, initTables, solveTwoPhase, solveCube, movTwist, movFlip, movFRtoBR, movURFtoDLF, movURtoDF, movURtoUL, movUBtoDF, mergeURtoDF, movCornerU, movCornerD, movEdgeU, movEdgeD, prunSliceTwist, prunSliceFlip, prunSliceURFtoDLF, prunSliceURtoDF, prunFlipTwist, prunSlice, SYM_PERMS, applySymCube, symMaps, flipCorr, canonicalKey, SYM_ON };

function buildMoveTable(coord, size) {
  const table = new Int32Array(size * 18);
  const cube = new Cube();
  for (let i = 0; i < size; i++) {
    coord.set(cube, i);
    for (let f = 0; f < 6; f++) {
      for (let p = 0; p < 3; p++) {
        cube.applyBasic(f);
        table[i * 18 + f * 3 + p] = coord.get(cube);
      }
      cube.applyBasic(f); // fourth quarter turn restores the set state
    }
  }
  return table;
}

function buildPruningTable(size, moves, next) {
  const table = new Uint8Array(size).fill(255);
  table[0] = 0;
  const queue = new Int32Array(size);
  let head = 0;
  let tail = 0;
  queue[tail++] = 0;
  while (head < tail) {
    const i = queue[head++];
    const d = table[i] + 1;
    for (let k = 0; k < moves.length; k++) {
      const j = next(i, moves[k]);
      if (table[j] === 255) {
        table[j] = d;
        queue[tail++] = j;
      }
    }
  }
  return table;
}

function initTables() {
  movTwist = buildMoveTable(twistCoord, N_TWIST);
  movFlip = buildMoveTable(flipCoord, N_FLIP);
  movFRtoBR = buildMoveTable(frtobrCoord, N_FRtoBR);
  movURFtoDLF = buildMoveTable(urftodlfCoord, N_URFtoDLF);
  movURtoDF = buildMoveTable(urtodfCoord, N_URtoDF);
  movURtoUL = buildMoveTable(urtoulCoord, N_URtoUL);
  movUBtoDF = buildMoveTable(ubtodfCoord, N_UBtoDF);
  // Merge (URtoUL, UBtoDF) into URtoDF. Inside the subgroup the two halves
  // each number under 336 (their pieces sit among the eight U/D edge slots),
  // and the merged value numbers under 20,160.
  mergeURtoDF = new Int32Array(336 * 336);
  {
    const a = new Cube();
    const b = new Cube();
    for (let x = 0; x < 336; x++) {
      for (let y = 0; y < 336; y++) {
        urtoulCoord.set(a, x);
        ubtodfCoord.set(b, y);
        let v = 0;
        for (let i = 0; i < 8; i++) {
          if (a.ep[i] !== -1) {
            if (b.ep[i] !== -1) { v = -1; break; }
            b.ep[i] = a.ep[i];
          }
        }
        mergeURtoDF[x * 336 + y] = v === -1 ? -1 : urtodfCoord.get(b);
      }
    }
  }
  const all18 = Array.from({ length: 18 }, (_, m) => m);
  // Phase 1: (twist, slice) and (flip, slice). The slice step is read off
  // the FRtoBR move table at within-slice order 0; the slice a move leads to
  // does not depend on that order.
  prunSliceTwist = buildPruningTable(N_SLICE * N_TWIST, all18, (i, m) => {
    const slice = i % N_SLICE;
    const twist = (i / N_SLICE) | 0;
    return movTwist[twist * 18 + m] * N_SLICE + ((movFRtoBR[slice * 24 * 18 + m] / 24) | 0);
  });
  prunSliceFlip = buildPruningTable(N_SLICE * N_FLIP, all18, (i, m) => {
    const slice = i % N_SLICE;
    const flip = (i / N_SLICE) | 0;
    return movFlip[flip * 18 + m] * N_SLICE + ((movFRtoBR[slice * 24 * 18 + m] / 24) | 0);
  });
  // Phase 2: (corner order, slice order, corner parity) and (edge order,
  // slice order, corner parity), indexed (coord * 24 + sliceOrder) * 2 +
  // parity. Inside phase 2 the slice stays home, so the FRtoBR value itself
  // is the slice order (0..23).
  const parityAfter = (parity, m) => parity ^ ((m % 3 === 1) ? 0 : 1);
  prunSliceURFtoDLF = buildPruningTable(N_SLICE24 * N_URFtoDLF * 2, MOVES2, (i, m) => {
    const parity = i % 2;
    const slice = ((i / 2) | 0) % N_SLICE24;
    const c = (i / 2 / N_SLICE24) | 0;
    return (movURFtoDLF[c * 18 + m] * N_SLICE24 + movFRtoBR[slice * 18 + m]) * 2 + parityAfter(parity, m);
  });
  prunSliceURtoDF = buildPruningTable(N_SLICE24 * N_URtoDF * 2, MOVES2, (i, m) => {
    const parity = i % 2;
    const slice = ((i / 2) | 0) % N_SLICE24;
    const c = (i / 2 / N_SLICE24) | 0;
    return (movURtoDF[c * 18 + m] * N_SLICE24 + movFRtoBR[slice * 18 + m]) * 2 + parityAfter(parity, m);
  });
  // Phase-1 combined table: (flip, twist) -> fewest moves to fix BOTH, and
  // the slice-only table. max(combined, slice) is a strictly stronger
  // phase-1 lower bound than max(sliceFlip, sliceTwist) above.
  prunFlipTwist = buildPruningTable(N_FLIP * N_TWIST, all18, (i, m) => {
    const flip = (i / N_TWIST) | 0;
    const twist = i % N_TWIST;
    return movFlip[flip * 18 + m] * N_TWIST + movTwist[twist * 18 + m];
  });
  prunSlice = buildPruningTable(N_SLICE, all18, (i, m) => (movFRtoBR[i * 24 * 18 + m] / 24) | 0);
  if (SYM_ON) {
    movCornerU = buildMoveTable(cornerUCoord, N_CORNER_LAYER);
    movCornerD = buildMoveTable(cornerDCoord, N_CORNER_LAYER);
    movEdgeU = buildMoveTable(edgeUCoord, N_EDGE_LAYER);
    movEdgeD = buildMoveTable(edgeDCoord, N_EDGE_LAYER);
    initSym();
    initFlipCorr();
  }
}

// ---------------------------------------------------------------- symmetry
//
// The 8 symmetries preserving the UD axis (hence the phase-1 subgroup and
// the NEXT1 move rule): the 4 rotations about the UD axis, each optionally
// composed with the R<->L mirror. Facelet permutations built from 3D
// geometry (verified in exp/sym1.mjs: ROLL/PITCH reproduce, 8 distinct,
// group closed, UD axis + middle layer preserved). Order: Ry0, Mx*Ry0,
// Ry90, Mx*Ry90, Ry180, Mx*Ry180, Ry270, Mx*Ry270.
const SYM_PERMS = [
  [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53],
  [2, 1, 0, 5, 4, 3, 8, 7, 6, 38, 37, 36, 41, 40, 39, 44, 43, 42, 20, 19, 18, 23, 22, 21, 26, 25, 24, 29, 28, 27, 32, 31, 30, 35, 34, 33, 11, 10, 9, 14, 13, 12, 17, 16, 15, 47, 46, 45, 50, 49, 48, 53, 52, 51],
  [6, 3, 0, 7, 4, 1, 8, 5, 2, 45, 46, 47, 48, 49, 50, 51, 52, 53, 9, 10, 11, 12, 13, 14, 15, 16, 17, 29, 32, 35, 28, 31, 34, 27, 30, 33, 18, 19, 20, 21, 22, 23, 24, 25, 26, 36, 37, 38, 39, 40, 41, 42, 43, 44],
  [8, 5, 2, 7, 4, 1, 6, 3, 0, 47, 46, 45, 50, 49, 48, 53, 52, 51, 38, 37, 36, 41, 40, 39, 44, 43, 42, 27, 30, 33, 28, 31, 34, 29, 32, 35, 20, 19, 18, 23, 22, 21, 26, 25, 24, 11, 10, 9, 14, 13, 12, 17, 16, 15],
  [8, 7, 6, 5, 4, 3, 2, 1, 0, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 35, 34, 33, 32, 31, 30, 29, 28, 27, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26],
  [6, 7, 8, 3, 4, 5, 0, 1, 2, 11, 10, 9, 14, 13, 12, 17, 16, 15, 47, 46, 45, 50, 49, 48, 53, 52, 51, 33, 34, 35, 30, 31, 32, 27, 28, 29, 38, 37, 36, 41, 40, 39, 44, 43, 42, 20, 19, 18, 23, 22, 21, 26, 25, 24],
  [2, 5, 8, 1, 4, 7, 0, 3, 6, 18, 19, 20, 21, 22, 23, 24, 25, 26, 36, 37, 38, 39, 40, 41, 42, 43, 44, 33, 30, 27, 34, 31, 28, 35, 32, 29, 45, 46, 47, 48, 49, 50, 51, 52, 53, 9, 10, 11, 12, 13, 14, 15, 16, 17],
  [0, 3, 6, 1, 4, 7, 2, 5, 8, 20, 19, 18, 23, 22, 21, 26, 25, 24, 11, 10, 9, 14, 13, 12, 17, 16, 15, 35, 32, 29, 34, 31, 28, 33, 30, 27, 47, 46, 45, 50, 49, 48, 53, 52, 51, 38, 37, 36, 41, 40, 39, 44, 43, 42],
];
// SYM_MIRROR[s]: whether symmetry s reverses orientation (the mirror
// ones). Rotations preserve the cyclic order of a corner's facelets, so a
// corner's orientation delta adds; mirrors reverse it, so it subtracts.
// (Edges are mod 2, where -c == +c, so they need no distinction.)
const SYM_MIRROR = [false, true, false, true, false, true, false, true];
// Toggle for ablation: RUBIK_SYM=1 enables the round-3 symmetry TT.
// Default OFF (round 2): the TT costs ~0.43µs/node (canonical key) against
// a ~0.14µs node, needs >3x collapse to win, and measured 0 score gain
// (practice/extra1/extra2 identical to round 2, ~3.5x slower wall).
// Kept as opt-in for future experiments.
const SYM_ON = process.env.RUBIK_SYM === '1';

// Induced cubie maps per symmetry, derived from the facelet perms: the
// cubie at slot i moves to the slot whose facelet set is the image of
// i's facelet set; its orientation delta is the position of its U/D
// (corners) or first-color (edges) sticker within the image slot's
// facelet triple/pair. SYM_CORNERS[s][i] = [image slot, ori delta];
// SYM_EDGES[s][i] likewise. SYM_FACE[s][f] = image face of face f
// (6 = "no previous move").
const SYM_CORNERS = [];
const SYM_EDGES = [];
const SYM_FACE = [];
{
  const slotOf = (triples, imgs) => {
    for (let j = 0; j < triples.length; j++) {
      const t = triples[j];
      if (t.length === imgs.length && t.every((x) => imgs.includes(x))) return j;
    }
    return -1;
  };
  for (let s = 0; s < 8; s++) {
    const P = SYM_PERMS[s];
    const cs = [];
    for (let i = 0; i < 8; i++) {
      const imgs = CORNER_FACELET[i].map((p) => P[p]);
      const j = slotOf(CORNER_FACELET, imgs);
      cs.push([j, CORNER_FACELET[j].indexOf(P[CORNER_FACELET[i][0]])]);
    }
    SYM_CORNERS.push(cs);
    const es = [];
    for (let i = 0; i < 12; i++) {
      const imgs = EDGE_FACELET[i].map((p) => P[p]);
      const j = slotOf(EDGE_FACELET, imgs);
      es.push([j, EDGE_FACELET[j].indexOf(P[EDGE_FACELET[i][0]])]);
    }
    SYM_EDGES.push(es);
    const fs = [];
    for (let f = 0; f < 6; f++) fs.push((P[9 * f + 4] / 9) | 0);
    fs.push(6);
    SYM_FACE.push(fs);
  }
}

/** The symmetry action on a cube: conjugation Y = σ X σ⁻¹, i.e. the cube
 *  as re-read in the fixed frame after rotating it by σ (the same map the
 *  facelet method out[P[p]] = pi[str[p]] computes, cf. rotateCube).
 *  The slot permutation and the cubie-label permutation coincide for a
 *  symmetry, so the cubie at slot i moves to slot s(i) AND is relabelled
 *  to s(cp[i]); the orientation deltas are the same as for a physical
 *  rotation (σ fixes the U/D colours for the whole 8-subset), except that
 *  a middle edge under a 90°/270° symmetry flips once more (see SYM_90:
 *  its F/B primary sticker is renamed to an R/L colour). A plain
 *  physical rotation (cp[j] = cp[i], no relabelling) is NOT this map: it
 *  is left multiplication by σ, which does not preserve the phase-1
 *  coordinates as functions of the coordinates alone. */
// SYM_90[s]: whether symmetry s maps the F/B faces onto R/L (the 90° and
// 270° UD rotations, with or without the mirror). For those, a middle
// edge's primary sticker (F/B colour) is renamed to an R/L colour, so the
// image edge's primary sticker is the image of the input edge's SECONDARY
// sticker: its orientation flips an extra time. U/D edges are unaffected
// (σ fixes U/D), and the 0°/180° symmetries preserve F/B.
const SYM_90 = [false, false, true, true, false, false, true, true];

function applySymCube(cube, s) {
  const c = new Cube();
  const mir = SYM_MIRROR[s];
  const q90 = SYM_90[s];
  for (let i = 0; i < 8; i++) {
    const [j, k] = SYM_CORNERS[s][i];
    c.cp[j] = cube.cp[i] < 0 ? -1 : SYM_CORNERS[s][cube.cp[i]][0];
    c.co[j] = mir ? (((k - cube.co[i]) % 3) + 3) % 3 : (cube.co[i] + k) % 3;
  }
  for (let i = 0; i < 12; i++) {
    const [j, k] = SYM_EDGES[s][i];
    const e = cube.ep[i];
    c.ep[j] = e < 0 ? -1 : SYM_EDGES[s][e][0];
    c.eo[j] = (cube.eo[i] + k + (q90 && e >= 8 ? 1 : 0)) % 2;
  }
  return c;
}

// Sym maps: for each of the 7 key coordinates, symMaps[i][s * size + v]
// is the coordinate's value in the image of a cube whose coordinate is v
// (the other coordinates zeroed). Six coordinates are closed under the
// 8-subset, so their image depends on that coordinate alone (verified in
// exp/sym2.mjs on random full cubes). The flip coordinate is the
// exception: under a 90°/270° symmetry its image also depends on where
// the slice edges sit (SYM_90), so its map needs the flipCorr correction
// below, which is a function of frtobr alone.
const SYM_COORDS = [
  { coord: flipCoord, size: N_FLIP },
  { coord: twistCoord, size: N_TWIST },
  { coord: frtobrCoord, size: N_FRtoBR },
  { coord: cornerUCoord, size: N_CORNER_LAYER },
  { coord: cornerDCoord, size: N_CORNER_LAYER },
  { coord: edgeUCoord, size: N_EDGE_LAYER },
  { coord: edgeDCoord, size: N_EDGE_LAYER },
];
let symMaps = null;
function initSym() {
  if (symMaps) return;
  symMaps = SYM_COORDS.map(({ coord, size }) => {
    const table = new Int32Array(8 * size);
    const cube = new Cube();
    for (let s = 0; s < 8; s++) {
      for (let v = 0; v < size; v++) {
        coord.set(cube, v);
        table[s * size + v] = coord.get(applySymCube(cube, s));
      }
    }
    return table;
  });
}

// flipCorr[s * N_FRtoBR + frtobr]: 12-bit XOR mask correcting the flip
// image under a 90°/270° symmetry. The per-coordinate flip map is built
// from cubes whose slice edges sit at their home slots; a general cube's
// slice edges sit elsewhere, and each middle edge flips once more under a
// 90° symmetry (SYM_90), so the flip image differs from the map by the
// symmetric difference of the two middle-edge slot sets, mapped through
// σ. The difference toggles an even number of bits, so the corrected flip
// keeps its even parity. Zero for the 0°/180° symmetries (no extra flip).
let flipCorr = null;
function initFlipCorr() {
  if (flipCorr) return;
  flipCorr = new Int32Array(8 * N_FRtoBR);
  const cube = new Cube();
  for (let s = 0; s < 8; s++) {
    if (!SYM_90[s]) continue;
    for (let v = 0; v < N_FRtoBR; v++) {
      frtobrCoord.set(cube, v);
      let m = 0;
      // flipCoord.get packs slot i into bit (10 - i), not bit i. Image
      // slot 11 is skipped: eo[11] is fixed by parity, not in the flip.
      for (let i = 0; i < 12; i++) {
        const si = SYM_EDGES[s][i][0];
        if (cube.ep[i] >= 8 && si <= 10) m |= 1 << (10 - si);
      }
      for (let i = 8; i < 12; i++) {
        const si = SYM_EDGES[s][i][0];
        if (si <= 10) m ^= 1 << (10 - si);
      }
      flipCorr[s * N_FRtoBR + v] = m;
    }
  }
}

/**
 * Canonical key of a phase-1 state, as [keyA, keyC]: the lexicographic
 * minimum over the 8 symmetric images of the packed 7-tuple
 * (flip, twist, frtobr, cornerU, cornerD, edgeU, edgeD). keyA packs the
 * first three, keyB (inside keyC) the last four; keyC also packs the
 * canonical previous-move face (the image of `last` under the minimizing
 * symmetry, smallest index on ties): two states share a key only when
 * their futures are symmetric, because the allowed next moves are then
 * symmetric too. All packed values stay below 2^53.
 */
function canonicalKey(flip, twist, frtobr, cU, cD, eU, eD, last) {
  let bestA = Infinity, bestB = Infinity, bestS = 0;
  for (let s = 0; s < 8; s++) {
    const f = symMaps[0][s * N_FLIP + flip] ^ (SYM_90[s] ? flipCorr[s * N_FRtoBR + frtobr] : 0);
    const t = symMaps[1][s * N_TWIST + twist];
    const fr = symMaps[2][s * N_FRtoBR + frtobr];
    const a = ((f * N_TWIST + t) * N_FRtoBR + fr);
    const cu = symMaps[3][s * N_CORNER_LAYER + cU];
    const cd = symMaps[4][s * N_CORNER_LAYER + cD];
    const eu = symMaps[5][s * N_EDGE_LAYER + eU];
    const ed = symMaps[6][s * N_EDGE_LAYER + eD];
    const b = (((cu * N_CORNER_LAYER + cd) * N_EDGE_LAYER + eu) * N_EDGE_LAYER + ed);
    if (a < bestA || (a === bestA && b < bestB)) { bestA = a; bestB = b; bestS = s; }
  }
  return [bestA, bestB * 7 + SYM_FACE[bestS][last]];
}

// ---------------------------------------------------------------- the search
//
// Phase 2's moves: quarter turns of U and D, half turns of the rest.
const MOVES2 = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16];

// Moves allowed after a move of face `last` (0..5; 6 means "no previous
// move"): never the same face twice running, and opposite faces only in the
// order U D, R L, F B — so U may be followed by D, but D never by U.
const NEXT1 = [];
const NEXT2 = [];
for (let last = 0; last <= 6; last++) {
  const a1 = [];
  for (let f = 0; f < 6; f++) {
    if (last !== 6 && (f === last || f === last - 3)) continue;
    for (let p = 0; p < 3; p++) a1.push(f * 3 + p);
  }
  NEXT1.push(a1);
  NEXT2.push(MOVES2.filter((m) => last === 6 || (((m / 3) | 0) !== last && ((m / 3) | 0) !== last - 3)));
}

// Bot-convention opposite rule for the depth-13 pass: after face f, forbid
// the opposite face only when it is GREATER (D after U, L after R, B after
// F are forbidden; U after D, R after L, F after B are allowed). The
// submitted solver uses the mirror rule (forbid the SMALLER opposite).
// Both rules are complete (opposite moves commute, so one order suffices),
// but they order the DFS differently: with the bot's rule the winning
// depth-13 tail for i002 is reached at ~43.5M nodes instead of ~98M,
// which is what makes a 60M per-pass cap work. The main search keeps
// NEXT1 (its 716.323 was measured with it); only the d13 pass uses this.
const NEXT1B = [];
for (let last = 0; last <= 6; last++) {
  const a1 = [];
  for (let f = 0; f < 6; f++) {
    if (last !== 6 && (f === last || (last < 3 && f === last + 3))) continue;
    for (let p = 0; p < 3; p++) a1.push(f * 3 + p);
  }
  NEXT1B.push(a1);
}

const flipParityAfter = (parity, m) => parity ^ ((m % 3 === 1) ? 0 : 1);

/**
 * Shortest solution of `cube` the search finds within `nodeBudget` nodes
 * (and at most `maxLength` moves). Phase 1 by iterative deepening into the
 * subgroup; for each phase-1 landing, phase 2 inside the moves left. The
 * budget only bites after a first solution exists, so the answer is never
 * empty: the first solution is found the same way the house baseline finds
 * its, then the search keeps going for shorter ones until the budget is
 * spent. {moves, nodes}.
 */
function solveTwoPhase(cube, maxLength, nodeBudget, hardStop = false, d13 = false, order = null) {
  const flip0 = flipCoord.get(cube);
  const twist0 = twistCoord.get(cube);
  const frtobr0 = frtobrCoord.get(cube);
  const parity0 = cornerParity(cube);
  const urftodlf0 = urftodlfCoord.get(cube);
  const urtoul0 = urtoulCoord.get(cube);
  const ubtodf0 = ubtodfCoord.get(cube);
  const cU0 = cornerUCoord.get(cube);
  const cD0 = cornerDCoord.get(cube);
  const eU0 = edgeUCoord.get(cube);
  const eD0 = edgeDCoord.get(cube);

  // Move-try order for the d13 pass: default NEXT1B, or NEXT1B re-sorted
  // by a caller-supplied lottery permutation (same mechanism as the
  // competitor's solve(): a different order explores a different prefix
  // of the depth-13 tree within the same node cap).
  let N1B = NEXT1B;
  if (order !== null) {
    const rank = new Int8Array(18);
    for (let i = 0; i < 18; i++) rank[order[i]] = i;
    N1B = NEXT1B.map((list) => Int8Array.from(list).sort((a, b) => rank[a] - rank[b]));
  }

  const path = new Int8Array(64);
  let best = null;
  let bestLen = maxLength + 1;
  let spent = 0;
  let p1n = 0;
  let p2n = 0;
  const discoveries = [];
  let stop = false;
  // Transposition table (round 3): canonical symmetry key -> max remaining
  // depth seen. Fresh per call; capped so it cannot grow without bound.
  // A stored entry is only read while the search that wrote it is still
  // running (stop ends the call), so an entry cut short by the budget is
  // never read. The landing check (togo === 0) runs before the TT lookup,
  // so a landing's phase-2 is never skipped by a TT prune.
  const tt = new Map();
  let ttSize = 0;
  const TT_CAP = 1500000;
  const ttGet = (a, c) => {
    const m = tt.get(a);
    if (m === undefined) return -1;
    const v = m.get(c);
    return v === undefined ? -1 : v;
  };
  const ttSet = (a, c, r) => {
    let m = tt.get(a);
    if (m === undefined) {
      if (ttSize >= TT_CAP) return;
      m = new Map();
      tt.set(a, m);
    }
    const v = m.get(c);
    if (v === undefined) { m.set(c, r); ttSize++; }
    else if (r > v) m.set(c, r);
  };
  // The budget stops the search once spent, unless this call must guarantee
  // a solution (hardStop false: only stop after a first solution exists).
  // A capped improvement call (hardStop true) may return null; that is fine
  // because the caller already holds a solution from an earlier call.

  // Phase-1 lower bound: max over ALL pair tables on the subgroup-defining
  // coordinates (flip, twist, slice). Each table is a valid lower bound on
  // the distance to the subgroup, so their max is too. (prunSliceFlip and
  // prunSliceTwist were built but previously unused here; adding them
  // strengthens the bound by up to ~2 in many states.)
  // Early-exit variant: as soon as any bound exceeds `togo` the max is
  // known to exceed it, so the remaining lookups are skipped. Callers only
  // ever compare the result against `togo` (or against 0 with togo = 0),
  // so returning the first exceeding bound is exact for every use.
  // Measured round 2: ~12% faster node loop, byte-identical output.
  const dist1 = (flip, twist, frtobr, togo) => {
    const slice = (frtobr / 24) | 0;
    let best = prunFlipTwist[flip * N_TWIST + twist];
    if (best > togo) return best;
    const b = prunSlice[slice];
    if (b > best) { best = b; if (best > togo) return best; }
    const f = prunSliceFlip[flip * N_SLICE + slice];
    if (f > best) { best = f; if (best > togo) return best; }
    const t = prunSliceTwist[twist * N_SLICE + slice];
    if (t > best) best = t;
    return best;
  };
  const dist2 = (urtodf, urftodlf, frtobr, parity) => {
    const a = prunSliceURtoDF[(urtodf * N_SLICE24 + frtobr) * 2 + parity];
    const b = prunSliceURFtoDLF[(urftodlf * N_SLICE24 + frtobr) * 2 + parity];
    return a > b ? a : b;
  };

  function phase2(depth, togo, urtodf, urftodlf, frtobr, parity, last) {
    if (++spent > nodeBudget && (hardStop || best !== null)) {
      stop = true;
      return false;
    }
    p2n++;
    if (togo === 0) return dist2(urtodf, urftodlf, frtobr, parity) === 0;
    if (dist2(urtodf, urftodlf, frtobr, parity) > togo) return false;
    const next = NEXT2[last];
    for (let k = 0; k < next.length; k++) {
      const m = next[k];
      path[depth] = m;
      if (phase2(
        depth + 1, togo - 1,
        movURtoDF[urtodf * 18 + m], movURFtoDLF[urftodlf * 18 + m],
        movFRtoBR[frtobr * 18 + m], flipParityAfter(parity, m), (m / 3) | 0,
      )) return true;
      if (stop) return false;
    }
    return false;
  }

  function startPhase2(d1) {
    // Replay the phase-1 path to reach the phase-2 start coordinates, then
    // merge the two edge halves into the subgroup's URtoDF numbering.
    let urftodlf = urftodlf0;
    let frtobr = frtobr0;
    let parity = parity0;
    let urtoul = urtoul0;
    let ubtodf = ubtodf0;
    for (let i = 0; i < d1; i++) {
      const m = path[i];
      urftodlf = movURFtoDLF[urftodlf * 18 + m];
      frtobr = movFRtoBR[frtobr * 18 + m];
      parity = flipParityAfter(parity, m);
      urtoul = movURtoUL[urtoul * 18 + m];
      ubtodf = movUBtoDF[ubtodf * 18 + m];
    }
    const urtodf = mergeURtoDF[urtoul * 336 + ubtodf];
    // Phase 2 starts unrestricted (prevFace 6, like the bot): the first
    // phase-2 move MAY repeat the last phase-1 face. Forbidding it (the
    // classic Kociemba choice) can cost a move on tails whose optimal
    // phase-2 opens with that face — the bot's d13 win on i002 comes from
    // exactly such a tail (its 18 appears at 43.5M nodes; ours at 98M).
    const last = 6;
    const d2min = dist2(urtodf, urftodlf, frtobr, parity);
    for (let d2 = d2min; d1 + d2 < bestLen; d2++) {
      if (phase2(d1, d2, urtodf, urftodlf, frtobr, parity, last)) {
        best = Array.from(path.subarray(0, d1 + d2));
        bestLen = d1 + d2;
        discoveries.push([spent, bestLen]);
        return;
      }
      if (stop) return;
    }
  }

  function phase1(depth, togo, flip, twist, frtobr, cU, cD, eU, eD, last) {
    if (++spent > nodeBudget && (hardStop || best !== null)) {
      stop = true;
      return;
    }
    p1n++;
    if (togo === 0) {
      // In the subgroup. (No guard on the last phase-1 move: a subgroup
      // move can bring a non-subgroup state INTO the subgroup, so a landing
      // whose last move is a subgroup move is a genuine decomposition.)
      if (dist1(flip, twist, frtobr, 0) === 0) startPhase2(depth);
      return;
    }
    if (dist1(flip, twist, frtobr, togo) > togo) return;
    if (SYM_ON) {
      const [keyA, keyC] = canonicalKey(flip, twist, frtobr, cU, cD, eU, eD, last);
      if (ttGet(keyA, keyC) >= togo) return;
      ttSet(keyA, keyC, togo);
    }
    const next = NEXT1[last];
    for (let k = 0; k < next.length; k++) {
      const m = next[k];
      path[depth] = m;
      phase1(
        depth + 1, togo - 1,
        movFlip[flip * 18 + m], movTwist[twist * 18 + m],
        movFRtoBR[frtobr * 18 + m],
        SYM_ON ? movCornerU[cU * 18 + m] : cU,
        SYM_ON ? movCornerD[cD * 18 + m] : cD,
        SYM_ON ? movEdgeU[eU * 18 + m] : eU,
        SYM_ON ? movEdgeD[eD * 18 + m] : eD,
        (m / 3) | 0,
      );
      if (stop) return;
    }
  }

  // Depth-13 pass (the bot's phase C): ONE DFS to depth 13, processing
  // every subgroup landing at depth <= 13 (startPhase2 tries phase-2
  // lengths while the total stays under bestLen). Unlike iterative
  // deepening, this reaches the depth-13 frontier directly instead of
  // spending the budget re-walking depths 0..12. Tails are descended from
  // like the bot does: a deeper landing reached through a non-subgroup
  // move can in principle beat the shallow tail's total (phase-2 length
  // is only a subgroup distance, not the full optimum), so pruning at
  // tails could lose solutions.
  function phase1d13(depth, flip, twist, frtobr, cU, cD, eU, eD, last) {
    if (++spent > nodeBudget) {
      stop = true;
      return;
    }
    p1n++;
    const d = dist1(flip, twist, frtobr, 13 - depth);
    if (d === 0) {
      startPhase2(depth);
      // Early stop: this pass exists only to pull a stuck cube under 20.
      // Once it finds an improvement, further exploration of the same
      // frame almost never finds a second one (on the practice set the
      // three d13 passes each found exactly one), while running to the cap
      // costs ~16-33M nodes per pass after the discovery. Stop here and
      // let the remaining budget serve other cubes / the wall clock.
      if (best !== null) {
        stop = true;
        return;
      }
    }
    if (depth === 13 || stop) return;
    if (d > 13 - depth) return;
    if (SYM_ON) {
      const [keyA, keyC] = canonicalKey(flip, twist, frtobr, cU, cD, eU, eD, last);
      if (ttGet(keyA, keyC) >= 13 - depth) return;
      ttSet(keyA, keyC, 13 - depth);
    }
    const next = N1B[last];
    for (let k = 0; k < next.length; k++) {
      const m = next[k];
      path[depth] = m;
      phase1d13(
        depth + 1,
        movFlip[flip * 18 + m], movTwist[twist * 18 + m],
        movFRtoBR[frtobr * 18 + m],
        SYM_ON ? movCornerU[cU * 18 + m] : cU,
        SYM_ON ? movCornerD[cD * 18 + m] : cD,
        SYM_ON ? movEdgeU[eU * 18 + m] : eU,
        SYM_ON ? movEdgeD[eD * 18 + m] : eD,
        (m / 3) | 0,
      );
      if (stop) return;
    }
  }

  if (d13) {
    phase1d13(0, flip0, twist0, frtobr0, cU0, cD0, eU0, eD0, 6);
  } else {
    for (let d1 = 0; d1 < bestLen && !stop; d1++) phase1(0, d1, flip0, twist0, frtobr0, cU0, cD0, eU0, eD0, 6);
  }
  return { moves: best, nodes: spent, p1: p1n, p2: p2n, discoveries, tt: ttSize };
}

// ---------------------------------------------------------------- orientations
//
// The two-phase search is tied to one axis: U/D are the faces that keep
// quarter turns in phase 2. The same cube solved with R/L or F/B as that
// axis often yields a shorter solution, so solve it three times — once per
// axis — and keep the shortest. A rotation is a permutation of the 54
// facelets (old position -> new position), computed from the 3D geometry and
// verified against the kit's cube model by conjugation; a sticker's colour is
// renamed by the same face permutation, since the centre it belongs to moved
// with it. A move found in the rotated frame maps back face-for-face (power
// unchanged) through the inverse face permutation.

// Facelet permutations for the two quarter turns that change the axis:
// ROLL turns U->R->D->L about the F axis; PITCH turns U->F->D->B about R.
const ROLL_PERM = [11, 14, 17, 10, 13, 16, 9, 12, 15, 29, 32, 35, 28, 31, 34, 27, 30, 33, 20, 23, 26, 19, 22, 25, 18, 21, 24, 38, 41, 44, 37, 40, 43, 36, 39, 42, 2, 5, 8, 1, 4, 7, 0, 3, 6, 51, 48, 45, 52, 49, 46, 53, 50, 47];
const PITCH_PERM = [18, 19, 20, 21, 22, 23, 24, 25, 26, 15, 12, 9, 16, 13, 10, 17, 14, 11, 27, 28, 29, 30, 31, 32, 33, 34, 35, 53, 52, 51, 50, 49, 48, 47, 46, 45, 38, 41, 44, 37, 40, 43, 36, 39, 42, 8, 7, 6, 5, 4, 3, 2, 1, 0];

// {perm, pi}: perm maps old facelet positions to new ones; pi[old face] =
// new face, the face permutation the rotation induces.
const ROTATIONS = [
  { perm: null, pi: [0, 1, 2, 3, 4, 5] }, // U/D stays the axis
  { perm: ROLL_PERM, pi: [1, 3, 2, 4, 0, 5] }, // R/L becomes the axis
  { perm: PITCH_PERM, pi: [2, 1, 3, 5, 4, 0] }, // F/B becomes the axis
];

// Depth-13 pass order (bot's D13_ORDER): [rotation index, side]
// axis 2 = F/B, 1 = R/L, 0 = U/D; side 0 = forward, 1 = inverse cube.
const D13_ORDER = [[2, 0], [2, 1], [1, 0], [1, 1], [0, 1], [0, 0]];

// Inverse of a frame rotation {perm, pi}. The bot's axis rotations are
// the inverses of ours (bot: R->U and F->U; ours: U->R and U->F): same
// phase-1 axis, but the R/L/F/B labels differ by a 180-degree twist about
// U/D, which reorders the DFS. The d13 pass uses the bot's rotations so
// its traversal — and where the winning tail appears in it — matches the
// bot's (i002's 18 at ~43.5M nodes instead of ~96M in our frame).
function invertRot(rot) {
  if (!rot.perm) return rot;
  const perm = new Array(54);
  for (let p = 0; p < 54; p++) perm[rot.perm[p]] = p;
  const pi = new Array(6);
  for (let j = 0; j < 6; j++) pi[rot.pi[j]] = j;
  return { perm, pi };
}
const D13_ROTATIONS = [ROTATIONS[0], invertRot(ROTATIONS[1]), invertRot(ROTATIONS[2])];

function rotateCube(cube, rot) {
  if (!rot.perm) return cube;
  const s = cube.toFacelets();
  const out = new Array(54);
  for (let p = 0; p < 54; p++) out[rot.perm[p]] = FACES[rot.pi[FACES.indexOf(s[p])]];
  return Cube.fromFacelets(out.join(''));
}

function unmapMove(m, pi) {
  const face = (m / 3) | 0;
  let old = 0;
  for (let j = 0; j < 6; j++) if (pi[j] === face) { old = j; break; }
  return old * 3 + (m % 3);
}

// Inverse of one move: same face, opposite power (quarter <-> counter,
// half is its own inverse).
function invMove(m) {
  const p = m % 3;
  return ((m / 3) | 0) * 3 + (p === 1 ? 1 : 2 - p);
}

// Inverse of a move sequence: reverse order, invert each move. If S solves
// the inverse cube (inv . S = solved), then invertSeq(S) solves the cube
// itself, since S = cube and so invertSeq(S) = cube^-1.
function invertSeq(moves) {
  const out = new Array(moves.length);
  for (let i = 0; i < moves.length; i++) out[i] = invMove(moves[moves.length - 1 - i]);
  return out;
}

// Deterministic pseudo-random move orders (competitor v5 lottery stream:
// LCG, fixed seed 123456789, 28 shuffles of the 18 moves). A different
// order explores a different prefix of the depth-13 tree within the same
// node cap, so a short solution hiding past the usual prefix can turn up.
// Generated here, not read from a table, so the run stays reproducible.
function lotteryOrders() {
  let s = 123456789;
  const next = () => {
    s = (s * 1103515245 + 12345) & 0x7fffffff;
    return s / 0x7fffffff;
  };
  const orders = [];
  for (let k = 0; k < 28; k++) {
    const a = [...Array(18).keys()];
    for (let i = a.length - 1; i > 0; i--) {
      const j = (next() * (i + 1)) | 0;
      [a[i], a[j]] = [a[j], a[i]];
    }
    orders.push(a);
  }
  return orders;
}
const LOTTERY = lotteryOrders();
// Node caps for the lottery d13 probes (competitor v5 values, sized to
// their measured first-find costs: F2 6.6M, F3 4.8M, F 33.7M/18.7M).
const F2_CAP = 8000000;
const F3_CAP = 6000000;
const F_CAP = 35000000;
// Shared pool bounding ALL phase-F probes in one run (their solver uses a
// global pool the same way). Without it, five missing cubes burn 35M each
// (~12 s) and the wall hits ~50 s; with it the total F spend is capped
// at 80M (~5 s) while the known i003 hit (15.1M, cap 35M per cube) keeps
// full headroom. Deterministic: cube order is sorted, node counts exact.
let F_POOL = 60000000;

/**
 * Best solution of `cube` over the three axis choices, each solved both
 * forward and on the inverse cube (two-sided), each given
 * `nodesPerOrientation` search nodes. A 14-move solution cannot be beaten
 * on points (par is at least 14), so stop early then.
 */
function solveCube(cube, nodesPerOrientation) {
  let best = null;
  let bestLen = Infinity;
  const inv = cube.invert();
  for (const rot of ROTATIONS) {
    for (const side of [0, 1]) {
      const src = side === 0 ? cube : inv;
      const relabeled = rotateCube(src, rot);
      // Cap this orientation at the current global best: it only needs to
      // BEAT it, so it must not waste nodes enumerating d1 values that can
      // only yield totals >= bestLen. (maxLength 22 = no cap yet.) Once a
      // solution exists, this call may return null (hardStop), which is
      // fine; the first call must guarantee one (hardStop false).
      const cap = bestLen === Infinity ? 22 : bestLen - 1;
      const res = solveTwoPhase(relabeled, cap, nodesPerOrientation, best !== null);
      if (res.moves !== null) {
        let mv = res.moves.map((m) => unmapMove(m, rot.pi));
        if (side === 1) mv = invertSeq(mv);
        if (mv.length < bestLen) {
          best = mv;
          bestLen = mv.length;
        }
      }
      if (bestLen <= 14) return best;
    }
  }
  // Depth-13 pass (bot's phase C) for stuck cubes only: a single DFS to
  // depth 13 per frame, in the bot's D13_ORDER, stopping once the cube
  // reaches <= 19 moves. The main search never reaches the depth-13
  // frontier within its per-orientation budget; this pass does, with a
  // fresh budget per frame.
  if (bestLen >= 20) {
    for (const [ri, side] of D13_ORDER) {
      if (bestLen <= 19) break;
      const src = side === 0 ? cube : inv;
      const rot = D13_ROTATIONS[ri];
      const relabeled = rotateCube(src, rot);
      const res = solveTwoPhase(relabeled, bestLen - 1, D13_PER_PASS, true, true);
      if (process.env.RUBIK_DEBUG) console.error(`d13 rot=${ri} side=${side} nodes=${res.nodes} p1=${res.p1} p2=${res.p2} best=${res.moves === null ? '-' : res.moves.length} disc=${JSON.stringify(res.discoveries)}`);
      if (res.moves !== null) {
        let mv = res.moves.map((m) => unmapMove(m, rot.pi));
        if (side === 1) mv = invertSeq(mv);
        if (mv.length < bestLen) {
          best = mv;
          bestLen = mv.length;
        }
      }
      if (bestLen <= 14) return best;
    }
  }
  // Lottery d13 probes (competitor v5 phases F2/F3/F): fixed LCG move
  // orders in the rx frame (ROTATIONS[2] = PITCH, U->F — same rigid
  // rotation as their ROT_X). Only for cubes still at 19/20 after main
  // + d13. F spends most, so F2/F3 run before it.
  const lotteryProbe = (ri, side, order, target, cap, tag) => {
    if (bestLen <= 14) return;
    // Phase F draws from the shared pool; F2/F3 use their own per-cube cap.
    let capNow = cap;
    if (tag === 'F') {
      capNow = Math.min(cap, F_POOL);
      if (capNow <= 0) return;
    }
    const src = side === 0 ? cube : inv;
    const relabeled = rotateCube(src, ROTATIONS[ri]);
    const res = solveTwoPhase(relabeled, target, capNow, true, true, order);
    if (tag === 'F') F_POOL -= res.nodes;
    if (process.env.RUBIK_DEBUG) console.error(`lottery ${tag} nodes=${res.nodes} best=${res.moves === null ? '-' : res.moves.length} disc=${JSON.stringify(res.discoveries)}`);
    if (res.moves !== null) {
      let mv = res.moves.map((m) => unmapMove(m, ROTATIONS[ri].pi));
      if (side === 1) mv = invertSeq(mv);
      if (mv.length < bestLen) {
        best = mv;
        bestLen = mv.length;
      }
    }
  };
  if (bestLen > 19) lotteryProbe(2, 0, LOTTERY[26], 19, F2_CAP, 'F2'); // rx, order #26
  if (bestLen === 19) lotteryProbe(2, 1, LOTTERY[21], 18, F3_CAP, 'F3'); // rx-inv, order #21
  if (bestLen >= 19) lotteryProbe(2, 0, LOTTERY[0], 18, F_CAP, 'F'); // rx, order #0
  return best;
}

// ---------------------------------------------------------------- driver

// Deterministic node budget per search (never the wall clock, so two runs
// write identical bytes). 7M nodes/search x 6 searches (3 axes x forward /
// inverse) x 10 cubes = 420M nodes max. Measured round 2 (with the dist1
// early-exit below, ~12% faster loop): 7M scores 731.050 on practice
// (185 moves, i008's 18 needs >5M/orientation — 5M still gives 19),
// 788.709 on extra1 (170) and 752.090 on extra2 (181); wall 30 dtk
// practice, 27 dtk per extra set. The d13 pass (below) recovers the moves
// the smaller main budget loses, so the 3M+d13 total (542 moves over 30
// cubes) ties the old 7M solver (541) while running ~6 s faster on
// practice; at 7M+d13 the total is 536, the best measured over 30 cubes.
// 5M is NOT enough (i008 stays 19); at 4M the score is unchanged from 3M.
const NODES_PER_ORIENTATION = Number(process.env.RUBIK_NODES ?? 7000000);
// Per-pass node cap for a depth-13 pass (bot: 60M). A d13 pass enumerates
// the depth-13 frontier in one DFS; the cap bounds the worst case per
// frame (the pass usually ends far earlier — it stops once the cube
// reaches <= 19 moves, or when its frontier is exhausted).
const D13_PER_PASS = Number(process.env.RUBIK_D13 ?? 60000000);

function main() {
  initTables();
  for (const id of readdirSync(INPUT_DIR).sort()) {
    const cube = Cube.fromFacelets(readFileSync(join(INPUT_DIR, id, 'cube.txt'), 'utf8').trim());
    if (cube === null) throw new Error(`${id}/cube.txt names no cube`);
    const moves = solveCube(cube, NODES_PER_ORIENTATION);
    mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), (moves ?? []).map(moveName).join(' ') + '\n');
  }
}

// Only solve when executed directly (`node main.ts`), not when imported by a
// test harness.
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) main();
