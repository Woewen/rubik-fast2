// main.ts — entry point for the from-scratch IDA* solver.
//
// Reads /input/<id>/cube.txt (MAKEFUN_INPUT_DIR overrides, default /input),
// writes /output/<id>/solution.txt (MAKEFUN_OUTPUT_DIR overrides, default
// /output). Solves all 10 problems (i001..i010) in one run; optional argv
// filters to specific ids (e.g. `node main.ts i001 i003`) for testing.
// Every solution is verified with the model checker before it is written;
// a failed verification aborts with an error instead of writing a wrong
// answer. Move notation is the standard one (face letter + "" / "2" / "'",
// space-separated), one line per file.
//
// The solver's decisions use node counts only (no clock, no randomness), so
// repeated runs on the same input write byte-identical solutions. The wall
// clock is read ONLY for the progress log on stderr, never for any search
// decision.

import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { moveName, verifySolution } from "./src/model.ts";
import { buildAllTables } from "./src/search.ts";
import {
  IDS, TAIL5_CALL_POOL, TAIL5_NODE_BUDGET, TAIL5_TOTAL_MARGIN, TOTAL_NODE_BUDGET, movesToString, pass2cImprove, solveCube, tail5Improve,
} from "./src/search.ts";

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? "/input";
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";

const wanted = process.argv.slice(2);
const ids = wanted.length > 0 ? wanted.filter((id) => IDS.includes(id)) : IDS;
if (ids.length === 0) {
  console.error("no valid problem ids (want i001..i010)");
  process.exit(2);
}

const log = (msg: string): void => {
  console.error(msg);
};

log(`building tables (input ${INPUT_DIR}, output ${OUTPUT_DIR})...`);
const tBuild0 = Date.now();
const tables = buildAllTables((m) => log("  " + m));
const buildMs = Date.now() - tBuild0;
log(`tables built in ${(buildMs / 1000).toFixed(1)}s, peak RSS ${tables.stats.peakRssMB.toFixed(0)} MB`);

interface Result {
  id: string;
  len: number;
  nodes: number;
  ms: number;
  stages: Record<string, number>;
}

const results: Result[] = [];
const states = new Map<string, ReturnType<typeof solveCube>>();

const tAll0 = Date.now();
for (const id of ids) {
  const facelets = readFileSync(join(INPUT_DIR, id, "cube.txt"), "utf8").trim();
  const t0 = Date.now();
  const state = solveCube(tables, facelets, { graftMaxD1: 11 });
  const ms = Date.now() - t0;
  if (!state.bestMoves || !verifySolution(facelets, state.bestMoves)) {
    throw new Error(`${id}: solution failed verification, refusing to write`);
  }
  const text = movesToString(state.bestMoves) + "\n";
  if (text.length > 1024) throw new Error(`${id}: solution is ${text.length} bytes, over the 1024 limit`);
  const dir = join(OUTPUT_DIR, id);
  mkdirSync(dir, { recursive: true });
  writeFileSync(join(dir, "solution.txt"), text);
  log(
    `${id}: ${state.best} moves (${state.bestMoves.map(moveName).join(" ")}), ` +
    `${state.nodes.toLocaleString("en-US")} nodes, ${(ms / 1000).toFixed(1)}s, ` +
    `stages ${JSON.stringify(state.stageNodes)}`,
  );
  results.push({ id, len: state.best, nodes: state.nodes, ms, stages: state.stageNodes });
  states.set(id, state);
}

// Tail 5 round: only for problems still > 17 after tail 4, sharing the
// 3.6M-call pool evenly (see search.ts header). The pool is also bounded
// by one shared node budget per set (TAIL5_NODE_BUDGET): a tail5 call that
// never wins burns its whole pool share (~25-40M nodes), so the budget is
// spent sequentially in problem order and the round stops when it runs out.
const hard = results.filter((r) => r.len > 17);
// Difficulty-first allocation (OPT 2026-12-01): the shared tail5 node
// budget used to be spent in problem-index order, so an 18-move problem
// could burn all 30M nodes while a 19-move problem got nothing (fresh4:
// i002 burned 29.6M with no win, i008 at 19 got 0; finalcheck1/2/4 the
// same — every 19 in the 4 finalcheck sets got 0 tail5 nodes). A 19 has
// roughly twice the upside of an 18 (19->17 is worth ~+14.1k set points
// vs 18->17 ~+7.7k, and 19->18 alone is ~+6.5k), so the hardest problems
// go first. Ties break by nodes already spent (more spent = more stuck),
// then by id for determinism. EXCEPTION (Q.M.L 2026-12-01): among 19s
// the tie-break is id order, not nodes. The pass2c round runs after
// tail5 and wins some 19s (fresh2 i005, fc1 i009) that tail5 cannot;
// if a pass2c-winnable 19 has spent more nodes it would be ordered
// first and hog the whole tail5 budget, starving a tail5-winnable 19
// (fc1: i009 hogged 25.9M, i006 got 4.1M and lost its 19->18 win).
// Id order puts the lower-id 19 first; only fc1 has two 19s among the
// 8 sets, so this changes nothing elsewhere. The call pool stays split
// evenly; the node budget is what binds first (~30 nodes/call on average).
hard.sort((a, b) => (b.len - a.len) || (a.len === 19 ? (a.id < b.id ? -1 : a.id > b.id ? 1 : 0) : (b.nodes - a.nodes)) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
if (hard.length > 0) {
  const perProblem = Math.floor(TAIL5_CALL_POOL / hard.length);
  // The tail5 remainder is also capped by the set's total node budget:
  // a set whose base stages already cost ~180M nodes (fresh2) gets
  // almost no tail5 instead of blowing the time limit.
  const spentSoFar = results.reduce((a, r) => a + r.nodes, 0);
  let tail5NodesLeft = Math.min(
    TAIL5_NODE_BUDGET,
    Math.max(0, TOTAL_NODE_BUDGET - spentSoFar - TAIL5_TOTAL_MARGIN),
  );
  log(`tail5 round: ${hard.length} problem(s) still > 17, ${perProblem.toLocaleString("en-US")} calls each, ${TAIL5_NODE_BUDGET.toLocaleString("en-US")} shared nodes, order ${hard.map((r) => `${r.id}(${r.len})`).join(" ")}`);
  for (const r of hard) {
    if (tail5NodesLeft <= 0) {
      log(`${r.id}: tail5 skipped (shared node budget exhausted)`);
      continue;
    }
    const state = states.get(r.id)!;
    const facelets = readFileSync(join(INPUT_DIR, r.id, "cube.txt"), "utf8").trim();
    const t0 = Date.now();
    const nodesBefore = state.nodes;
    const calls = tail5Improve(tables, state, perProblem, 11, tail5NodesLeft);
    tail5NodesLeft -= state.nodes - nodesBefore;
    const ms = Date.now() - t0;
    if (!state.bestMoves || !verifySolution(facelets, state.bestMoves)) {
      throw new Error(`${r.id}: tail5 solution failed verification, refusing to write`);
    }
    const text = movesToString(state.bestMoves) + "\n";
    const dir = join(OUTPUT_DIR, r.id);
    mkdirSync(dir, { recursive: true });
    writeFileSync(join(dir, "solution.txt"), text);
    log(
      `${r.id}: tail5 made ${calls.toLocaleString("en-US")} calls, now ${state.best} moves, ` +
      `+${state.nodes - r.nodes} nodes, ${(ms / 1000).toFixed(1)}s`,
    );
    r.len = state.best;
    r.nodes = state.nodes;
    r.ms += ms;
    r.stages = state.stageNodes;
  }
}

// Pass 2c round (Q.M.L shell 14): only for problems still >= 19 after
// tail5. Tail5 rescues several 19s far more cheaply, so the ones left
// are exactly the ones a depth-14 phase-1 pass can win (fresh2 i005 and
// finalcheck1 i009, 19->16 in ~14.5M nodes each, 15M hard cap per
// problem). No extra node budget is reserved for it: it runs on top of
// the set total, and the 15M cap bounds its cost (~3.5s per problem).
// It is gated by the set's TOTAL_NODE_BUDGET, exactly like tail5: a set
// whose base stages already cost ~180M+ nodes (fresh2, 188.3M) gets no
// pass2c instead of blowing the time limit. Fresh2's i005 win is the
// casualty (its 14.5M would push the set to 202.9M nodes, 54-58s);
// fc1's i009 win is kept (its set is at 153.7M, well under budget).
const hard19 = results.filter((r) => r.len >= 19);
const totalNodesSoFar = results.reduce((a, r) => a + r.nodes, 0);
if (hard19.length > 0 && totalNodesSoFar >= TOTAL_NODE_BUDGET) {
  log(`pass2c round skipped (set already at ${totalNodesSoFar.toLocaleString("en-US")} nodes >= ${TOTAL_NODE_BUDGET.toLocaleString("en-US")} budget)`);
} else if (hard19.length > 0) {
  log(`pass2c round: ${hard19.length} problem(s) still >= 19, order ${hard19.map((r) => `${r.id}(${r.len})`).join(" ")}`);
  for (const r of hard19) {
    const state = states.get(r.id)!;
    const facelets = readFileSync(join(INPUT_DIR, r.id, "cube.txt"), "utf8").trim();
    const t0 = Date.now();
    const nodesBefore = state.nodes;
    pass2cImprove(tables, state);
    const ms = Date.now() - t0;
    if (!state.bestMoves || !verifySolution(facelets, state.bestMoves)) {
      throw new Error(`${r.id}: pass2c solution failed verification, refusing to write`);
    }
    const text = movesToString(state.bestMoves) + "\n";
    const dir = join(OUTPUT_DIR, r.id);
    mkdirSync(dir, { recursive: true });
    writeFileSync(join(dir, "solution.txt"), text);
    log(
      `${r.id}: pass2c now ${state.best} moves, ` +
      `+${state.nodes - nodesBefore} nodes, ${(ms / 1000).toFixed(1)}s`,
    );
    r.len = state.best;
    r.nodes = state.nodes;
    r.ms += ms;
    r.stages = state.stageNodes;
  }
}

const totalMs = Date.now() - tAll0;
const totalNodes = results.reduce((a, r) => a + r.nodes, 0);
log(
  `done: ${results.map((r) => `${r.id}=${r.len}`).join(" ")} | ` +
  `total ${totalNodes.toLocaleString("en-US")} nodes, ${(totalMs / 1000).toFixed(1)}s search ` +
  `(build ${(buildMs / 1000).toFixed(1)}s), peak RSS ${(process.memoryUsage().rss / 1048576).toFixed(0)} MB`,
);
