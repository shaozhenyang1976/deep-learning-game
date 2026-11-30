import { FUTURE_BLOCK_TYPES } from "./future";
import {
  DEFAULT_POINTS,
  VOCAB,
  WQ,
  attend,
  clonePoints,
  dot2,
  keyOf,
  nextTokenScores,
  project,
  queryOf,
  tiedWords,
  tokenize,
  valueOf,
  wordId,
  type Ribbon,
  type Tok,
} from "./language";
import { getDef, socketsOf } from "./blocks";
import {
  accuracy,
  applyDelta,
  argmax,
  crossEntropy,
  dot,
  formatNum,
  formatPct,
  forward,
  meanCrossEntropy,
  predict,
  softmax,
  sum,
} from "./math";
import { splitExamples } from "./digits";
import type { BlockInstance, Example, Frame, Model, RunResult, Value } from "./types";

export class StudentError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "StudentError";
  }
}

export type RunOptions = {
  pixels: number[][];
  label: number | null;
  model: Model;
  selectedClass: number;
  library: Example[];
  train: Example[] | null;
  test: Example[] | null;
  sentence?: string;
  embeddings?: number[][];
  reveal?: boolean;
  lesson?: "scale" | "train" | "window" | "guess";
  window?: number;
  random?: () => number;
};

type Cell = { r: number; c: number };

type Ctx = {
  pixels: number[][];
  label: number | null;
  model: Model;
  selectedClass: number;
  library: Example[];
  train: Example[] | null;
  test: Example[] | null;
  sentence: string;
  points: number[][];
  reveal: boolean;
  focus: number | null;
  lastFocus: number | null;
  queryAt: number | null;
  live: Tok[] | null;
  ribbons: Ribbon[];
  wordScores: number[] | null;
  wordProbs: number[] | null;
  lesson: "scale" | "train" | "window" | "guess" | null;
  window: number | null;
  random: () => number;
  lit: string[];
  dropped: Tok[];
  tieWords: string[] | null;
  forcedGuess: { tied: string[]; word: string } | null;
  trained: { before: number; after: number } | null;
  originPixels: number[][];
  originLabel: number | null;
  vars: Map<string, Value>;
  classIndex: number | null;
  pixelLoop: Cell | null;
  weightLoop: { k: number; r: number; c: number } | null;
  focusClass: number | null;
  frozenProbs: number[] | null;
  repeatIndex: number | null;
  suppressPixelSweep: boolean;
  output: string | null;
  shows: number[];
  shownText: string[];
  formula: string;
  highlight: Cell | null;
  lastRead: Cell | null;
  scores: number[] | null;
  probs: number[] | null;
  error: number | null;
  chance: number | null;
  initialError: number | null;
  errorHistory: number[];
  trainAcc: number | null;
  testAcc: number | null;
  frames: Frame[];
};

export function runProgram(script: BlockInstance[], options: RunOptions): RunResult {
  const pixels = options.pixels.map((row) => row.slice());
  const model = {
    weights: options.model.weights.map((grid) => grid.map((row) => row.slice())),
    bias: options.model.bias.slice(),
    threshold: options.model.threshold,
    learningRate: options.model.learningRate,
  };
  const ctx: Ctx = {
    pixels,
    label: options.label,
    model,
    selectedClass: clampClass(options.selectedClass),
    library: options.library,
    train: options.train ? options.train.slice() : null,
    test: options.test ? options.test.slice() : null,
    sentence: options.sentence ?? "the cat sat on the mat",
    points: clonePoints(options.embeddings ?? DEFAULT_POINTS),
    reveal: Boolean(options.reveal),
    focus: null,
    lastFocus: null,
    queryAt: null,
    live: null,
    ribbons: [],
    wordScores: null,
    wordProbs: null,
    lesson: options.lesson ?? null,
    window: options.window ?? null,
    random: options.random ?? Math.random,
    lit: [],
    dropped: [],
    tieWords: null,
    forcedGuess: null,
    trained: null,
    originPixels: pixels,
    originLabel: options.label,
    vars: new Map(),
    classIndex: null,
    pixelLoop: null,
    weightLoop: null,
    focusClass: null,
    frozenProbs: null,
    repeatIndex: null,
    suppressPixelSweep: false,
    output: null,
    shows: [],
    shownText: [],
    formula: "",
    highlight: null,
    lastRead: null,
    scores: null,
    probs: null,
    error: null,
    chance: null,
    initialError: null,
    errorHistory: [],
    trainAcc: null,
    testAcc: null,
    frames: [],
  };

  let error: string | null = null;
  try {
    if (script.length === 0) {
      emit(ctx, {
        op: "empty",
        text: "The script is empty. Add a block, then press Run.",
      });
    } else {
      if (ctx.lesson === "train") showTrainingStep(ctx);
      execList(script, ctx);
      ctx.pixels = ctx.originPixels;
      ctx.label = ctx.originLabel;
      if (ctx.lastRead) ctx.highlight = ctx.lastRead;
      if (ctx.lastFocus != null) ctx.focus = ctx.lastFocus;
      emit(ctx, {
        op: "done",
        text: doneText(ctx),
        weights: snapWeights(ctx.model),
        bias: ctx.model.bias.slice(),
      });
    }
  } catch (caught) {
    if (caught instanceof StudentError) {
      error = caught.message;
      emit(ctx, { op: "error", text: caught.message, note: "The run stopped on this block." });
    } else {
      throw caught;
    }
  }

  return {
    frames: ctx.frames,
    output: ctx.output,
    shows: ctx.shows.slice(),
    shownText: ctx.shownText.slice(),
    error,
    model: ctx.model,
    trainAcc: ctx.trainAcc,
    testAcc: ctx.testAcc,
    errorHistory: ctx.errorHistory.slice(),
    finalError: ctx.error,
    finalChance: ctx.chance,
  };
}

function execList(blocks: BlockInstance[], ctx: Ctx): void {
  for (const block of blocks) execBlock(block, ctx);
}

function currentTokens(ctx: Ctx): Tok[] {
  const context = ctx.vars.get("context");
  if (context?.t === "tokenlist") return context.items;
  const stored = ctx.vars.get("tokens");
  if (stored?.t === "tokenlist") return stored.items;
  if (ctx.live?.length) return ctx.live;
  if (!ctx.sentence.trim()) return [];
  try {
    return tokenize(ctx.sentence);
  } catch {
    return [];
  }
}

function rememberTokens(ctx: Ctx, items: Tok[]) {
  ctx.live = items;
  if (items.length) ctx.focus = items[items.length - 1].at;
}

function pointOf(ctx: Ctx, id: number): number[] {
  return ctx.points[id].slice();
}

function projectionLine(ctx: Ctx): string {
  const token = currentTokens(ctx).find((item) => item.at === ctx.focus);
  if (!token) return "A query is a small weight grid times the word’s point.";
  const point = pointOf(ctx, token.id);
  const product = project(WQ, point);
  const productText = `(${formatNum(product[0])}, ${formatNum(product[1])})`;
  if (token.word === "the") {
    return `Query of “the” = Wq × embed(“the”) = ${productText}. This multiply is only the worked example for “the”. The attention shares are the same softmax idea as Level 3, computed from this sentence. Mixing values by those shares is a weighted sum, like the neuron. The keys and values here are hand-built toys. A real model learns them.`;
  }
  return `Wq × embed(“${token.word}”) = ${productText}. Do not read this as the query for every word. The worked example is the one that fits “the”.`;
}

function asToken(value: Value, what: string): Tok {
  if (value.t !== "token") throw new StudentError(`${what} needs a word from the sentence.`);
  return value;
}

function asTokenList(value: Value, what: string): Tok[] {
  if (value.t !== "tokenlist") throw new StudentError(`${what} needs a list of words.`);
  return value.items;
}

const HONESTY =
  "In this game the points, the scores, and the ribbons were set so the lesson is easy to see. In a real model those numbers are learned, the way you already nudged weights on the digits.";

function lightStep(ctx: Ctx, step: string) {
  if (ctx.lesson !== "scale") return;
  if (!ctx.lit.includes(step)) ctx.lit.push(step);
}

function showTrainingStep(ctx: Ctx) {
  const picture = [
    [0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0],
  ];
  const before = ctx.model.weights[1][2][2];
  applyDelta(ctx.model, picture, 1, 1);
  const after = ctx.model.weights[1][2][2];
  ctx.trained = { before, after };
  emit(ctx, {
    op: "train-step",
    text: `Training moved the middle weight of digit 1 from ${formatNum(before)} to ${formatNum(after)}. Guessing the next word does not move it.`,
  });
}

function clipWindow(ctx: Ctx, items: Tok[]): { kept: Tok[]; dropped: Tok[] } {
  if (!ctx.window || items.length <= ctx.window) return { kept: items, dropped: [] };
  return { kept: items.slice(items.length - ctx.window), dropped: items.slice(0, items.length - ctx.window) };
}

function paintWords(ctx: Ctx, vector: number[]) {
  const scores = nextTokenScores(vector[0], vector[1], ctx.points);
  const probs = softmax(scores);
  ctx.wordScores = scores;
  ctx.wordProbs = probs;
  ctx.probs = probs;
  ctx.scores = scores;
}

function execWord(block: BlockInstance, ctx: Ctx): boolean {
  if (block.type === "append_token") {
    const token = asToken(readSocket(block, "token", ctx), "append");
    const name = block.fields.name === "tokens" ? "tokens" : "context";
    const current = ctx.vars.get(name);
    const items = current?.t === "tokenlist" ? current.items.slice() : currentTokens(ctx).slice();
    const next = { word: token.word, id: token.id, at: items.length + 1 };
    items.push(next);
    ctx.vars.set(name, { t: "tokenlist", items });
    ctx.focus = next.at;
    emit(ctx, { op: "append", text: `Appended “${next.word}”. The sentence is now ${items.map((item) => item.word).join(" ")}.` });
    return true;
  }
  if (block.type === "generate") {
    const { n, note } = readCount(block.fields.n, 1, 8, "Generate");
    if (note) emit(ctx, { op: "note", text: note });
    const name = "context";
    const stored = ctx.vars.get(name);
    let items = stored?.t === "tokenlist" ? stored.items.slice() : currentTokens(ctx).slice();
    if (!items.length) throw new StudentError("Generate needs a sentence to continue. Split one into tokens first.");
    for (let step = 0; step < n; step += 1) {
      const last = items[items.length - 1];
      const point = pointOf(ctx, last.id);
      paintWords(ctx, point);
      const nextId = argmax(ctx.wordProbs ?? []);
      const next = { word: VOCAB[nextId], id: nextId, at: items.length + 1 };
      items = items.concat(next);
      ctx.vars.set(name, { t: "tokenlist", items });
      ctx.focus = next.at;
      const tied = tiedWords(ctx.wordProbs ?? []);
      const sentence = items.map((item) => item.word).join(" ");
      if (tied.length >= 2) ctx.forcedGuess = { tied, word: next.word };
      ctx.formula = sentence;
      emit(ctx, {
        op: "generate",
        text: tied.length
          ? `The shares for ${tied.join(" and ")} were tied, so “${next.word}” is a forced guess. The sentence is ${sentence}.`
          : `Guessed “${next.word}” after “${last.word}”. The sentence is ${sentence}.`,
        note: ctx.lesson === "train" ? HONESTY : "",
      });
    }
    return true;
  }
  if (block.type === "for_each_earlier") {
    const tokens = currentTokens(ctx);
    const last = tokens[tokens.length - 1];
    if (!last) throw new StudentError("The sentence is empty, so there is no earlier word.");
    ctx.focus = last.at;
    const earlier = tokens.filter((token) => token.at < last.at);
    for (const token of earlier) {
      ctx.vars.set("this", { t: "token", ...token });
      ctx.focus = token.at;
      emit(ctx, { op: "earlier", text: `Earlier word: “${token.word}”.` });
      execList(block.inner ?? [], ctx);
    }
    ctx.focus = last.at;
    return true;
  }
  return false;
}

function evalWord(block: BlockInstance, ctx: Ctx): Value | null {
  switch (block.type) {
    case "split_tokens": {
      const typed = block.inputs.text ? renderValue(readSocket(block, "text", ctx)) : (block.literals.text ?? "").trim();
      const untouched = !block.inputs.text && (typed === "" || typed === "the cat sat on the mat");
      const raw = untouched && ctx.sentence.trim() ? ctx.sentence : typed || ctx.sentence;
      let items: Tok[];
      try {
        items = tokenize(raw);
      } catch (error) {
        throw new StudentError(error instanceof Error ? error.message : "That sentence uses a word outside the, cat, sat, on, and mat.");
      }
      items.forEach((token) => {
        ctx.focus = token.at;
        emit(ctx, { op: "token", text: `Word ${token.at}: “${token.word}”, id ${token.id}.` });
      });
      rememberTokens(ctx, items);
      const windowed = clipWindow(ctx, items);
      if (windowed.dropped.length) {
        ctx.dropped = windowed.dropped;
        emit(ctx, {
          op: "window",
          text: `The window keeps the last ${ctx.window} words: ${windowed.kept.map((token) => token.word).join(" ")}. Outside it, gone: ${windowed.dropped.map((token) => token.word).join(" ")}. The model cannot use those words.`,
        });
      }
      return { t: "tokenlist", items };
    }
    case "token_at": {
      const at = Math.round(Number(block.fields.i));
      const items = currentTokens(ctx);
      const token = items.find((item) => item.at === at);
      if (!token) throw new StudentError(`There is no word at position ${at}. This sentence has ${items.length}.`);
      ctx.focus = token.at;
      emit(ctx, { op: "token", text: `Position ${token.at} is “${token.word}”.` });
      return { t: "token", ...token };
    }
    case "last_token": {
      const items = asTokenList(readSocket(block, "tokens", ctx), "last token");
      const token = items[items.length - 1];
      if (!token) throw new StudentError("That list of words is empty.");
      ctx.focus = token.at;
      emit(ctx, { op: "token", text: `The last word is “${token.word}”.` });
      return { t: "token", ...token };
    }
    case "id_of": {
      const token = asToken(readSocket(block, "token", ctx), "id of");
      ctx.focus = token.at;
      emit(ctx, { op: "id", text: `“${token.word}” has id ${token.id}. The same word always has this id.` });
      return { t: "number", v: token.id };
    }
    case "vocabulary": {
      const items = VOCAB.map((word, id) => ({ word, id, at: id + 1 }));
      emit(ctx, { op: "vocab", text: "The vocabulary is the, cat, sat, on, mat." });
      return { t: "tokenlist", items };
    }
    case "embedding_table":
      return { t: "matrix", v: ctx.points.map((row) => row.slice()), classIndex: null };
    case "row_of": {
      const index = Math.round(asNumber(readSocket(block, "n", ctx), "The row"));
      const matrix = readSocket(block, "matrix", ctx);
      if (matrix.t !== "matrix") throw new StudentError("row of needs a table, such as the embedding table.");
      if (index < 0 || index >= matrix.v.length) {
        throw new StudentError(`Row ${index} is outside the table. Word ids run from 0 to ${matrix.v.length - 1}.`);
      }
      const row = matrix.v[index].slice();
      lightStep(ctx, "embed");
      ctx.formula = `row ${index} = (${row.map((item) => formatNum(item)).join(", ")})`;
      emit(ctx, { op: "point", text: `Row ${index} is the point (${row.map((item) => formatNum(item)).join(", ")}).` });
      return { t: "vector", v: row };
    }
    case "embed": {
      const token = asToken(readSocket(block, "token", ctx), "embed");
      const point = pointOf(ctx, token.id);
      ctx.focus = token.at;
      lightStep(ctx, "embed");
      ctx.formula = `embed(${token.word}) = (${formatNum(point[0])}, ${formatNum(point[1])})`;
      emit(ctx, { op: "point", text: `“${token.word}” sits at (${formatNum(point[0])}, ${formatNum(point[1])}).` });
      return { t: "vector", v: point };
    }
    case "add_vectors": {
      const left = asFlat(readSocket(block, "a", ctx), "The first list");
      const right = asFlat(readSocket(block, "b", ctx), "The second list");
      if (left.length !== right.length) throw new StudentError("Those two lists have different lengths.");
      return { t: "vector", v: left.map((item, index) => item + right[index]) };
    }
    case "this_token": {
      const stored = ctx.vars.get("this");
      if (stored?.t !== "token") throw new StudentError("this token works inside for each earlier token.");
      return stored;
    }
    case "scores_for_next": {
      const vector = asFlat(readSocket(block, "v", ctx), "scores for next token");
      if (vector.length < 2) throw new StudentError("The next-word scores need a point with two numbers.");
      paintWords(ctx, vector);
      lightStep(ctx, "softmax");
      const shares = ctx.wordProbs ?? [];
      const tied = tiedWords(shares);
      const top = argmax(shares);
      emit(ctx, {
        op: "word-scores",
        text: tied.length
          ? `Scores for the next word. ${tied.join(" and ")} are tied. Neither one is ahead.`
          : `Scores for the next word. The highest share right now is “${VOCAB[top]}”.`,
      });
      return { t: "vector", v: ctx.wordScores ?? [] };
    }
    case "pick_next": {
      const values = asVector(readSocket(block, "v", ctx), "pick next token");
      const shares = sharesOf(values);
      const tied = tiedWords(shares);
      const items = currentTokens(ctx);
      if (items.length) ctx.focus = items[items.length - 1].at;
      if (tied.length >= 2) {
        ctx.tieWords = tied;
        const names = tied.join(" and ");
        const forced =
          ctx.lesson === "guess"
            ? `${names} are tied, and there is no button for “I don’t know.” A model still has to say a word. That forced guess is the same shape as a fluent hallucination.`
            : `${names} are tied. Neither one won.`;
        emit(ctx, { op: "tie", text: forced });
        return { t: "text", v: `tie: ${names}` };
      }
      ctx.tieWords = null;
      const index = argmax(shares);
      const word = VOCAB[index] ?? VOCAB[0];
      const id = wordId(word);
      emit(ctx, { op: "pick-word", text: `The highest share is “${word}”.` });
      return { t: "token", word, id, at: (items.at(-1)?.at ?? 0) + 1 };
    }
    case "sample_next": {
      const values = asVector(readSocket(block, "v", ctx), "sample next token");
      const probs = sharesOf(values);
      let roll = ctx.random();
      let index = 0;
      for (let i = 0; i < probs.length; i += 1) {
        roll -= probs[i];
        if (roll <= 0) {
          index = i;
          break;
        }
      }
      const word = VOCAB[index];
      emit(ctx, { op: "sample-word", text: `A fresh draw of ${formatNum(roll)} landed on “${word}”. Another run can land on a different word.` });
      return { t: "token", word, id: index, at: currentTokens(ctx).length + 1 };
    }
    case "query_of": {
      const token = asToken(readSocket(block, "token", ctx), "query of");
      ctx.focus = token.at;
      const vector = queryOf(token.id);
      ctx.queryAt = token.at;
      emit(ctx, { op: "qkv", text: `Query of “${token.word}” is what that word is looking for.` });
      return { t: "vector", v: vector };
    }
    case "key_of": {
      const token = asToken(readSocket(block, "token", ctx), "key of");
      const vector = keyOf(token.id);
      emit(ctx, { op: "qkv", text: `Key of “${token.word}” is what that word has.` });
      return { t: "vector", v: vector };
    }
    case "value_of": {
      const token = asToken(readSocket(block, "token", ctx), "value of");
      const vector = valueOf(token.id);
      emit(ctx, { op: "qkv", text: `Value of “${token.word}” is what that word passes along.` });
      return { t: "vector", v: vector };
    }
    case "match": {
      const left = asFlat(readSocket(block, "q", ctx), "The query");
      const right = asFlat(readSocket(block, "k", ctx), "The key");
      lightStep(ctx, "attention");
      const score = dot2(left, right);
      const here = ctx.vars.get("this");
      const target = ctx.queryAt ?? currentTokens(ctx).at(-1)?.at ?? null;
      if (here?.t === "token" && target != null) {
        ctx.ribbons = ctx.ribbons.filter((ribbon) => ribbon.from !== here.at).concat({
          from: here.at,
          to: target,
          weight: score,
        });
      }
      emit(ctx, { op: "match", text: `Match score ${formatNum(score)}.` });
      return { t: "number", v: score };
    }
    case "attention_weights": {
      readSocket(block, "q", ctx);
      const matches = asVector(readSocket(block, "keys", ctx), "The match scores");
      const weights = softmax(matches);
      lightStep(ctx, "softmax");
      ctx.vars.set("weights", { t: "vector", v: weights });
      if (ctx.ribbons.length === weights.length) {
        ctx.ribbons = ctx.ribbons.map((ribbon, index) => ({ ...ribbon, weight: weights[index] }));
      }
      emit(ctx, { op: "attn", text: "The match scores are now shares of one whole. Thicker ribbons got more of the mix." });
      return { t: "vector", v: weights };
    }
    case "weighted_sum": {
      lightStep(ctx, "weighted sum");
      const weights = asVector(readSocket(block, "weights", ctx), "The shares");
      const earlier = currentTokens(ctx).filter((token, _index, all) => token.at < all[all.length - 1].at);
      const vector = [0, 0];
      earlier.forEach((token, index) => {
        const share = weights[index] ?? 0;
        const value = valueOf(token.id);
        vector[0] += share * value[0];
        vector[1] += share * value[1];
      });
      emit(ctx, { op: "mix", text: `The mix of values is (${formatNum(vector[0])}, ${formatNum(vector[1])}).` });
      return { t: "vector", v: vector };
    }
    case "attend": {
      const tokens = asTokenList(readSocket(block, "context", ctx), "attend");
      const token = asToken(readSocket(block, "token", ctx), "attend");
      const windowed = clipWindow(ctx, tokens);
      ctx.dropped = windowed.dropped;
      const focus = windowed.kept.find((item) => item.at === token.at) ?? windowed.kept[windowed.kept.length - 1];
      const result = attend(windowed.kept, focus?.at ?? token.at);
      lightStep(ctx, "attention");
      ctx.ribbons = result.ribbons;
      ctx.focus = focus?.at ?? token.at;
      ctx.formula = `attend = (${formatNum(result.vector[0])}, ${formatNum(result.vector[1])})`;
      const gone = windowed.dropped.length
        ? ` Outside the window, gone: ${windowed.dropped.map((item) => item.word).join(" ")}. The model cannot use those words.`
        : "";
      emit(ctx, {
        op: "attend",
        text: `Attention from “${focus?.word ?? token.word}” mixes the words still in reach. Thicker ribbons matter more.${gone}`,
      });
      return { t: "vector", v: result.vector };
    }
    default:
      return null;
  }
}

function execBlock(block: BlockInstance, ctx: Ctx): void {
  if (execWord(block, ctx)) return;
  const def = getDef(block.type);
  if (!def || (def.shape !== "stack" && def.shape !== "c" && def.shape !== "celse")) {
    if (FUTURE_BLOCK_TYPES.has(block.type)) {
      throw new StudentError(
        "Tokens, embeddings, and attention are not in this version. They plug into this same block engine later.",
      );
    }
    throw new StudentError(`"${block.type}" is a value block. Drop it into a slot, or attach a stack block.`);
  }
  switch (block.type) {
    case "show": {
      const value = readSocket(block, "value", ctx);
      if (value.t === "token") ctx.focus = value.at;
      const rendered = renderValue(value);
      if (value.t === "number") ctx.shows.push(value.v);
      ctx.shownText.push(rendered);
      const fromError = block.inputs.value?.type === "error_of";
      ctx.formula = fromError ? `error = ${rendered}` : `show ${rendered}`;
      emit(ctx, {
        op: "show",
        text: fromError
          ? `Error is ${rendered}. The chance of the right digit is ${formatPct(ctx.chance ?? 0)}.`
          : `Showing ${rendered}.`,
      });
      return;
    }
    case "output": {
      const value = readSocket(block, "value", ctx);
      if (value.t === "text" && value.v.startsWith("tie:")) {
        ctx.output = null;
        const names = ctx.tieWords?.join(" and ") ?? value.v.slice(5);
        emit(ctx, { op: "output", text: `${names} are tied. The output does not pick a winner.` });
        return;
      }
      if (value.t === "token") {
        const items = currentTokens(ctx);
        const known = items.some((item) => item.at === value.at);
        ctx.focus = known ? value.at : (items.at(-1)?.at ?? ctx.focus);
      }
      ctx.output = renderValue(value);
      ctx.formula = `output ${ctx.output}`;
      emit(ctx, { op: "output", text: `Output: ${ctx.output}.` });
      return;
    }
    case "set_var": {
      const name = varName(block);
      const value = readSocket(block, "value", ctx);
      ctx.vars.set(name, value);
      ctx.formula = `${name} = ${renderValue(value)}`;
      if (name === "scores" && value.t === "vector") ctx.scores = value.v.slice();
      if (name === "probs" && value.t === "vector") ctx.probs = value.v.slice();
      emit(ctx, { op: "set", text: `Set ${name} to ${renderValue(value)}.` });
      return;
    }
    case "change_var": {
      const name = varName(block);
      const amount = asNumber(readSocket(block, "n", ctx), "The change");
      const current = ctx.vars.get(name);
      const asList = (name === "scores" || name === "matches") && (!current || current.t === "vector");
      if (asList) {
        const list = current && current.t === "vector" ? current.v.slice() : [];
        list.push(amount);
        ctx.vars.set(name, { t: "vector", v: list });
        if (name === "scores") ctx.scores = list.slice();
        const classNo = ctx.classIndex ?? list.length - 1;
        ctx.formula = name === "matches" ? `matches has ${list.length}` : `scores[${classNo}] = ${formatNum(amount)}`;
        emit(ctx, {
          op: "append-score",
          text:
            name === "matches"
              ? `Added a match score of ${formatNum(amount)}. The list now has ${list.length}.`
              : `Class ${classNo} scored ${formatNum(amount)}. The list now has ${list.length}.`,
        });
        return;
      }
      if (current && current.t !== "number") {
        throw new StudentError(
          `${name} holds a list. change adds to a number. Use the name scores when you want a list of class scores.`,
        );
      }
      const next = (current && current.t === "number" ? current.v : 0) + amount;
      ctx.vars.set(name, { t: "number", v: next });
      ctx.formula = `${name} = ${formatNum(next)}`;
      emit(ctx, { op: "change", text: `${name} is now ${formatNum(next)}.` });
      return;
    }
    case "add_pixel": {
      const cell = readCell(block, ctx);
      const current = ctx.vars.get("score");
      const prev = current && current.t === "number" ? current.v : 0;
      const next = prev + cell.v;
      ctx.vars.set("score", { t: "number", v: next });
      ctx.highlight = { r: cell.r, c: cell.c };
      ctx.formula = `score = ${formatNum(next)}`;
      emit(ctx, {
        op: "add-pixel",
        text: `Row ${cell.r + 1}, column ${cell.c + 1} is ${cell.v}. Score is now ${formatNum(next)}.`,
      });
      return;
    }
    case "for_each_pixel": {
      for (let r = 0; r < 5; r += 1) {
        for (let c = 0; c < 5; c += 1) {
          ctx.pixelLoop = { r, c };
          ctx.highlight = { r, c };
          emit(ctx, {
            op: "pixel-step",
            text: `Visiting row ${r + 1}, column ${c + 1}.`,
          });
          execList(block.inner ?? [], ctx);
        }
      }
      ctx.pixelLoop = null;
      ctx.highlight = null;
      return;
    }
    case "for_each_class": {
      const saved = ctx.classIndex;
      for (let k = 0; k < 10; k += 1) {
        ctx.classIndex = k;
        emit(ctx, { op: "class-step", text: `Class ${k}. Weight grid and bias now mean digit ${k}.` });
        execList(block.inner ?? [], ctx);
      }
      ctx.classIndex = saved;
      return;
    }
    case "for_each_weight": {
      const grid = readSocket(block, "grid", ctx);
      if (grid.t !== "matrix" || grid.classIndex == null) {
        throw new StudentError("for each weight needs a weight grid, so the nudge knows which class to push.");
      }
      const k = grid.classIndex;
      const seen = forward(ctx.model, ctx.pixels);
      ctx.frozenProbs = seen.probs;
      ctx.scores = seen.scores;
      ctx.probs = seen.probs;
      rememberError(ctx, seen.probs);
      const detail = ctx.repeatIndex == null || ctx.repeatIndex === 0;
      for (let r = 0; r < 5; r += 1) {
        for (let c = 0; c < 5; c += 1) {
          ctx.weightLoop = { k, r, c };
          if (detail) {
            ctx.highlight = { r, c };
            emit(ctx, {
              op: "weight-step",
              text: `Weight for class ${k}, row ${r + 1}, column ${c + 1}. Pixel there is ${ctx.pixels[r][c]}.`,
            });
          }
          execList(block.inner ?? [], ctx);
        }
      }
      ctx.weightLoop = null;
      ctx.frozenProbs = null;
      ctx.highlight = null;
      const after = forward(ctx.model, ctx.pixels);
      ctx.scores = after.scores;
      ctx.probs = after.probs;
      rememberError(ctx, after.probs);
      emit(ctx, {
        op: "weight-sweep",
        text:
          ctx.label == null
            ? "Finished one pass over the weight grid."
            : `One pass over class ${k}. Chance of digit ${ctx.label} is ${formatPct(after.probs[ctx.label])}.`,
        weights: snapWeights(ctx.model),
        bias: ctx.model.bias.slice(),
      });
      return;
    }
    case "for_each_example": {
      const data = asDataset(readSocket(block, "data", ctx));
      if (data.examples.length === 0) throw new StudentError(`${data.name} has no pictures.`);
      const savedPixels = ctx.pixels;
      const savedLabel = ctx.label;
      data.examples.forEach((example, index) => {
        ctx.pixels = example.pixels;
        ctx.label = example.label;
        ctx.frozenProbs = null;
        emit(ctx, {
          op: "example-step",
          text: `${data.name}, picture ${index + 1} of ${data.examples.length}: ${example.name}.`,
        });
        execList(block.inner ?? [], ctx);
      });
      ctx.pixels = savedPixels;
      ctx.label = savedLabel;
      ctx.frozenProbs = null;
      return;
    }
    case "repeat_n": {
      const { n, note } = readCount(block.fields.n, 1, 40, "Repeat");
      if (note) emit(ctx, { op: "note", text: note });
      for (let i = 0; i < n; i += 1) {
        ctx.repeatIndex = i;
        execList(block.inner ?? [], ctx);
      }
      ctx.repeatIndex = null;
      return;
    }
    case "if_else": {
      const cond = asBoolean(readSocket(block, "cond", ctx), "if");
      emit(ctx, {
        op: "if",
        text: cond ? "The condition is true. The first branch runs." : "The condition is false. The else branch runs.",
      });
      execList(cond ? (block.inner ?? []) : (block.elseInner ?? []), ctx);
      return;
    }
    case "nudge_at": {
      const r = cellIndex(block.fields.row, "Row");
      const c = cellIndex(block.fields.col, "Column");
      const k = classIndexField(block.fields.class);
      const seen = forward(ctx.model, ctx.pixels);
      ctx.frozenProbs = seen.probs;
      ctx.scores = seen.scores;
      ctx.probs = seen.probs;
      if (ctx.initialError == null) rememberError(ctx, seen.probs);
      ctx.focusClass = k;
      const amount = asNumber(readSocket(block, "n", ctx), "The nudge");
      ctx.focusClass = null;
      ctx.frozenProbs = null;
      ctx.model.weights[k][r][c] += amount;
      const after = forward(ctx.model, ctx.pixels);
      ctx.scores = after.scores;
      ctx.probs = after.probs;
      rememberError(ctx, after.probs);
      ctx.highlight = { r, c };
      ctx.formula = `Δw = ${formatNum(amount)}`;
      emit(ctx, {
        op: "nudge",
        text: `Class ${k}, row ${r + 1}, column ${c + 1} moved by ${formatNum(amount)}. The weight is now ${formatNum(ctx.model.weights[k][r][c])}.`,
        weights: snapWeights(ctx.model),
        bias: ctx.model.bias.slice(),
      });
      return;
    }
    case "nudge_by": {
      if (!ctx.weightLoop) {
        throw new StudentError(
          "nudge weight by works inside for each weight. For a single cell, use nudge weight at row, column, of class.",
        );
      }
      const { k, r, c } = ctx.weightLoop;
      const amount = asNumber(readSocket(block, "n", ctx), "The nudge");
      ctx.model.weights[k][r][c] += amount;
      const detail = ctx.repeatIndex == null || ctx.repeatIndex === 0;
      if (detail) {
        ctx.highlight = { r, c };
        ctx.formula = `Δw = ${formatNum(amount)}`;
        emit(ctx, {
          op: "nudge",
          text: `Nudged class ${k} at row ${r + 1}, column ${c + 1} by ${formatNum(amount)}.`,
          weights: snapWeights(ctx.model),
          bias: ctx.model.bias.slice(),
        });
      }
      return;
    }
    case "improve": {
      if (ctx.label == null) {
        throw new StudentError("improve needs a labeled picture. Load a sample digit, or set the label under the grid.");
      }
      const { n, note } = readCount(block.fields.n, 1, 40, "Steps");
      if (note) emit(ctx, { op: "note", text: note });
      const lr = ctx.model.learningRate;
      rememberError(ctx, forward(ctx.model, ctx.pixels).probs);
      emit(ctx, {
        op: "improve-start",
        text: `Starting error ${formatNum(ctx.error ?? 0)}. Chance the digit is ${ctx.label}: ${formatPct(ctx.chance ?? 0)}.`,
      });
      for (let step = 0; step < n; step += 1) {
        applyDelta(ctx.model, ctx.pixels, ctx.label, lr);
        const after = forward(ctx.model, ctx.pixels);
        ctx.scores = after.scores;
        ctx.probs = after.probs;
        rememberError(ctx, after.probs);
        emit(ctx, {
          op: "improve-step",
          text: `Step ${step + 1} of ${n}. Chance the digit is ${ctx.label}: ${formatPct(after.probs[ctx.label])}.`,
          note: "Each step nudges every class by learning rate × pixel × (target − prediction), and nudges the bias too.",
          weights: snapWeights(ctx.model),
          bias: ctx.model.bias.slice(),
        });
      }
      return;
    }
    case "split": {
      const source = block.inputs.data
        ? asDataset(readSocket(block, "data", ctx))
        : { name: "data", examples: ctx.library };
      const { n, note } = readCount(block.fields.pct, 10, 90, "Train percent");
      if (note) emit(ctx, { op: "note", text: note });
      const parts = splitExamples(source.examples, n);
      if (parts.train.length === 0 || parts.test.length === 0) {
        throw new StudentError("That split left one of the piles empty. Keep some pictures for the test.");
      }
      ctx.train = parts.train;
      ctx.test = parts.test;
      emit(ctx, {
        op: "split",
        text: `Split ${source.examples.length} pictures into ${parts.train.length} training and ${parts.test.length} test.`,
      });
      return;
    }
    case "train_epochs": {
      if (!ctx.train || ctx.train.length === 0) {
        throw new StudentError("The training pile is empty. Split data into train and test first.");
      }
      const { n, note } = readCount(block.fields.n, 1, 30, "Epochs");
      if (note) emit(ctx, { op: "note", text: note });
      const lr = ctx.model.learningRate;
      const before = meanCrossEntropy(ctx.model, ctx.train);
      ctx.error = before;
      ctx.errorHistory.push(before);
      if (ctx.initialError == null) ctx.initialError = before;
      emit(ctx, {
        op: "train-start",
        text: `Training starts from error ${formatNum(before)} on ${ctx.train.length} pictures. The test pile stays shut.`,
      });
      for (let epoch = 0; epoch < n; epoch += 1) {
        for (const example of ctx.train) {
          applyDelta(ctx.model, example.pixels, example.label, lr);
        }
        const trainAcc = accuracy(ctx.model, ctx.train);
        const testAcc = ctx.test && ctx.test.length > 0 ? accuracy(ctx.model, ctx.test) : null;
        const meanErr = meanCrossEntropy(ctx.model, ctx.train);
        ctx.trainAcc = trainAcc;
        ctx.testAcc = testAcc;
        ctx.error = meanErr;
        ctx.errorHistory.push(meanErr);
        if (ctx.initialError == null) ctx.initialError = meanErr;
        const sample = ctx.train[epoch % ctx.train.length];
        ctx.pixels = sample.pixels;
        ctx.label = sample.label;
        const after = forward(ctx.model, sample.pixels);
        ctx.probs = after.probs;
        ctx.scores = after.scores;
        ctx.chance = after.probs[sample.label];
        emit(ctx, {
          op: "epoch",
          text: `Epoch ${epoch + 1} of ${n}, training pile only. Practice accuracy ${formatPct(trainAcc)}.${
            testAcc == null ? "" : ` Test accuracy ${formatPct(testAcc)}.`
          }`,
          note: "Nudges look only at the training pile.",
          weights: snapWeights(ctx.model),
          bias: ctx.model.bias.slice(),
        });
      }
      return;
    }
    case "show_compare": {
      if (!ctx.train || !ctx.test || ctx.train.length === 0 || ctx.test.length === 0) {
        throw new StudentError("show train vs test needs both piles. Split data first.");
      }
      const trainAcc = playPile(ctx, "Training", ctx.train);
      const testAcc = playPile(ctx, "Test", ctx.test);
      ctx.trainAcc = trainAcc;
      ctx.testAcc = testAcc;
      ctx.pixels = ctx.originPixels;
      ctx.label = ctx.originLabel;
      ctx.formula = `train ${formatPct(trainAcc)} · test ${formatPct(testAcc)}`;
      emit(ctx, {
        op: "bars",
        text: `Training accuracy ${formatPct(trainAcc)}. Test accuracy ${formatPct(testAcc)}.`,
        note: "Both numbers are the share of pictures whose top guess matches the label.",
      });
      return;
    }
    default:
      throw new StudentError(`No runner for ${block.type} yet.`);
  }
}

function playPile(ctx: Ctx, name: string, examples: Example[]): number {
  let correct = 0;
  const shown = new Set<number>();
  const limit = Math.min(6, examples.length);
  for (let i = 0; i < limit; i += 1) shown.add(i);
  shown.add(examples.length - 1);
  examples.forEach((example, index) => {
    const guess = predict(ctx.model, example.pixels);
    if (guess === example.label) correct += 1;
    if (!shown.has(index)) return;
    ctx.pixels = example.pixels;
    ctx.label = example.label;
    const probs = forward(ctx.model, example.pixels).probs;
    ctx.probs = probs;
    ctx.scores = forward(ctx.model, example.pixels).scores;
    emit(ctx, {
      op: "grade",
      text: `${name} ${index + 1} of ${examples.length}: labeled ${example.label}, model says ${guess}.`,
    });
  });
  return correct / examples.length;
}

function evalBlock(block: BlockInstance, ctx: Ctx): Value {
  const wordValue = evalWord(block, ctx);
  if (wordValue) return wordValue;
  if (FUTURE_BLOCK_TYPES.has(block.type)) {
    throw new StudentError(
      "Tokens, embeddings, and attention are not in this version. They plug into this same block engine later.",
    );
  }
  switch (block.type) {
    case "pixel_at": {
      const cell = readCell(block, ctx);
      ctx.highlight = { r: cell.r, c: cell.c };
      ctx.formula = `pixel(${cell.r + 1}, ${cell.c + 1}) = ${cell.v}`;
      emit(ctx, {
        op: "pixel",
        text:
          cell.v === 1
            ? `Row ${cell.r + 1}, column ${cell.c + 1} is ink (1).`
            : `Row ${cell.r + 1}, column ${cell.c + 1} is empty (0).`,
      });
      return { t: "number", v: cell.v };
    }
    case "all_pixels": {
      const values = ctx.pixels.flat();
      if (!ctx.suppressPixelSweep) {
        for (let r = 0; r < 5; r += 1) {
          for (let c = 0; c < 5; c += 1) {
            ctx.highlight = { r, c };
            emit(ctx, {
              op: "read-all",
              text: `Row ${r + 1}, column ${c + 1} is ${ctx.pixels[r][c] === 1 ? "ink" : "empty"}.`,
            });
          }
        }
      }
      ctx.formula = "25 pixels";
      return { t: "vector", v: values };
    }
    case "this_pixel": {
      const cell = currentCell(ctx);
      if (!cell) {
        throw new StudentError("this pixel only works inside for each pixel, or beside the weight you are nudging.");
      }
      const value = ctx.pixels[cell.r][cell.c];
      ctx.highlight = cell;
      return { t: "number", v: value };
    }
    case "row": {
      const cell = currentCell(ctx);
      if (!cell) throw new StudentError("row only works inside for each pixel.");
      return { t: "number", v: cell.r + 1 };
    }
    case "col": {
      const cell = currentCell(ctx);
      if (!cell) throw new StudentError("col only works inside for each pixel.");
      return { t: "number", v: cell.c + 1 };
    }
    case "label": {
      if (ctx.label == null) {
        throw new StudentError("This picture has no label. Load a sample digit, or choose what your drawing is supposed to be.");
      }
      return { t: "number", v: ctx.label };
    }
    case "data":
      return { t: "dataset", name: "data", examples: ctx.library };
    case "training_set": {
      if (!ctx.train || ctx.train.length === 0) {
        throw new StudentError("There is no training pile yet. Split data into train and test.");
      }
      return { t: "dataset", name: "training set", examples: ctx.train };
    }
    case "test_set": {
      if (!ctx.test || ctx.test.length === 0) {
        throw new StudentError("There is no test pile yet. Split data into train and test.");
      }
      return { t: "dataset", name: "test set", examples: ctx.test };
    }
    case "sum_of": {
      const values = asFlat(readSocket(block, "v", ctx), "sum of");
      const total = sum(values);
      ctx.formula = `sum = ${formatNum(total)}`;
      emit(ctx, { op: "sum", text: `The ${values.length} numbers add up to ${formatNum(total)}.` });
      return { t: "number", v: total };
    }
    case "mul": {
      const left = asNumber(readSocket(block, "a", ctx), "The left factor");
      const right = asNumber(readSocket(block, "b", ctx), "The right factor");
      const value = left * right;
      ctx.formula = `${formatNum(left)} × ${formatNum(right)} = ${formatNum(value)}`;
      return { t: "number", v: value };
    }
    case "sub": {
      const left = asNumber(readSocket(block, "a", ctx), "The left side");
      const right = asNumber(readSocket(block, "b", ctx), "The right side");
      return { t: "number", v: left - right };
    }
    case "gt": {
      const left = asNumber(readSocket(block, "a", ctx), "The left side");
      const right = asNumber(readSocket(block, "b", ctx), "The right side");
      const value = left > right;
      ctx.formula = `${formatNum(left)} > ${formatNum(right)}`;
      emit(ctx, {
        op: "compare",
        text: `${formatNum(left)} ${value ? "is above" : "is not above"} ${formatNum(right)}.`,
      });
      return { t: "boolean", v: value };
    }
    case "dot": {
      lightStep(ctx, "weighted sum");
      const left = readSocket(block, "a", ctx);
      const right = readSocket(block, "b", ctx);
      const a = asFlat(left, "The left list");
      const b = asFlat(right, "The right list");
      if (a.length !== b.length) {
        throw new StudentError(`Those lists have different lengths (${a.length} and ${b.length}).`);
      }
      let total = 0;
      if (a.length === 25) {
        for (let i = 0; i < 25; i += 1) {
          total += a[i] * b[i];
          ctx.highlight = { r: Math.floor(i / 5), c: i % 5 };
          ctx.formula = `dot = ${formatNum(total)}`;
          emit(ctx, {
            op: "dot",
            text: `Row ${Math.floor(i / 5) + 1}, column ${(i % 5) + 1}: ${formatNum(a[i])} × ${formatNum(b[i])}. Running dot product ${formatNum(total)}.`,
          });
        }
      } else {
        total = dot(a, b);
        ctx.formula = `dot = ${formatNum(total)}`;
        emit(ctx, { op: "dot", text: `Dot product is ${formatNum(total)}.` });
      }
      return { t: "number", v: total };
    }
    case "var_get": {
      const name = varName(block);
      if (!ctx.vars.has(name)) {
        if (name === "scores" || name === "probs" || name === "matches" || name === "weights") {
          return { t: "vector", v: [] };
        }
        return { t: "number", v: 0 };
      }
      return ctx.vars.get(name)!;
    }
    case "threshold": {
      ctx.formula = `threshold = ${formatNum(ctx.model.threshold)}`;
      return { t: "number", v: ctx.model.threshold };
    }
    case "weight": {
      const cell = currentCell(ctx);
      if (!cell) {
        throw new StudentError("weight is the weight on the pixel you are standing on. Put it inside for each pixel.");
      }
      const k = ctx.weightLoop?.k ?? ctx.classIndex ?? ctx.selectedClass;
      const value = ctx.model.weights[k][cell.r][cell.c];
      ctx.highlight = cell;
      return { t: "number", v: value };
    }
    case "weight_grid": {
      const k = ctx.weightLoop?.k ?? ctx.classIndex ?? ctx.focusClass ?? ctx.selectedClass;
      return {
        t: "matrix",
        v: ctx.model.weights[k].map((row) => row.slice()),
        classIndex: k,
      };
    }
    case "bias": {
      const k = ctx.classIndex ?? ctx.focusClass ?? ctx.selectedClass;
      return { t: "number", v: ctx.model.bias[k] ?? 0 };
    }
    case "neuron": {
      ctx.suppressPixelSweep = true;
      const weights = readSocket(block, "w", ctx);
      const bias = asNumber(readSocket(block, "b", ctx), "Bias");
      const input = asFlat(readSocket(block, "x", ctx), "The neuron's input");
      ctx.suppressPixelSweep = false;
      const flatW = asFlat(weights, "The neuron's weights");
      if (flatW.length !== input.length) {
        throw new StudentError(
          `The neuron got ${flatW.length} weights and ${input.length} inputs. On this grid both should be 25.`,
        );
      }
      let z = bias;
      if (input.length === 25) {
        for (let i = 0; i < 25; i += 1) {
          z += flatW[i] * input[i];
          ctx.highlight = { r: Math.floor(i / 5), c: i % 5 };
          ctx.formula = `z = ${formatNum(z)}`;
          emit(ctx, {
            op: "neuron",
            text: `Row ${Math.floor(i / 5) + 1}, column ${(i % 5) + 1}: pixel ${formatNum(input[i])} × weight ${formatNum(flatW[i])}. Running total ${formatNum(z)}.`,
          });
        }
      } else {
        z += dot(flatW, input);
      }
      ctx.formula = `z = ${formatNum(z)}`;
      emit(ctx, { op: "neuron-done", text: `Neuron output z = ${formatNum(z)}, including bias ${formatNum(bias)}.` });
      return { t: "number", v: z };
    }
    case "softmax": {
      const values = asVector(readSocket(block, "v", ctx), "softmax");
      if (values.length === 0) {
        throw new StudentError("softmax got an empty list. Inside for each class, change scores by the neuron.");
      }
      const probs = softmax(values);
      lightStep(ctx, "softmax");
      ctx.scores = values.slice();
      ctx.probs = probs.slice();
      ctx.formula = "softmax";
      const top = argmax(probs);
      const tied = tiedWords(probs);
      const text = tied.length
        ? `Softmax turned the scores into shares. ${tied.join(" and ")} are tied.`
        : probs.length === VOCAB.length
          ? `Softmax turned the scores into shares that add to 1. The biggest share is “${VOCAB[top]}”.`
          : `Softmax turned ${values.length} scores into shares that add to 1. The biggest share is class ${top}.`;
      emit(ctx, {
        op: "softmax",
        text,
      });
      return { t: "vector", v: probs };
    }
    case "pick_max": {
      const values = asVector(readSocket(block, "v", ctx), "pick max");
      if (values.length === 0) throw new StudentError("pick max got an empty list.");
      const index = argmax(values);
      ctx.formula = `pick max = ${index}`;
      emit(ctx, {
        op: "pick",
        text: `The biggest entry is index ${index} (${formatNum(values[index])}).`,
      });
      return { t: "class", v: index };
    }
    case "prediction": {
      const probs = currentProbs(ctx);
      const k = focusIndex(ctx);
      if (k == null) {
        throw new StudentError("prediction needs a labeled picture, or a class to aim at.");
      }
      return { t: "number", v: probs[k] ?? 0 };
    }
    case "target": {
      if (ctx.label == null) {
        throw new StudentError("This picture has no label, so there is no target.");
      }
      const k = focusIndex(ctx) ?? ctx.label;
      return { t: "number", v: k === ctx.label ? 1 : 0 };
    }
    case "error_of": {
      const predBlock = block.inputs.pred;
      const labBlock = block.inputs.lab;
      if (predBlock?.type === "prediction" && labBlock?.type === "label") {
        if (ctx.label == null) {
          throw new StudentError("Load a labeled digit before asking for the error.");
        }
        const probs = currentProbs(ctx);
        rememberError(ctx, probs);
        ctx.formula = `error = ${formatNum(ctx.error ?? 0)}`;
        return { t: "number", v: ctx.error ?? 0 };
      }
      const left = asNumber(readSocket(block, "pred", ctx), "prediction");
      const right = asNumber(readSocket(block, "lab", ctx), "label");
      return { t: "number", v: (left - right) ** 2 };
    }
    case "learning_rate":
      return { t: "number", v: ctx.model.learningRate };
    case "accuracy": {
      const data = asDataset(readSocket(block, "data", ctx));
      if (data.examples.length === 0) throw new StudentError(`${data.name} has no pictures.`);
      const score = accuracy(ctx.model, data.examples);
      ctx.formula = `accuracy = ${formatPct(score)}`;
      emit(ctx, {
        op: "accuracy",
        text: `Accuracy on ${data.name} is ${formatPct(score)} (${data.examples.length} pictures).`,
      });
      return { t: "number", v: score };
    }
    default:
      throw new StudentError(`No value for ${block.type}.`);
  }
}

function readSocket(block: BlockInstance, name: string, ctx: Ctx): Value {
  const child = block.inputs[name];
  if (child) return evalBlock(child, ctx);
  const spec = socketsOf(getDef(block.type)!).find((socket) => socket.name === name);
  const literal = block.literals[name] ?? "";
  if (spec?.literal === "number") {
    if (literal.trim() === "") throw new StudentError("A number slot is empty.");
    const value = Number(literal);
    if (!Number.isFinite(value)) throw new StudentError("That slot needs a number.");
    return { t: "number", v: value };
  }
  if (spec?.literal === "text") return { t: "text", v: literal };
  throw new StudentError("A slot is empty. Click the slot, then click a block that fits it.");
}

function readCell(block: BlockInstance, ctx: Ctx): { r: number; c: number; v: number } {
  const r = cellIndex(block.fields.row, "Row");
  const c = cellIndex(block.fields.col, "Column");
  return { r, c, v: ctx.pixels[r][c] };
}

function currentCell(ctx: Ctx): Cell | null {
  if (ctx.pixelLoop) return ctx.pixelLoop;
  if (ctx.weightLoop) return { r: ctx.weightLoop.r, c: ctx.weightLoop.c };
  return null;
}

function focusIndex(ctx: Ctx): number | null {
  if (ctx.weightLoop) return ctx.weightLoop.k;
  if (ctx.focusClass != null) return ctx.focusClass;
  if (ctx.classIndex != null) return ctx.classIndex;
  return ctx.label;
}

function currentProbs(ctx: Ctx): number[] {
  if (ctx.frozenProbs) return ctx.frozenProbs;
  const seen = forward(ctx.model, ctx.pixels);
  ctx.scores = seen.scores;
  ctx.probs = seen.probs;
  return seen.probs;
}

function rememberError(ctx: Ctx, probs: number[]): void {
  if (ctx.label == null) return;
  const value = crossEntropy(probs, ctx.label);
  ctx.error = value;
  ctx.chance = probs[ctx.label] ?? 0;
  ctx.probs = probs;
  if (ctx.initialError == null) ctx.initialError = value;
  ctx.errorHistory.push(value);
}

function downhill(ctx: Ctx): { note: string; formal: string } {
  if (ctx.error == null || ctx.initialError == null) return { note: "", formal: "" };
  if (ctx.error + 1e-9 < ctx.initialError) {
    return {
      note: "Less wrong. This downhill step is called gradient descent.",
      formal: "gradient descent",
    };
  }
  return { note: "", formal: "" };
}

function sharesOf(values: number[]): number[] {
  if (values.length !== VOCAB.length) return values;
  const total = values.reduce((sum, value) => sum + value, 0);
  if (total > 0.98 && total < 1.02) return values;
  return softmax(values);
}

function doneText(ctx: Ctx): string {
  const token = ctx.focus == null ? undefined : currentTokens(ctx).find((item) => item.at === ctx.focus);
  if (ctx.tieWords && ctx.tieWords.length >= 2) {
    const looked = token ? ` Still looking at “${token.word}”.` : "";
    return `Done. ${ctx.tieWords.join(" and ")} are tied.${looked}`;
  }
  if (ctx.forcedGuess) {
    const names = ctx.forcedGuess.tied.join(" and ");
    return `Done. ${names} were tied, so “${ctx.forcedGuess.word}” is a forced guess, not a winner.`;
  }
  if (token) {
    const looked = `Still looking at “${token.word}”.`;
    if (ctx.output) return `Done. Output: ${ctx.output}. ${looked}`;
    return `Done. ${looked}`;
  }
  const cell = ctx.highlight;
  const shown = ctx.shownText[ctx.shownText.length - 1];
  const cellValue = cell ? formatNum(ctx.pixels[cell.r][cell.c]) : "";
  if (shown && cell && shown === cellValue) {
    return `Done. ${shown} is the brightness at row ${cell.r + 1}, column ${cell.c + 1}.`;
  }
  if (ctx.output && cell) {
    return `Done. Output: ${ctx.output}. Last cell read: row ${cell.r + 1}, column ${cell.c + 1}.`;
  }
  if (ctx.output) return `Done. Output: ${ctx.output}.`;
  if (cell) return `Done. Last cell read: row ${cell.r + 1}, column ${cell.c + 1}.`;
  return "Done.";
}

function emit(ctx: Ctx, partial: Partial<Frame> & { op: string; text: string }): void {
  if (ctx.highlight) ctx.lastRead = ctx.highlight;
  if (ctx.focus != null) ctx.lastFocus = ctx.focus;
  const learned = downhill(ctx);
  ctx.frames.push({
    op: partial.op,
    text: partial.text,
    formula: partial.formula ?? ctx.formula,
    highlight: partial.highlight === undefined ? ctx.highlight : partial.highlight,
    pixels: ctx.pixels,
    output: ctx.output,
    shows: ctx.shownText.slice(),
    scores: ctx.scores ? ctx.scores.slice() : null,
    probs: ctx.probs ? ctx.probs.slice() : null,
    error: ctx.error,
    chance: ctx.chance,
    errorHistory: ctx.errorHistory.slice(),
    trainAcc: partial.trainAcc === undefined ? ctx.trainAcc : partial.trainAcc,
    testAcc: partial.testAcc === undefined ? ctx.testAcc : partial.testAcc,
    weights: partial.weights ?? null,
    bias: partial.bias ?? null,
    note: partial.note || learned.note,
    formal: partial.formal || learned.formal,
    tokens: currentTokens(ctx),
    tokenFocus: ctx.focus,
    points: VOCAB.map((word, id) => ({ word, id, x: ctx.points[id][0], y: ctx.points[id][1] })),
    ribbons: ctx.ribbons.map((ribbon) => ({ ...ribbon })),
    wordScores: ctx.wordScores ? ctx.wordScores.slice() : null,
    wordProbs: ctx.wordProbs ? ctx.wordProbs.slice() : null,
    projection: ctx.reveal && ctx.focus != null ? projectionLine(ctx) : null,
    tieWords: ctx.tieWords ? ctx.tieWords.slice() : null,
    forcedGuess: ctx.forcedGuess ? { tied: ctx.forcedGuess.tied.slice(), word: ctx.forcedGuess.word } : null,
    lesson: ctx.lesson
      ? {
          kind: ctx.lesson,
          lit: ctx.lit.slice(),
          dropped: ctx.dropped.map((item) => ({ ...item })),
          window: ctx.window,
          trained: ctx.trained,
        }
      : null,
  });
}

function snapWeights(model: Model): number[][][] {
  return model.weights.map((grid) => grid.map((row) => row.slice()));
}

function asNumber(value: Value, what: string): number {
  if (value.t === "number") return value.v;
  if (value.t === "class") return value.v;
  throw new StudentError(`${what} needs a number, and got ${value.t} instead.`);
}

function asBoolean(value: Value, what: string): boolean {
  if (value.t !== "boolean") {
    throw new StudentError(`${what} needs a true-or-false block, such as a > comparison.`);
  }
  return value.v;
}

function asVector(value: Value, what: string): number[] {
  if (value.t === "vector") return value.v;
  throw new StudentError(`${what} needs a list of numbers.`);
}

function asFlat(value: Value, what: string): number[] {
  if (value.t === "vector") return value.v;
  if (value.t === "matrix") return value.v.flat();
  throw new StudentError(`${what} needs a list of numbers or a weight grid.`);
}

function asDataset(value: Value): { name: string; examples: Example[] } {
  if (value.t !== "dataset") throw new StudentError("That slot needs a pile of pictures, such as data or the training set.");
  return { name: value.name, examples: value.examples };
}

function renderValue(value: Value): string {
  switch (value.t) {
    case "number":
      return formatNum(value.v);
    case "class":
      return String(value.v);
    case "text":
      return value.v;
    case "boolean":
      return value.v ? "true" : "false";
    case "vector":
      return value.v.map((item) => formatNum(item)).join(", ");
    case "matrix":
      return "weight grid";
    case "dataset":
      return value.name;
    case "token":
      return value.word;
    case "tokenlist":
      return value.items.map((item) => item.word).join(" ");
    default:
      return "";
  }
}

function varName(block: BlockInstance): string {
  const name = block.fields.name;
  const allowed = ["score", "scores", "probs", "tokens", "x", "context", "q", "matches", "weights", "h"];
  if (allowed.includes(name)) return name;
  return "score";
}

function cellIndex(raw: string, what: string): number {
  const value = Number(raw);
  if (!Number.isInteger(value) || value < 1 || value > 5) {
    throw new StudentError(`${what} has to be from 1 to 5.`);
  }
  return value - 1;
}

function classIndexField(raw: string): number {
  const value = Number(raw);
  if (!Number.isInteger(value) || value < 0 || value > 9) {
    throw new StudentError("Class has to be a digit from 0 to 9.");
  }
  return value;
}

function clampClass(value: number): number {
  if (!Number.isInteger(value) || value < 0 || value > 9) return 0;
  return value;
}

function readCount(raw: string | undefined, min: number, max: number, label: string): { n: number; note: string } {
  const parsed = Math.round(Number(raw));
  if (!Number.isFinite(parsed)) throw new StudentError(`${label} needs a whole number.`);
  if (parsed < min) return { n: min, note: `${label} was raised to ${min}.` };
  if (parsed > max) return { n: max, note: `${label} is capped at ${max} so the page stays responsive.` };
  return { n: parsed, note: "" };
}
