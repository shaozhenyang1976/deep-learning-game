/**
 * Levels 6–9 are playable. Level 9 does not train a real model.
 * It only shows scale, training versus guessing, a context window,
 * and a forced next-word guess.
 *
 * The digit game already has the pieces those levels reuse:
 *   vectors and matrices, dot products, a linear layer, softmax, and
 *   a train/test split. Later levels should add values, not a new engine.
 *
 *   Level 6  text → tokens → a row of an embedding table (a vector).
 *   Level 7  last-token vector → scores over the vocabulary → softmax,
 *            the same "layer then pick max" pattern as Level 3.
 *   Level 8  query, key, and value start as three vectors on each word.
 *            Attention weights are softmax over dot products. The mix
 *            is a weighted sum of values. `attend` wraps that loop.
 *            The left pane later shows Wq × embed for “the”.
 *
 * Wire a new block by adding a BlockDef, a branch in execBlock/evalBlock,
 * and a line in toPython. Keep the Attend category yellow.
 */

export type FutureLevel = {
  level: number;
  title: string;
  idea: string;
  blocks: string[];
};

export const FUTURE_LEVELS: FutureLevel[] = [];

export const FUTURE_BLOCK_TYPES: ReadonlySet<string> = new Set(
  FUTURE_LEVELS.flatMap((level) => level.blocks),
);

/** Value kinds produced by the language blocks. */
export type FutureValueKind = "token" | "tokenlist";
