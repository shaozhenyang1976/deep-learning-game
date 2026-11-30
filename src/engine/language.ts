import { softmax } from "./math";

/** The only language data in this game. Positions in a sentence count from 1. Word ids count from 0. */
export const VOCAB = ["the", "cat", "sat", "on", "mat"] as const;
export type Word = (typeof VOCAB)[number];

export const LONG_SENTENCE = "the cat sat on the mat the mat sat";

export const SENTENCES = [
  "the cat sat",
  "the cat sat on the mat",
  "the mat sat on the cat",
  "the cat sat on the",
  "the mat sat on the",
  "the cat",
  LONG_SENTENCE,
] as const;

/** Words whose shares are close enough that the lesson is “it cannot tell”. */
export function tiedWords(probs: number[], margin = 0.08): string[] {
  if (probs.length !== VOCAB.length) return [];
  const top = Math.max(...probs);
  const words = probs
    .map((share, index) => ({ word: VOCAB[index], share }))
    .filter((item) => top - item.share <= margin && item.share >= 0.2);
  return words.length >= 2 ? words.map((item) => item.word) : [];
}

/** How often each word is followed by each other word in the three whole sentences. */
export const BIGRAM: number[][] = [
  [0, 2, 0, 0, 2],
  [0, 0, 2, 0, 0],
  [0, 0, 0, 2, 0],
  [2, 0, 0, 0, 0],
  [0, 0, 1, 0, 0],
];

export const DEFAULT_POINTS: number[][] = [
  [0, 1.5],
  [-1.6, -0.3],
  [0.2, -1.5],
  [1.6, 0.8],
  [1.5, -1.0],
];

/** Hand-set so the last "the" looks at sat, on, and the noun, not the other "the". */
export const QUERY: number[][] = [
  [1, 0],
  [0, 1],
  [0.2, 1],
  [0.4, 0.2],
  [0, 1],
];
export const KEY: number[][] = [
  [0, 1],
  [1, 0.1],
  [1.2, 0],
  [1, 0.05],
  [1, 0.1],
];
export const VALUE: number[][] = [
  [0, 0],
  [-0.4, -9],
  [0.2, 0.2],
  [0.2, 0.2],
  [9, -0.4],
];

/** Shown on Level 8 challenge 3. True for "the": Wq times its point equals its query. */
export const WQ: number[][] = [
  [0, 1 / 1.5],
  [0, 0],
];

export type Tok = { word: string; id: number; at: number };

export function wordId(word: string): number {
  const id = VOCAB.indexOf(word as Word);
  if (id < 0) throw new Error(`"${word}" is not in this tiny vocabulary.`);
  return id;
}

export function tokenize(text: string): Tok[] {
  const words = text
    .trim()
    .toLowerCase()
    .split(/\s+/)
    .filter(Boolean);
  return words.map((word, index) => ({ word, id: wordId(word), at: index + 1 }));
}

export function clonePoints(points: number[][] = DEFAULT_POINTS): number[][] {
  return points.map((row) => row.slice());
}

export function nextTokenScores(x: number, y: number, points: number[][]): number[] {
  const temp = 0.32;
  const logits = points.map((point) => -Math.hypot(x - point[0], y - point[1]) / temp);
  const near = softmax(logits);
  const scores = [0, 0, 0, 0, 0];
  for (let i = 0; i < VOCAB.length; i += 1) {
    for (let j = 0; j < VOCAB.length; j += 1) scores[j] += near[i] * BIGRAM[i][j];
  }
  const towardMat = Math.exp(-((x + 0.2) ** 2 + (y + 2.8) ** 2) / 0.45);
  const towardCat = Math.exp(-((x - 2.8) ** 2 + (y + 0.25) ** 2) / 0.45);
  scores[4] += 6 * towardMat;
  scores[1] += 6 * towardCat;
  return scores;
}

export function project(matrix: number[][], point: number[]): number[] {
  return matrix.map((row) => row[0] * point[0] + row[1] * point[1]);
}

export function queryOf(id: number): number[] {
  return QUERY[id].slice();
}
export function keyOf(id: number): number[] {
  return KEY[id].slice();
}
export function valueOf(id: number): number[] {
  return VALUE[id].slice();
}

export function dot2(a: number[], b: number[]): number {
  return a[0] * b[0] + a[1] * b[1];
}

export type Ribbon = { from: number; to: number; weight: number };

export function attend(tokens: Tok[], focusAt: number): { vector: number[]; ribbons: Ribbon[]; weights: number[] } {
  const focus = tokens.find((token) => token.at === focusAt) ?? tokens[tokens.length - 1];
  const earlier = tokens.filter((token) => token.at < focus.at);
  const q = queryOf(focus.id);
  const matches = earlier.map((token) => dot2(q, keyOf(token.id)));
  const weights = matches.length ? softmax(matches) : [];
  const vector = [0, 0];
  earlier.forEach((token, index) => {
    const value = valueOf(token.id);
    vector[0] += weights[index] * value[0];
    vector[1] += weights[index] * value[1];
  });
  const ribbons = earlier.map((token, index) => ({
    from: token.at,
    to: focus.at,
    weight: weights[index],
  }));
  return { vector, ribbons, weights };
}
