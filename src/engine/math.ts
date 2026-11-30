import { CLASSES, GRID, type Example, type Model } from "./types";

export function formatNum(n: number): string {
  if (!Number.isFinite(n)) return "0";
  const rounded = Math.round(n * 1000) / 1000;
  return String(rounded);
}

export function formatPct(p: number): string {
  if (!Number.isFinite(p)) return "0%";
  return `${Math.round(p * 100)}%`;
}

export function flattenGrid(grid: number[][]): number[] {
  const out: number[] = [];
  for (const row of grid) for (const value of row) out.push(value);
  return out;
}

export function sum(values: number[]): number {
  let total = 0;
  for (const value of values) total += value;
  return total;
}

export function dot(left: number[], right: number[]): number {
  if (left.length !== right.length) {
    throw new Error(`Dot product lengths differ (${left.length} and ${right.length}).`);
  }
  let total = 0;
  for (let i = 0; i < left.length; i += 1) total += left[i] * right[i];
  return total;
}

export function softmax(scores: number[]): number[] {
  if (scores.length === 0) return [];
  let peak = scores[0];
  for (const score of scores) if (score > peak) peak = score;
  const lifted = scores.map((score) => Math.exp(score - peak));
  const denom = sum(lifted);
  if (denom === 0) return scores.map(() => 1 / scores.length);
  return lifted.map((value) => value / denom);
}

export function crossEntropy(probs: number[], label: number): number {
  const p = Math.min(1 - 1e-12, Math.max(1e-12, probs[label] ?? 1e-12));
  return -Math.log(p);
}

export function argmax(values: number[]): number {
  let best = 0;
  for (let i = 1; i < values.length; i += 1) {
    if (values[i] > values[best]) best = i;
  }
  return best;
}

export function zeroModel(): Model {
  return {
    weights: Array.from({ length: CLASSES }, () =>
      Array.from({ length: GRID }, () => Array<number>(GRID).fill(0)),
    ),
    bias: Array<number>(CLASSES).fill(0),
    threshold: 3,
    learningRate: 1,
  };
}

export function cloneModel(model: Model): Model {
  return {
    weights: model.weights.map((grid) => grid.map((row) => row.slice())),
    bias: model.bias.slice(),
    threshold: model.threshold,
    learningRate: model.learningRate,
  };
}

export function prototypeModel(digits: number[][][]): Model {
  const model = zeroModel();
  for (let k = 0; k < CLASSES; k += 1) {
    for (let r = 0; r < GRID; r += 1) {
      for (let c = 0; c < GRID; c += 1) {
        model.weights[k][r][c] = digits[k][r][c] ? 1.2 : -0.45;
      }
    }
    model.bias[k] = -1;
  }
  return model;
}

export type Forward = { scores: number[]; probs: number[] };

export function forward(model: Model, pixels: number[][]): Forward {
  const scores: number[] = [];
  for (let k = 0; k < model.weights.length; k += 1) {
    let z = model.bias[k] ?? 0;
    const grid = model.weights[k];
    for (let r = 0; r < GRID; r += 1) {
      for (let c = 0; c < GRID; c += 1) {
        z += grid[r][c] * pixels[r][c];
      }
    }
    scores.push(z);
  }
  return { scores, probs: softmax(scores) };
}

export function predict(model: Model, pixels: number[][]): number {
  return argmax(forward(model, pixels).probs);
}

export function accuracy(model: Model, examples: Example[]): number {
  if (examples.length === 0) return 0;
  let correct = 0;
  for (const example of examples) {
    if (predict(model, example.pixels) === example.label) correct += 1;
  }
  return correct / examples.length;
}

export function meanCrossEntropy(model: Model, examples: Example[]): number {
  if (examples.length === 0) return 0;
  let total = 0;
  for (const example of examples) {
    total += crossEntropy(forward(model, example.pixels).probs, example.label);
  }
  return total / examples.length;
}

/** One gradient step on a single labeled picture. Mutates the model. */
export function applyDelta(model: Model, pixels: number[][], label: number, lr: number): Forward {
  const before = forward(model, pixels);
  for (let k = 0; k < model.weights.length; k += 1) {
    const target = k === label ? 1 : 0;
    const delta = target - before.probs[k];
    for (let r = 0; r < GRID; r += 1) {
      for (let c = 0; c < GRID; c += 1) {
        model.weights[k][r][c] += lr * pixels[r][c] * delta;
      }
    }
    model.bias[k] += lr * delta;
  }
  return before;
}

export function hasNegativeWeight(model: Model, classIndex = 0): boolean {
  return model.weights[classIndex].some((row) => row.some((weight) => weight < -1e-6));
}

export function zeroWeights(model: Model): Model {
  const next = cloneModel(model);
  for (const grid of next.weights) {
    for (const row of grid) row.fill(0);
  }
  return next;
}
