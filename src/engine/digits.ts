import type { Example } from "./types";

/** Canned 5×5 digits. 1 is ink, 0 is empty. Row 0 is the top. */
export const CANON: number[][][] = [
  [
    [0, 1, 1, 1, 0],
    [1, 0, 0, 0, 1],
    [1, 0, 0, 0, 1],
    [1, 0, 0, 0, 1],
    [0, 1, 1, 1, 0],
  ],
  [
    [0, 0, 1, 0, 0],
    [0, 1, 1, 0, 0],
    [0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0],
    [0, 1, 1, 1, 0],
  ],
  [
    [0, 1, 1, 1, 0],
    [0, 0, 0, 0, 1],
    [0, 1, 1, 1, 0],
    [1, 0, 0, 0, 0],
    [1, 1, 1, 1, 1],
  ],
  [
    [1, 1, 1, 1, 0],
    [0, 0, 0, 0, 1],
    [0, 1, 1, 1, 0],
    [0, 0, 0, 0, 1],
    [1, 1, 1, 1, 0],
  ],
  [
    [1, 0, 0, 1, 0],
    [1, 0, 0, 1, 0],
    [1, 1, 1, 1, 1],
    [0, 0, 0, 1, 0],
    [0, 0, 0, 1, 0],
  ],
  [
    [1, 1, 1, 1, 1],
    [1, 0, 0, 0, 0],
    [1, 1, 1, 1, 0],
    [0, 0, 0, 0, 1],
    [1, 1, 1, 1, 0],
  ],
  [
    [0, 1, 1, 1, 0],
    [1, 0, 0, 0, 0],
    [1, 1, 1, 1, 0],
    [1, 0, 0, 0, 1],
    [0, 1, 1, 1, 0],
  ],
  [
    [1, 1, 1, 1, 1],
    [0, 0, 0, 0, 1],
    [0, 0, 0, 1, 0],
    [0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0],
  ],
  [
    [0, 1, 1, 1, 0],
    [1, 0, 0, 0, 1],
    [0, 1, 1, 1, 0],
    [1, 0, 0, 0, 1],
    [0, 1, 1, 1, 0],
  ],
  [
    [0, 1, 1, 1, 0],
    [1, 0, 0, 0, 1],
    [0, 1, 1, 1, 1],
    [0, 0, 0, 0, 1],
    [0, 1, 1, 1, 0],
  ],
];

/** A bare stem. Every lit pixel also appears in HATTED. */
export const PLAIN_STEM: number[][] = [
  [0, 0, 1, 0, 0],
  [0, 0, 1, 0, 0],
  [0, 0, 1, 0, 0],
  [0, 0, 1, 0, 0],
  [0, 0, 1, 0, 0],
];

/** The bare stem plus a top bar. Positive weights cannot rank the stem above this. */
export const HATTED: number[][] = [
  [1, 1, 1, 1, 1],
  [0, 0, 1, 0, 0],
  [0, 0, 1, 0, 0],
  [0, 0, 1, 0, 0],
  [0, 0, 1, 0, 0],
];

export function copyPixels(pixels: number[][]): number[][] {
  return pixels.map((row) => row.slice());
}

export function blankGrid(): number[][] {
  return Array.from({ length: 5 }, () => Array<number>(5).fill(0));
}

/** Shift ink. Returns null when any lit pixel would fall off the grid. */
export function shiftPixels(source: number[][], dr: number, dc: number): number[][] | null {
  const next = blankGrid();
  for (let r = 0; r < 5; r += 1) {
    for (let c = 0; c < 5; c += 1) {
      if (!source[r][c]) continue;
      const rr = r + dr;
      const cc = c + dc;
      if (rr < 0 || cc < 0 || rr > 4 || cc > 4) return null;
      next[rr][cc] = 1;
    }
  }
  return next;
}

/** Turn on the first empty cell, walking from (r, c). */
export function withSpeck(source: number[][], r: number, c: number): number[][] {
  const next = copyPixels(source);
  for (let k = 0; k < 25; k += 1) {
    const rr = (r + Math.floor(k / 5)) % 5;
    const cc = (c + (k % 5)) % 5;
    if (next[rr][cc] === 0) {
      next[rr][cc] = 1;
      return next;
    }
  }
  return next;
}

function example(id: string, name: string, pixels: number[][], label: number): Example {
  return { id, name, pixels: copyPixels(pixels), label };
}

/** Round-robin by digit so an 80% prefix still contains every digit. */
export function fullLibrary(): Example[] {
  const byLabel: Example[][] = Array.from({ length: 10 }, () => []);
  for (let digit = 0; digit < 10; digit += 1) {
    byLabel[digit].push(example(`canon-${digit}`, `digit ${digit}`, CANON[digit], digit));
    const right = shiftPixels(CANON[digit], 0, 1);
    if (right) {
      byLabel[digit].push(example(`right-${digit}`, `digit ${digit} shifted right`, right, digit));
    }
    const left = shiftPixels(CANON[digit], 0, -1);
    if (left) {
      byLabel[digit].push(example(`left-${digit}`, `digit ${digit} shifted left`, left, digit));
    }
    byLabel[digit].push(
      example(
        `speck-${digit}`,
        `digit ${digit} with a speck`,
        withSpeck(CANON[digit], digit % 5, (digit * 3) % 5),
        digit,
      ),
    );
  }
  const out: Example[] = [];
  const max = Math.max(...byLabel.map((group) => group.length));
  for (let i = 0; i < max; i += 1) {
    for (let digit = 0; digit < 10; digit += 1) {
      const item = byLabel[digit][i];
      if (item) out.push(item);
    }
  }
  return out;
}

export const TINY_TRAIN_IDS = ["canon-2", "canon-5", "canon-8"] as const;

export function tinyTrain(library = fullLibrary()): Example[] {
  return TINY_TRAIN_IDS.map((id) => {
    const found = library.find((item) => item.id === id);
    if (!found) throw new Error(`Missing sample ${id}`);
    return found;
  });
}

export function heldOutShelf(library = fullLibrary()): Example[] {
  const held = new Set<string>(TINY_TRAIN_IDS);
  return library.filter((item) => !held.has(item.id));
}

/**
 * Keep at least one example of each digit in train when the pile is large
 * enough, and always leave a non-empty test pile when any digit has two
 * or more pictures.
 */
export function splitExamples(
  examples: Example[],
  trainPercent: number,
): { train: Example[]; test: Example[] } {
  const pct = Math.min(90, Math.max(10, trainPercent));
  const byLabel = new Map<number, Example[]>();
  for (const item of examples) {
    const list = byLabel.get(item.label) ?? [];
    list.push(item);
    byLabel.set(item.label, list);
  }
  const train: Example[] = [];
  const test: Example[] = [];
  for (const list of byLabel.values()) {
    if (list.length === 1) {
      train.push(list[0]);
      continue;
    }
    const raw = Math.round((list.length * pct) / 100);
    const cut = Math.min(list.length - 1, Math.max(1, raw));
    train.push(...list.slice(0, cut));
    test.push(...list.slice(cut));
  }
  return { train, test };
}

export type SampleId = `digit-${number}` | "plain" | "hatted" | "blank";

export function samplePixels(id: SampleId): { pixels: number[][]; label: number | null; name: string } {
  if (id === "blank") return { pixels: blankGrid(), label: null, name: "blank grid" };
  if (id === "plain") return { pixels: copyPixels(PLAIN_STEM), label: 1, name: "plain 1" };
  if (id === "hatted") return { pixels: copyPixels(HATTED), label: null, name: "hatted stem" };
  const digit = Number(id.slice("digit-".length));
  return { pixels: copyPixels(CANON[digit]), label: digit, name: `digit ${digit}` };
}
