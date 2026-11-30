export const GRID = 5;
export const CLASSES = 10;

export type ValueKind =
  | "number"
  | "vector"
  | "matrix"
  | "boolean"
  | "text"
  | "class"
  | "dataset"
  | "token"
  | "tokenlist";

export type CategoryId = "look" | "math" | "control" | "decide" | "learn" | "attend";

export type Example = {
  id: string;
  name: string;
  pixels: number[][];
  label: number;
};

export type Value =
  | { t: "number"; v: number }
  | { t: "vector"; v: number[] }
  | { t: "matrix"; v: number[][]; classIndex: number | null }
  | { t: "boolean"; v: boolean }
  | { t: "text"; v: string }
  | { t: "class"; v: number }
  | { t: "dataset"; name: string; examples: Example[] }
  | { t: "token"; word: string; id: number; at: number }
  | { t: "tokenlist"; items: { word: string; id: number; at: number }[] };

export type BlockInstance = {
  id: string;
  type: string;
  fields: Record<string, string>;
  literals: Record<string, string>;
  inputs: Record<string, BlockInstance | null>;
  inner?: BlockInstance[];
  elseInner?: BlockInstance[];
};

export type Model = {
  weights: number[][][];
  bias: number[];
  threshold: number;
  learningRate: number;
};

export type Frame = {
  op: string;
  text: string;
  formula: string;
  highlight: { r: number; c: number } | null;
  pixels: number[][];
  output: string | null;
  shows: string[];
  scores: number[] | null;
  probs: number[] | null;
  error: number | null;
  chance: number | null;
  errorHistory: number[];
  trainAcc: number | null;
  testAcc: number | null;
  weights: number[][][] | null;
  bias: number[] | null;
  note: string;
  formal: string;
  tokens?: { word: string; id: number; at: number }[] | null;
  tokenFocus?: number | null;
  points?: { word: string; id: number; x: number; y: number }[] | null;
  ribbons?: { from: number; to: number; weight: number }[] | null;
  wordScores?: number[] | null;
  wordProbs?: number[] | null;
  projection?: string | null;
  tieWords?: string[] | null;
  forcedGuess?: { tied: string[]; word: string } | null;
  lesson?: {
    kind: "scale" | "train" | "window" | "guess";
    lit: string[];
    dropped: { word: string; id: number; at: number }[];
    window: number | null;
    trained?: { before: number; after: number } | null;
  } | null;
};

export type RunResult = {
  frames: Frame[];
  output: string | null;
  shows: number[];
  shownText: string[];
  error: string | null;
  model: Model;
  trainAcc: number | null;
  testAcc: number | null;
  errorHistory: number[];
  finalError: number | null;
  finalChance: number | null;
};
