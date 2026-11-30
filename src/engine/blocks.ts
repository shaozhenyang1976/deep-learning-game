import type { CategoryId, ValueKind } from "./types";

export type Shape = "stack" | "reporter" | "boolean" | "c" | "celse";

export type FieldDef =
  | { kind: "select"; options: string[]; def: string }
  | { kind: "number"; def: string; min: number; max: number; step: number }
  | { kind: "text"; def: string };

export type SocketDef = {
  name: string;
  accept: ValueKind[];
  literal?: "number" | "text";
  def?: string;
  /** Select this socket as soon as the block is placed, if it is still empty. */
  grab?: boolean;
};

export type Part =
  | { kind: "text"; text: string }
  | { kind: "field"; name: string; field: FieldDef }
  | { kind: "socket"; socket: SocketDef };

export type BlockDef = {
  type: string;
  category: CategoryId;
  shape: Shape;
  parts: Part[];
  produces?: ValueKind;
  /** Sockets this reporter may enter, when that is wider than `produces`. */
  fits?: ValueKind[];
  blurb: string;
};

export const CATEGORIES: { id: CategoryId; label: string; color: string; about: string }[] = [
  { id: "look", label: "Look", color: "#4C97FF", about: "Read the picture" },
  { id: "math", label: "Math", color: "#59C059", about: "Combine numbers" },
  { id: "control", label: "Control", color: "#6d7585", about: "Repeat, choose, remember" },
  { id: "decide", label: "Decide", color: "#ff8c1a", about: "Turn numbers into an answer" },
  { id: "learn", label: "Learn", color: "#8e4dcf", about: "Make the weights less wrong" },
  { id: "attend", label: "Attend", color: "#e0b000", about: "Look at the earlier words that matter" },
];

const ROW: FieldDef = { kind: "select", options: ["1", "2", "3", "4", "5"], def: "1" };
const COL: FieldDef = { kind: "select", options: ["1", "2", "3", "4", "5"], def: "1" };
const CLASS_FIELD: FieldDef = {
  kind: "select",
  options: ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
  def: "1",
};
const VAR_FIELD: FieldDef = {
  kind: "select",
  options: ["score", "scores", "probs", "tokens", "x", "context", "q", "matches", "weights", "h"],
  def: "score",
};

export function variableOptions(level: number): string[] {
  const names = ["score", "scores", "probs"];
  if (level >= 6) names.push("tokens", "x");
  if (level >= 7) names.push("context");
  if (level >= 8) names.push("q", "matches", "weights", "h");
  return names;
}

function text(value: string): Part {
  return { kind: "text", text: value };
}

function field(name: string, spec: FieldDef): Part {
  return { kind: "field", name, field: spec };
}

function socket(spec: SocketDef): Part {
  return { kind: "socket", socket: spec };
}

function numSocket(name: string, def = "0", grab = false): Part {
  return socket({ name, accept: ["number"], literal: "number", def, grab });
}

const BLOCK_LIST: BlockDef[] = [
  {
    type: "pixel_at",
    category: "look",
    shape: "reporter",
    produces: "number",
    blurb: "Brightness of one cell. 0 is empty, 1 is ink.",
    parts: [text("pixel at row"), field("row", ROW), text("col"), field("col", COL)],
  },
  {
    type: "all_pixels",
    category: "look",
    shape: "reporter",
    produces: "vector",
    blurb: "All 25 brightness numbers, row by row.",
    parts: [text("all pixels")],
  },
  {
    type: "this_pixel",
    category: "look",
    shape: "reporter",
    produces: "number",
    blurb: "The cell the loop is standing on.",
    parts: [text("this pixel")],
  },
  {
    type: "row",
    category: "look",
    shape: "reporter",
    produces: "number",
    blurb: "Current row, counting from 1.",
    parts: [text("row")],
  },
  {
    type: "col",
    category: "look",
    shape: "reporter",
    produces: "number",
    blurb: "Current column, counting from 1.",
    parts: [text("col")],
  },
  {
    type: "label",
    category: "look",
    shape: "reporter",
    produces: "number",
    blurb: "The digit this picture is supposed to be.",
    parts: [text("label")],
  },
  {
    type: "data",
    category: "look",
    shape: "reporter",
    produces: "dataset",
    blurb: "The whole shelf of labeled digits.",
    parts: [text("data")],
  },
  {
    type: "training_set",
    category: "look",
    shape: "reporter",
    produces: "dataset",
    blurb: "Pictures the model is allowed to learn from.",
    parts: [text("training set")],
  },
  {
    type: "test_set",
    category: "look",
    shape: "reporter",
    produces: "dataset",
    blurb: "Pictures held back from learning.",
    parts: [text("test set")],
  },
  {
    type: "sum_of",
    category: "math",
    shape: "reporter",
    produces: "number",
    blurb: "Add every number in a list.",
    parts: [
      text("sum of"),
      socket({ name: "v", accept: ["vector", "matrix"], grab: true }),
    ],
  },
  {
    type: "mul",
    category: "math",
    shape: "reporter",
    produces: "number",
    blurb: "Multiply two numbers.",
    parts: [numSocket("a", "1", true), text("×"), numSocket("b", "1", true)],
  },
  {
    type: "sub",
    category: "math",
    shape: "reporter",
    produces: "number",
    blurb: "Subtract the second number from the first.",
    parts: [numSocket("a", "0", true), text("−"), numSocket("b", "0", true)],
  },
  {
    type: "gt",
    category: "math",
    shape: "boolean",
    produces: "boolean",
    blurb: "True when the left number is greater.",
    parts: [numSocket("a", "0", true), text(">"), numSocket("b", "0", true)],
  },
  {
    type: "dot",
    category: "math",
    shape: "reporter",
    produces: "number",
    blurb: "Line up two lists and add the products.",
    parts: [
      text("dot product of"),
      socket({ name: "a", accept: ["vector", "matrix"], grab: true }),
      text("and"),
      socket({ name: "b", accept: ["vector", "matrix"], grab: true }),
    ],
  },
  {
    type: "add_pixel",
    category: "math",
    shape: "stack",
    blurb: "Add one cell into score. The weight is locked at 1.",
    parts: [
      text("add pixel at row"),
      field("row", { ...ROW, def: "1" }),
      text("col"),
      field("col", { ...COL, def: "3" }),
      text("to score"),
    ],
  },
  {
    type: "for_each_pixel",
    category: "control",
    shape: "c",
    blurb: "Visit every cell. Inside: this pixel, row, and col.",
    parts: [text("for each pixel")],
  },
  {
    type: "for_each_class",
    category: "control",
    shape: "c",
    blurb: "Run the inside once per digit, 0 through 9.",
    parts: [text("for each class")],
  },
  {
    type: "for_each_weight",
    category: "control",
    shape: "c",
    blurb: "Visit every cell of a weight grid.",
    parts: [
      text("for each weight in"),
      socket({ name: "grid", accept: ["matrix"], grab: true }),
    ],
  },
  {
    type: "for_each_example",
    category: "control",
    shape: "c",
    blurb: "Run the inside once per picture in a pile.",
    parts: [
      text("for each example in"),
      socket({ name: "data", accept: ["dataset"], grab: true }),
    ],
  },
  {
    type: "repeat_n",
    category: "control",
    shape: "c",
    blurb: "Run the inside a fixed number of times.",
    parts: [
      text("repeat"),
      field("n", { kind: "number", def: "20", min: 1, max: 40, step: 1 }),
      text("times"),
    ],
  },
  {
    type: "if_else",
    category: "control",
    shape: "celse",
    blurb: "Run one branch or the other.",
    parts: [
      text("if"),
      socket({ name: "cond", accept: ["boolean"], grab: true }),
      text("then"),
    ],
  },
  {
    type: "set_var",
    category: "control",
    shape: "stack",
    blurb: "Store a number or a list under a name.",
    parts: [
      text("set"),
      field("name", VAR_FIELD),
      text("to"),
      socket({
        name: "value",
        accept: ["number", "vector", "text", "class", "token", "tokenlist"],
        literal: "number",
        def: "0",
      }),
    ],
  },
  {
    type: "change_var",
    category: "control",
    shape: "stack",
    blurb: "Add a number. If the name is scores or matches, append a new entry instead.",
    parts: [
      text("change"),
      field("name", { ...VAR_FIELD, def: "score" }),
      text("by"),
      numSocket("n", "1", true),
    ],
  },
  {
    type: "var_get",
    category: "control",
    shape: "reporter",
    produces: "number",
    fits: ["number", "vector", "text", "class", "token", "tokenlist"],
    blurb: "The current value stored under that name.",
    parts: [field("name", VAR_FIELD)],
  },
  {
    type: "show",
    category: "decide",
    shape: "stack",
    blurb: "Print a value on the left.",
    parts: [
      text("show"),
      socket({
        name: "value",
        accept: ["number", "vector", "text", "class", "token", "tokenlist"],
        literal: "number",
        def: "",
        grab: true,
      }),
    ],
  },
  {
    type: "output",
    category: "decide",
    shape: "stack",
    blurb: "The model's answer for this picture.",
    parts: [
      text("output"),
      socket({
        name: "value",
        accept: ["text", "number", "class", "token"],
        literal: "text",
        def: "1",
      }),
    ],
  },
  {
    type: "threshold",
    category: "decide",
    shape: "reporter",
    produces: "number",
    blurb: "The cutoff the left-hand knob is set to.",
    parts: [text("threshold")],
  },
  {
    type: "weight",
    category: "decide",
    shape: "reporter",
    produces: "number",
    blurb: "Weight on the cell the loop is standing on.",
    parts: [text("weight")],
  },
  {
    type: "weight_grid",
    category: "decide",
    shape: "reporter",
    produces: "matrix",
    blurb: "The 5×5 weights for the current digit class.",
    parts: [text("weight grid")],
  },
  {
    type: "bias",
    category: "decide",
    shape: "reporter",
    produces: "number",
    blurb: "A number added after the weighted sum.",
    parts: [text("bias")],
  },
  {
    type: "neuron",
    category: "decide",
    shape: "reporter",
    produces: "number",
    blurb: "Weighted sum plus bias. One detector.",
    parts: [
      text("neuron"),
      socket({ name: "w", accept: ["matrix"], grab: true }),
      socket({ name: "b", accept: ["number"], grab: true }),
      text("on"),
      socket({ name: "x", accept: ["vector"], grab: true }),
    ],
  },
  {
    type: "softmax",
    category: "decide",
    shape: "reporter",
    produces: "vector",
    blurb: "Turn scores into shares that add up to 1.",
    parts: [
      text("softmax of"),
      socket({ name: "v", accept: ["vector"], grab: true }),
    ],
  },
  {
    type: "pick_max",
    category: "decide",
    shape: "reporter",
    produces: "class",
    blurb: "Index of the biggest number. Ties keep the smaller index.",
    parts: [
      text("pick max of"),
      socket({ name: "v", accept: ["vector"], grab: true }),
    ],
  },
  {
    type: "show_compare",
    category: "decide",
    shape: "stack",
    blurb: "Measure both piles and draw the two bars.",
    parts: [text("show train vs test")],
  },
  {
    type: "prediction",
    category: "learn",
    shape: "reporter",
    produces: "number",
    blurb: "The chance the model gives the class you are nudging.",
    parts: [text("prediction")],
  },
  {
    type: "target",
    category: "learn",
    shape: "reporter",
    produces: "number",
    blurb: "1 for the correct class, 0 for every other class.",
    parts: [text("target")],
  },
  {
    type: "error_of",
    category: "learn",
    shape: "reporter",
    produces: "number",
    blurb: "How wrong the probabilities are. Smaller means less wrong.",
    parts: [
      text("error of"),
      socket({ name: "pred", accept: ["number"], grab: true }),
      text("vs"),
      socket({ name: "lab", accept: ["number"] }),
    ],
  },
  {
    type: "learning_rate",
    category: "learn",
    shape: "reporter",
    produces: "number",
    blurb: "The step size. The left-hand knob changes it.",
    parts: [text("learning rate")],
  },
  {
    type: "nudge_at",
    category: "learn",
    shape: "stack",
    blurb: "Add a number to one weight.",
    parts: [
      text("nudge weight at row"),
      field("row", { ...ROW, def: "3" }),
      text("col"),
      field("col", { ...COL, def: "3" }),
      text("of class"),
      field("class", CLASS_FIELD),
      text("by"),
      numSocket("n", "0", true),
    ],
  },
  {
    type: "nudge_by",
    category: "learn",
    shape: "stack",
    blurb: "Add a number to the weight the loop is standing on.",
    parts: [text("nudge weight by"), numSocket("n", "0", true)],
  },
  {
    type: "improve",
    category: "learn",
    shape: "stack",
    blurb: "Repeat the nudge rule on this labeled picture.",
    parts: [
      text("improve model for"),
      field("n", { kind: "number", def: "20", min: 1, max: 40, step: 1 }),
      text("steps"),
    ],
  },
  {
    type: "split",
    category: "learn",
    shape: "stack",
    blurb: "Cut a pile into training and test.",
    parts: [
      text("split"),
      socket({ name: "data", accept: ["dataset"], grab: true }),
      text("into train"),
      field("pct", { kind: "number", def: "80", min: 10, max: 90, step: 5 }),
      text("%"),
    ],
  },
  {
    type: "accuracy",
    category: "learn",
    shape: "reporter",
    produces: "number",
    blurb: "Fraction of pictures whose top guess matches the label.",
    parts: [
      text("accuracy on"),
      socket({ name: "data", accept: ["dataset"], grab: true }),
    ],
  },
  {
    type: "train_epochs",
    category: "learn",
    shape: "stack",
    blurb: "Improve on the training pile only. The test pile stays shut.",
    parts: [
      text("train for"),
      field("n", { kind: "number", def: "12", min: 1, max: 30, step: 1 }),
      text("epochs"),
    ],
  },
  {
    type: "split_tokens",
    category: "look",
    shape: "reporter",
    produces: "tokenlist",
    blurb: "Cut the highlighted sentence into word chips. Type a sentence here only when you want a different one.",
    parts: [
      text("split"),
      socket({ name: "text", accept: ["text"], literal: "text", def: "" }),
      text("into tokens"),
    ],
  },
  {
    type: "token_at",
    category: "look",
    shape: "reporter",
    produces: "token",
    blurb: "The word at a position, counting from 1.",
    parts: [text("token at"), field("i", { kind: "number", def: "2", min: 1, max: 16, step: 1 })],
  },
  {
    type: "last_token",
    category: "look",
    shape: "reporter",
    produces: "token",
    blurb: "The last word in a list.",
    parts: [
      text("last token of"),
      socket({ name: "tokens", accept: ["tokenlist"], grab: true }),
    ],
  },
  {
    type: "id_of",
    category: "look",
    shape: "reporter",
    produces: "number",
    blurb: "Where this word sits in the vocabulary. the is 0.",
    parts: [text("id of"), socket({ name: "token", accept: ["token"], grab: true })],
  },
  {
    type: "vocabulary",
    category: "look",
    shape: "reporter",
    produces: "tokenlist",
    blurb: "Only the, cat, sat, on, and mat.",
    parts: [text("vocabulary")],
  },
  {
    type: "embedding_table",
    category: "look",
    shape: "reporter",
    produces: "matrix",
    blurb: "One row per word. Each row is a point on the map.",
    parts: [text("embedding table")],
  },
  {
    type: "row_of",
    category: "math",
    shape: "reporter",
    produces: "vector",
    blurb: "One row of a table. Row 0 is the first word.",
    parts: [
      text("row"),
      numSocket("n", "0", true),
      text("of"),
      socket({ name: "matrix", accept: ["matrix"], grab: true }),
    ],
  },
  {
    type: "embed",
    category: "look",
    shape: "reporter",
    produces: "vector",
    blurb: "The point for this word. Same word, same point.",
    parts: [text("embed"), socket({ name: "token", accept: ["token"], grab: true })],
  },
  {
    type: "add_vectors",
    category: "math",
    shape: "reporter",
    produces: "vector",
    blurb: "Add two lists of numbers, place by place.",
    parts: [
      text("add"),
      socket({ name: "a", accept: ["vector"], grab: true }),
      text("and"),
      socket({ name: "b", accept: ["vector"], grab: true }),
    ],
  },
  {
    type: "this_token",
    category: "look",
    shape: "reporter",
    produces: "token",
    blurb: "The word the loop is standing on.",
    parts: [text("this token")],
  },
  {
    type: "scores_for_next",
    category: "decide",
    shape: "reporter",
    produces: "vector",
    blurb: "One score for each word that could come next.",
    parts: [
      text("scores for next token from"),
      socket({ name: "v", accept: ["vector"], grab: true }),
    ],
  },
  {
    type: "pick_next",
    category: "decide",
    shape: "reporter",
    produces: "token",
    blurb: "The word with the highest share.",
    parts: [
      text("pick next token from"),
      socket({ name: "v", accept: ["vector"], grab: true }),
    ],
  },
  {
    type: "sample_next",
    category: "decide",
    shape: "reporter",
    produces: "token",
    blurb: "Draw a next word using the shares as chances. Each run can land on a different word.",
    parts: [
      text("sample next token from"),
      socket({ name: "v", accept: ["vector"], grab: true }),
    ],
  },
  {
    type: "append_token",
    category: "decide",
    shape: "stack",
    blurb: "Stick a word onto the end of the sentence.",
    parts: [
      text("append"),
      socket({ name: "token", accept: ["token"], grab: true }),
      text("to"),
      field("name", { kind: "select", options: ["context", "tokens"], def: "context" }),
    ],
  },
  {
    type: "generate",
    category: "decide",
    shape: "stack",
    blurb: "Guess the next word, append it, and repeat.",
    parts: [
      text("generate"),
      field("n", { kind: "number", def: "4", min: 1, max: 8, step: 1 }),
      text("tokens"),
    ],
  },
  {
    type: "query_of",
    category: "attend",
    shape: "reporter",
    produces: "vector",
    blurb: "What this word is looking for.",
    parts: [text("query of"), socket({ name: "token", accept: ["token"], grab: true })],
  },
  {
    type: "key_of",
    category: "attend",
    shape: "reporter",
    produces: "vector",
    blurb: "What this word has to offer a match.",
    parts: [text("key of"), socket({ name: "token", accept: ["token"], grab: true })],
  },
  {
    type: "value_of",
    category: "attend",
    shape: "reporter",
    produces: "vector",
    blurb: "What this word passes along if it is chosen.",
    parts: [text("value of"), socket({ name: "token", accept: ["token"], grab: true })],
  },
  {
    type: "match",
    category: "attend",
    shape: "reporter",
    produces: "number",
    blurb: "How well a query lines up with a key.",
    parts: [
      text("match"),
      socket({ name: "q", accept: ["vector"], grab: true }),
      text("with"),
      socket({ name: "k", accept: ["vector"], grab: true }),
    ],
  },
  {
    type: "attention_weights",
    category: "attend",
    shape: "reporter",
    produces: "vector",
    blurb: "Turn match scores into shares that add to 1.",
    parts: [
      text("attention weights of"),
      socket({ name: "q", accept: ["vector"], grab: true }),
      text("over"),
      socket({ name: "keys", accept: ["vector"], grab: true }),
    ],
  },
  {
    type: "weighted_sum",
    category: "math",
    shape: "reporter",
    produces: "vector",
    blurb: "Mix the values of earlier words by the attention shares.",
    parts: [
      text("weighted sum of values by"),
      socket({ name: "weights", accept: ["vector"], grab: true }),
    ],
  },
  {
    type: "for_each_earlier",
    category: "control",
    shape: "c",
    blurb: "Visit each word that comes before the last one.",
    parts: [text("for each earlier token")],
  },
  {
    type: "attend",
    category: "attend",
    shape: "reporter",
    produces: "vector",
    blurb: "Look, match, and mix in one block.",
    parts: [
      text("attend to"),
      socket({ name: "context", accept: ["tokenlist"], grab: true }),
      text("for"),
      socket({ name: "token", accept: ["token"], grab: true }),
    ],
  },
];

const PREFILL: Record<string, Record<string, string>> = {
  error_of: { pred: "prediction", lab: "label" },
  for_each_weight: { grid: "weight_grid" },
  split: { data: "data" },
};

export const BLOCKS: Record<string, BlockDef> = Object.fromEntries(
  BLOCK_LIST.map((def) => [def.type, def]),
);

export function getDef(type: string): BlockDef | undefined {
  return BLOCKS[type];
}

export function blockList(): BlockDef[] {
  return BLOCK_LIST;
}

export function prefillFor(type: string): Record<string, string> | undefined {
  return PREFILL[type];
}

export function socketsOf(def: BlockDef): SocketDef[] {
  return def.parts.flatMap((part) => (part.kind === "socket" ? [part.socket] : []));
}

export function fieldsOf(def: BlockDef): { name: string; field: FieldDef }[] {
  return def.parts.flatMap((part) => (part.kind === "field" ? [{ name: part.name, field: part.field }] : []));
}

export function canPlug(childType: string, accept: ValueKind[]): boolean {
  const def = getDef(childType);
  if (!def) return false;
  const kinds = def.fits ?? (def.produces ? [def.produces] : []);
  return kinds.some((kind) => accept.includes(kind));
}

export function categoryColor(id: CategoryId): string {
  return CATEGORIES.find((category) => category.id === id)?.color ?? "#888";
}

export function blockTitle(type: string): string {
  const def = getDef(type);
  if (!def) return type;
  return def.parts
    .flatMap((part) => {
      if (part.kind === "text") return [part.text];
      if (part.kind === "field") return [part.field.def];
      return [];
    })
    .join(" ")
    .replace(/\s+/g, " ")
    .trim();
}
