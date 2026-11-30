import { describe, expect, it } from "vitest";
import { toPython } from "./codegen";
import { evaluateChallenge } from "./challenges";
import { CANON, HATTED, PLAIN_STEM } from "./digits";
import { FUTURE_BLOCK_TYPES, FUTURE_LEVELS } from "./future";
import { runProgram } from "./interpret";
import {
  applyDelta,
  crossEntropy,
  dot,
  flattenGrid,
  forward,
  prototypeModel,
  softmax,
  sum,
  zeroModel,
} from "./math";
import { blk } from "./tree";
import type { BlockInstance, Model } from "./types";

function run(script: BlockInstance[], pixels: number[][], label: number | null = null, model: Model = zeroModel()) {
  return runProgram(script, {
    pixels,
    label,
    model,
    selectedClass: 0,
    library: [],
    train: null,
    test: null,
  });
}

function scoreToZero(): BlockInstance {
  return blk("set_var", { fields: { name: "score" }, literals: { value: "0" }, inputs: { value: null } });
}

function showScore(): BlockInstance {
  return blk("show", { inputs: { value: blk("var_get", { fields: { name: "score" } }) } });
}

function decision(body: BlockInstance[]): BlockInstance[] {
  return [
    ...body,
    blk("if_else", {
      inputs: {
        cond: blk("gt", {
          inputs: {
            a: blk("var_get", { fields: { name: "score" } }),
            b: blk("threshold"),
          },
        }),
      },
      inner: [blk("output", { literals: { value: "1" }, inputs: { value: null } })],
      elseInner: [blk("output", { literals: { value: "not 1" }, inputs: { value: null } })],
    }),
  ];
}

function stemAdds(): BlockInstance[] {
  return [1, 2, 3, 4, 5].map((row) => blk("add_pixel", { fields: { row: String(row), col: "3" } }));
}

function stemWeights(): Model {
  const model = zeroModel();
  for (let row = 0; row < 5; row += 1) model.weights[0][row][2] = 1;
  return model;
}

function product(pixel: BlockInstance): BlockInstance {
  return blk("mul", {
    inputs: {
      a: blk("learning_rate"),
      b: blk("mul", {
        inputs: {
          a: pixel,
          b: blk("sub", { inputs: { a: blk("target"), b: blk("prediction") } }),
        },
      }),
    },
  });
}

describe("core math", () => {
  it("adds a vector and dots two equal lists", () => {
    expect(sum([1, 0, 1, 1])).toBe(3);
    expect(dot([1, 2, 3], [4, 5, 6])).toBe(32);
    expect(() => dot([1], [1, 2])).toThrow(/length/i);
  });

  it("softmax is positive and sums to 1, keeping the largest score on top", () => {
    const probs = softmax([1, 3, 2]);
    expect(sum(probs)).toBeCloseTo(1);
    expect(probs[1]).toBeGreaterThan(probs[2]);
    expect(probs[2]).toBeGreaterThan(probs[0]);
    expect(Math.min(...probs)).toBeGreaterThan(0);
  });

  it("one delta step on a lit pixel of the true class lowers the error", () => {
    const model = zeroModel();
    const before = crossEntropy(forward(model, CANON[1]).probs, 1);
    applyDelta(model, CANON[1], 1, 1);
    const after = crossEntropy(forward(model, CANON[1]).probs, 1);
    expect(after).toBeLessThan(before);
    expect(model.weights[1][2][2]).toBeGreaterThan(0);
    expect(model.weights[0][2][2]).toBeLessThan(0);
  });

  it("an 8 uses more ink than a 1", () => {
    expect(sum(flattenGrid(CANON[8]))).toBeGreaterThan(sum(flattenGrid(CANON[1])));
  });
});

describe("level 1 block stacks", () => {
  it("shows the center pixel of a 1 and lights that cell", () => {
    const script = [blk("show", { inputs: { value: blk("pixel_at", { fields: { row: "3", col: "3" } }) } })];
    const result = run(script, CANON[1], 1);
    expect(result.error).toBeNull();
    expect(result.shows).toEqual([CANON[1][2][2]]);
    expect(result.frames.some((frame) => frame.highlight?.r === 2 && frame.highlight?.c === 2)).toBe(true);
    const finished = result.frames[result.frames.length - 1];
    expect(finished.highlight).toEqual({ r: 2, c: 2 });
    expect(finished.text).toMatch(/row 3, column 3/i);
    expect(evaluateChallenge("l1-center", script, zeroModel(), null).pass).toBe(true);
  });

  it("walks all 25 pixels in row-major order", () => {
    const script = [
      blk("for_each_pixel", {
        inner: [blk("show", { inputs: { value: blk("this_pixel") } })],
      }),
    ];
    const result = run(script, CANON[1], 1);
    expect(result.error).toBeNull();
    expect(result.shows).toEqual(flattenGrid(CANON[1]));
    expect(evaluateChallenge("l1-walk", script, zeroModel(), null).pass).toBe(true);
  });

  it("sums all pixels", () => {
    const script = [blk("show", { inputs: { value: blk("sum_of", { inputs: { v: blk("all_pixels") } }) } })];
    const onOne = run(script, CANON[1], 1);
    const onEight = run(script, CANON[8], 8);
    expect(onOne.shows).toEqual([sum(flattenGrid(CANON[1]))]);
    expect(onEight.shows).toEqual([sum(flattenGrid(CANON[8]))]);
    expect(evaluateChallenge("l1-ink", script, zeroModel(), "8").pass).toBe(true);
    expect(evaluateChallenge("l1-ink", script, zeroModel(), "1").pass).toBe(false);
  });
});

describe("level 2 block stacks", () => {
  it("adds column 3 by hand and scores 5 on a digit 1", () => {
    const script = [scoreToZero(), ...stemAdds(), showScore()];
    const result = run(script, CANON[1], 1);
    expect(result.error).toBeNull();
    expect(result.shows.at(-1)).toBe(5);
    expect(result.frames.filter((frame) => frame.op === "add-pixel")).toHaveLength(5);
    expect(evaluateChallenge("l2-stem", script, zeroModel(), null).pass).toBe(true);
  });

  it("classifies 1, 7, and 4 with a threshold on the stem", () => {
    const script = decision([scoreToZero(), ...stemAdds()]);
    const model = zeroModel();
    expect(run(script, CANON[1], 1, model).output).toBe("1");
    expect(run(script, CANON[7], 7, model).output).toBe("not 1");
    expect(run(script, CANON[4], 4, model).output).toBe("not 1");
    expect(toPython(script)).toContain("if ");
    expect(toPython(script)).toContain('output("not 1")');
    expect(evaluateChallenge("l2-decide", script, model, null).pass).toBe(true);
  });

  it("rebuilds the stem detector as pixel times weight", () => {
    const script = decision([
      scoreToZero(),
      blk("for_each_pixel", {
        inner: [
          blk("change_var", {
            fields: { name: "score" },
            inputs: { n: blk("mul", { inputs: { a: blk("this_pixel"), b: blk("weight") } }) },
          }),
        ],
      }),
    ]);
    const model = stemWeights();
    expect(run(script, CANON[1], 1, model).output).toBe("1");
    expect(run(script, CANON[7], 7, model).output).toBe("not 1");
    expect(run(script, CANON[4], 4, model).output).toBe("not 1");
    expect(evaluateChallenge("l2-weights", script, model, null).pass).toBe(true);
    expect(evaluateChallenge("l2-weights", script, zeroModel(), null).pass).toBe(false);
  });
});

describe("levels 3 to 5", () => {
  it("needs a negative weight to rank a plain stem above a hatted one", () => {
    const script = decision([
      blk("set_var", {
        fields: { name: "score" },
        inputs: {
          value: blk("dot", { inputs: { a: blk("all_pixels"), b: blk("weight_grid") } }),
        },
      }),
      blk("change_var", { fields: { name: "score" }, inputs: { n: blk("bias") } }),
    ]);
    const model = stemWeights();
    model.weights[0][0][0] = -1;
    model.weights[0][0][4] = -1;
    expect(run(script, PLAIN_STEM, 1, model).output).toBe("1");
    expect(run(script, HATTED, null, model).output).toBe("not 1");
    expect(run(script, CANON[7], 7, model).output).toBe("not 1");
    expect(evaluateChallenge("l3-negative", script, model, null).pass).toBe(true);

    const neuron = decision([
      blk("set_var", {
        fields: { name: "score" },
        inputs: {
          value: blk("neuron", {
            inputs: { w: blk("weight_grid"), b: blk("bias"), x: blk("all_pixels") },
          }),
        },
      }),
    ]);
    expect(evaluateChallenge("l3-neuron", neuron, model, null).pass).toBe(true);
    expect(toPython(neuron)).toContain("neuron(");
  });

  it("classifies most clean digits with stencil weights", () => {
    const script = [
      blk("for_each_class", {
        inner: [
          blk("change_var", {
            fields: { name: "scores" },
            inputs: {
              n: blk("neuron", {
                inputs: { w: blk("weight_grid"), b: blk("bias"), x: blk("all_pixels") },
              }),
            },
          }),
        ],
      }),
      blk("set_var", {
        fields: { name: "probs" },
        inputs: { value: blk("softmax", { inputs: { v: blk("var_get", { fields: { name: "scores" } }) } }) },
      }),
      blk("output", {
        inputs: { value: blk("pick_max", { inputs: { v: blk("var_get", { fields: { name: "probs" } }) } }) },
      }),
    ];
    const model = prototypeModel(CANON);
    const verdict = evaluateChallenge("l3-layer", script, model, null);
    expect(verdict.pass, verdict.message).toBe(true);
    expect(toPython(script)).toContain("softmax");
    expect(toPython(script)).toContain("for digit in range(10)");
  });

  it("hand nudge, the weight loop, and improve all reduce error", () => {
    const model = zeroModel();
    const nudge = [
      blk("nudge_at", {
        fields: { row: "3", col: "3", class: "1" },
        inputs: { n: product(blk("pixel_at", { fields: { row: "3", col: "3" } })) },
      }),
    ];
    expect(evaluateChallenge("l4-nudge", nudge, model, null).pass).toBe(true);

    const loop = [
      blk("repeat_n", {
        fields: { n: "20" },
        inner: [
          blk("for_each_weight", {
            inner: [blk("nudge_by", { inputs: { n: product(blk("this_pixel")) } })],
          }),
        ],
      }),
    ];
    const loopVerdict = evaluateChallenge("l4-loop", loop, zeroModel(), null);
    expect(loopVerdict.pass, loopVerdict.message).toBe(true);

    const improve = [blk("improve", { fields: { n: "20" } })];
    const improveVerdict = evaluateChallenge("l4-improve", improve, zeroModel(), null);
    expect(improveVerdict.pass, improveVerdict.message).toBe(true);
    expect(toPython(improve)).toContain("gradient descent");
  });

  it("separates a memorized pile from a trained shelf", () => {
    const overfit = [blk("train_epochs", { fields: { n: "12" } }), blk("show_compare")];
    const over = evaluateChallenge("l5-overfit", overfit, zeroModel(), null);
    expect(over.pass, over.message).toBe(true);

    const fair = [blk("split"), blk("train_epochs", { fields: { n: "12" } }), blk("show_compare")];
    const learned = evaluateChallenge("l5-fair", fair, zeroModel(), null);
    expect(learned.pass, learned.message).toBe(true);

    const splitOnly = [blk("split"), blk("show_compare")];
    expect(evaluateChallenge("l5-split", splitOnly, zeroModel(), null).pass).toBe(true);
  });
});

describe("Act II is no longer a future hook", () => {
  it("does not treat token blocks as unavailable", () => {
    expect(FUTURE_LEVELS).toEqual([]);
    expect(FUTURE_BLOCK_TYPES.has("embed")).toBe(false);
    expect(FUTURE_BLOCK_TYPES.has("attend")).toBe(false);
  });
});
