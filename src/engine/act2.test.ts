import { describe, expect, it } from "vitest";
import { evaluateChallenge } from "./challenges";
import { CANON } from "./digits";
import { runProgram } from "./interpret";
import { DEFAULT_POINTS, attend, nextTokenScores, tokenize } from "./language";
import { softmax, zeroModel } from "./math";
import { blk } from "./tree";

const sentence = "the cat sat on the mat";

function run(script: ReturnType<typeof blk>[], text: string, embeddings = DEFAULT_POINTS) {
  return runProgram(script, {
    pixels: CANON[0],
    label: null,
    model: zeroModel(),
    selectedClass: 0,
    library: [],
    train: null,
    test: null,
    sentence: text,
    embeddings,
    reveal: true,
  });
}

describe("toy language", () => {
  it("gives both copies of the the same id and the same point", () => {
    const tokens = tokenize(sentence);
    expect(tokens.map((token) => token.word)).toEqual(["the", "cat", "sat", "on", "the", "mat"]);
    expect(tokens[0].id).toBe(0);
    expect(tokens[4].id).toBe(tokens[0].id);
    expect(DEFAULT_POINTS[tokens[0].id]).toEqual(DEFAULT_POINTS[tokens[4].id]);
  });

  it("predicts on after sat, and ties cat with mat after the", () => {
    const sat = nextTokenScores(DEFAULT_POINTS[2][0], DEFAULT_POINTS[2][1], DEFAULT_POINTS);
    const the = nextTokenScores(DEFAULT_POINTS[0][0], DEFAULT_POINTS[0][1], DEFAULT_POINTS);
    expect(softmax(sat).indexOf(Math.max(...softmax(sat)))).toBe(3);
    const theProbs = softmax(the);
    expect(theProbs[1]).toBeGreaterThan(0.3);
    expect(theProbs[4]).toBeGreaterThan(0.3);
    expect(Math.abs(theProbs[1] - theProbs[4])).toBeLessThan(0.05);
  });

  it("uses attention to pick mat, and the swapped sentence to pick cat", () => {
    const matSentence = attend(tokenize("the cat sat on the"), 5);
    const catSentence = attend(tokenize("the mat sat on the"), 5);
    const matScores = nextTokenScores(matSentence.vector[0], matSentence.vector[1], DEFAULT_POINTS);
    const catScores = nextTokenScores(catSentence.vector[0], catSentence.vector[1], DEFAULT_POINTS);
    expect(softmax(matScores).indexOf(Math.max(...softmax(matScores)))).toBe(4);
    expect(softmax(catScores).indexOf(Math.max(...softmax(catScores)))).toBe(1);
    const byWord = Object.fromEntries(matSentence.ribbons.map((ribbon) => [tokenize("the cat sat on the")[ribbon.from - 1].word, ribbon.weight]));
    expect(byWord.sat).toBeGreaterThan(byWord.the);
    expect(byWord.on).toBeGreaterThan(byWord.the);
    expect(byWord.cat).toBeGreaterThan(byWord.the);
  });
});

describe("level 8 hand-built look", () => {
  it("draws ribbons from earlier words to the last the", () => {
    const script = [
      blk("set_var", {
        fields: { name: "context" },
        inputs: { value: blk("split_tokens", { literals: { text: "" } }) },
      }),
      blk("set_var", {
        fields: { name: "q" },
        inputs: {
          value: blk("query_of", {
            inputs: { token: blk("last_token", { inputs: { tokens: blk("var_get", { fields: { name: "context" } }) } }) },
          }),
        },
      }),
      blk("for_each_earlier", {
        inner: [
          blk("change_var", {
            fields: { name: "matches" },
            inputs: {
              n: blk("match", {
                inputs: {
                  q: blk("var_get", { fields: { name: "q" } }),
                  k: blk("key_of", { inputs: { token: blk("this_token") } }),
                },
              }),
            },
          }),
        ],
      }),
      blk("set_var", {
        fields: { name: "weights" },
        inputs: {
          value: blk("attention_weights", {
            inputs: {
              q: blk("var_get", { fields: { name: "q" } }),
              keys: blk("var_get", { fields: { name: "matches" } }),
            },
          }),
        },
      }),
    ];
    const result = run(script, "the cat sat on the");
    expect(result.error).toBeNull();
    const ribbons = result.frames.at(-1)?.ribbons ?? [];
    expect(ribbons.map((ribbon) => ribbon.to)).toEqual([5, 5, 5, 5]);
    const weight = (at: number) => ribbons.find((ribbon) => ribbon.from === at)?.weight ?? 0;
    expect(weight(3)).toBeGreaterThan(weight(1));
    expect(weight(4)).toBeGreaterThan(weight(1));
    expect(weight(2)).toBeGreaterThan(weight(1));
    expect(evaluateChallenge("l8-hand", script, zeroModel(), null).pass).toBe(true);
  });
});

describe("level 6 and 7 block stacks", () => {
  it("shows the id of cat", () => {
    const script = [
      blk("set_var", {
        fields: { name: "tokens" },
        inputs: { value: blk("split_tokens", { literals: { text: sentence } }) },
      }),
      blk("show", {
        inputs: { value: blk("id_of", { inputs: { token: blk("token_at", { fields: { i: "2" } }) } }) },
      }),
    ];
    const result = run(script, sentence);
    expect(result.error).toBeNull();
    expect(result.shows).toContain(1);
    expect(result.frames.at(-1)?.tokenFocus).toBe(2);
    expect(evaluateChallenge("l6-split", script, zeroModel(), null).pass).toBe(true);
  });

  it("outputs on after the cat sat and shows the tie after the", () => {
    const script = [
      blk("set_var", {
        fields: { name: "context" },
        inputs: { value: blk("split_tokens", { literals: { text: "the cat sat" } }) },
      }),
      blk("set_var", {
        fields: { name: "x" },
        inputs: {
          value: blk("embed", { inputs: { token: blk("last_token", { inputs: { tokens: blk("var_get", { fields: { name: "context" } }) } }) } }),
        },
      }),
      blk("set_var", {
        fields: { name: "probs" },
        inputs: {
          value: blk("softmax", {
            inputs: { v: blk("scores_for_next", { inputs: { v: blk("var_get", { fields: { name: "x" } }) } }) },
          }),
        },
      }),
      blk("output", {
        inputs: { value: blk("pick_next", { inputs: { v: blk("var_get", { fields: { name: "probs" } }) } }) },
      }),
    ];
    expect(run(script, "the cat sat").output).toBe("on");
    expect(evaluateChallenge("l7-on", script, zeroModel(), null).pass).toBe(true);
    const tied = run(
      [
        blk("set_var", {
          fields: { name: "x" },
          inputs: { value: blk("embed", { inputs: { token: blk("token_at", { fields: { i: "5" } }) } }) },
        }),
        blk("show", { inputs: { value: blk("scores_for_next", { inputs: { v: blk("var_get", { fields: { name: "x" } }) } }) } }),
      ],
      "the cat sat on the",
    );
    expect(evaluateChallenge("l7-tie", tied.error ? script : [
      blk("set_var", {
        fields: { name: "context" },
        inputs: { value: blk("split_tokens", { literals: { text: "the cat sat on the" } }) },
      }),
      script[1],
      script[2],
      script[3],
    ], zeroModel(), null).pass).toBe(true);
  });
});
