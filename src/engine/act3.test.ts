import { describe, expect, it } from "vitest";
import { readFileSync } from "node:fs";
import { evaluateChallenge, getChallenge } from "./challenges";
import { getDef } from "./blocks";
import { CANON } from "./digits";
import { runProgram } from "./interpret";
import { LONG_SENTENCE } from "./language";
import { zeroModel } from "./math";
import { blk } from "./tree";
import type { BlockInstance } from "./types";

function run(script: BlockInstance[], extra: { sentence?: string; lesson?: "scale" | "train" | "window" | "guess"; window?: number } = {}) {
  return runProgram(script, {
    pixels: CANON[0],
    label: null,
    model: zeroModel(),
    selectedClass: 0,
    library: [],
    train: null,
    test: null,
    sentence: extra.sentence ?? "the cat sat on the",
    lesson: extra.lesson,
    window: extra.window,
  });
}

function predict(text: string): BlockInstance[] {
  return [
    blk("set_var", {
      fields: { name: "context" },
      inputs: { value: blk("split_tokens", { literals: { text } }) },
    }),
    blk("set_var", {
      fields: { name: "x" },
      inputs: {
        value: blk("embed", {
          inputs: { token: blk("last_token", { inputs: { tokens: blk("var_get", { fields: { name: "context" } }) } }) },
        }),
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
    blk("output", { inputs: { value: blk("pick_next", { inputs: { v: blk("var_get", { fields: { name: "probs" } }) } }) } }),
  ];
}

describe("a tie stays a tie", () => {
  it("does not crown cat after the cat sat on the", () => {
    const script = predict("the cat sat on the");
    const result = run(script);
    expect(result.error).toBeNull();
    expect(result.output).toBeNull();
    expect(result.frames.at(-1)?.tieWords).toEqual(["cat", "mat"]);
    expect(result.frames.at(-1)?.text.startsWith("Done. cat and mat are tied")).toBe(true);
    expect(evaluateChallenge("l7-tie", script, zeroModel(), null).pass).toBe(true);
  });

  it("still picks on after the cat sat", () => {
    const script = predict("the cat sat");
    expect(evaluateChallenge("l7-on", script, zeroModel(), null).pass).toBe(true);
  });
});

describe("public site and classroom fixes", () => {
  it("does not publish the personal email", () => {
    const app = readFileSync(new URL("../App.tsx", import.meta.url), "utf8");
    const readme = readFileSync(new URL("../../README.md", import.meta.url), "utf8");
    expect(app).not.toContain("lili214753659");
    expect(readme).not.toContain("lili214753659");
    expect(app).toContain("letterroller.game@gmail.com");
    expect(app).toContain("Zhenyang Shao");
  });

  it("lets token at reach the ninth word of the long sentence", () => {
    const def = getDef("token_at");
    const field = def?.parts.find((part) => part.kind === "field" && part.name === "i");
    expect(field && field.kind === "field" && field.field.kind === "number" ? field.field.max : 0).toBeGreaterThanOrEqual(9);
  });

  it("can sample a different word on a fresh draw", () => {
    const script = [
      blk("output", {
        inputs: {
          value: blk("sample_next", {
            inputs: {
              v: blk("scores_for_next", {
                inputs: { v: blk("embed", { inputs: { token: blk("token_at", { fields: { i: "5" } }) } }) },
              }),
            },
          }),
        },
      }),
    ];
    const high = runProgram(script, {
      pixels: CANON[0],
      label: null,
      model: zeroModel(),
      selectedClass: 0,
      library: [],
      train: null,
      test: null,
      sentence: "the cat sat on the",
      random: () => 0.99,
    });
    const early = runProgram(script, {
      pixels: CANON[0],
      label: null,
      model: zeroModel(),
      selectedClass: 0,
      library: [],
      train: null,
      test: null,
      sentence: "the cat sat on the",
      random: () => 0.01,
    });
    expect(early.error).toBeNull();
    expect(early.output).not.toBe(high.output);
  });

  it("names a forced guess instead of crowning cat", () => {
    const script = [
      blk("set_var", {
        fields: { name: "context" },
        inputs: { value: blk("split_tokens", { literals: { text: "" } }) },
      }),
      blk("generate", { fields: { n: "4" } }),
    ];
    const result = run(script, { sentence: "the cat" });
    expect(result.frames.at(-1)?.text).toMatch(/forced guess/i);
    expect(result.frames.at(-1)?.forcedGuess?.tied).toEqual(["cat", "mat"]);
  });

  it("says the sentence is wrong when the split text is not this challenge", () => {
    const script = [
      blk("set_var", {
        fields: { name: "context" },
        inputs: { value: blk("split_tokens", { literals: { text: "the mat sat" } }) },
      }),
      blk("set_var", {
        fields: { name: "x" },
        inputs: {
          value: blk("embed", {
            inputs: { token: blk("last_token", { inputs: { tokens: blk("var_get", { fields: { name: "context" } }) } }) },
          }),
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
      blk("output", { inputs: { value: blk("pick_next", { inputs: { v: blk("var_get", { fields: { name: "probs" } }) } }) } }),
    ];
    const verdict = evaluateChallenge("l7-on", script, zeroModel(), null, { sentence: "the cat sat" });
    expect(verdict.pass).toBe(false);
    expect(verdict.message).toMatch(/Change the sentence/);
  });
});

describe("Act III", () => {
  it("does not mix digit blocks into the word palette", () => {
    const palette = getChallenge("l6-split").palette;
    expect(palette.includes("pixel_at")).toBe(false);
    expect(palette.includes("split_tokens")).toBe(true);
    expect(palette.includes("token_at")).toBe(true);
  });

  it("lights the same steps beside a much larger model", () => {
    const script = predict("the cat sat on the mat").slice(0, 3);
    const verdict = evaluateChallenge("l9-scale", script, zeroModel(), null);
    expect(verdict.pass).toBe(true);
    const lit = verdict.frames.flatMap((frame) => frame.lesson?.lit ?? []);
    expect(lit).toContain("embed");
    expect(lit).toContain("softmax");
  });

  it("keeps training apart from guessing, and says the toy numbers were set", () => {
    const script = [
      blk("set_var", {
        fields: { name: "context" },
        inputs: { value: blk("split_tokens", { literals: { text: "" } }) },
      }),
      blk("generate", { fields: { n: "4" } }),
    ];
    const verdict = evaluateChallenge("l9-train", script, zeroModel(), null);
    expect(verdict.pass).toBe(true);
  });

  it("drops words that fall outside the window", () => {
    const script = [
      blk("set_var", {
        fields: { name: "context" },
        inputs: { value: blk("split_tokens", { literals: { text: "" } }) },
      }),
      blk("set_var", {
        fields: { name: "h" },
        inputs: {
          value: blk("attend", {
            inputs: {
              context: blk("var_get", { fields: { name: "context" } }),
              token: blk("last_token", { inputs: { tokens: blk("var_get", { fields: { name: "context" } }) } }),
            },
          }),
        },
      }),
    ];
    const verdict = evaluateChallenge("l9-window", script, zeroModel(), null);
    expect(verdict.pass).toBe(true);
    const dropped = verdict.frames.map((frame) => frame.lesson?.dropped ?? []).find((words) => words.length > 0) ?? [];
    expect(dropped.map((token) => token.word).join(" ")).toBe("the cat sat on the");
    expect(tokenizeCount(LONG_SENTENCE)).toBe(9);
  });

  it("names a forced guess on the Level 7 tie", () => {
    const verdict = evaluateChallenge("l9-guess", predict("the cat sat on the"), zeroModel(), null);
    expect(verdict.pass).toBe(true);
    expect(verdict.frames.some((frame) => frame.text.includes("fluent hallucination"))).toBe(true);
  });
});

function tokenizeCount(text: string): number {
  return text.trim().split(/\s+/).length;
}
