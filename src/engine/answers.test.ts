import { describe, expect, it } from "vitest";
import { workedAnswer } from "./answers";
import { CHALLENGES, evaluateChallenge } from "./challenges";
import { CANON } from "./digits";
import { prototypeModel, zeroModel } from "./math";
import type { Model } from "./types";

function stemModel(): Model {
  const model = zeroModel();
  for (let row = 0; row < 5; row += 1) model.weights[0][row][2] = 1;
  return model;
}

function hatModel(): Model {
  const model = stemModel();
  model.weights[0][0][0] = -1;
  model.weights[0][0][4] = -1;
  return model;
}

describe("worked answers", () => {
  it("covers every challenge", () => {
    for (const challenge of CHALLENGES) {
      expect(workedAnswer(challenge.id), challenge.id).not.toBeNull();
    }
  });

  it("passes the challenges a script can pass by itself", () => {
    const embeddings = [
      [0, 1.5],
      [0.4, -0.3],
      [0.2, -1.5],
      [1.6, 0.8],
      [1.5, -1],
    ];
    const cases: { id: string; model: Model; answer: string | null; embeddings?: number[][] }[] = [
      { id: "l1-center", model: zeroModel(), answer: null },
      { id: "l1-walk", model: zeroModel(), answer: null },
      { id: "l1-ink", model: zeroModel(), answer: "8" },
      { id: "l2-stem", model: zeroModel(), answer: null },
      { id: "l2-decide", model: zeroModel(), answer: null },
      { id: "l2-weights", model: stemModel(), answer: null },
      { id: "l3-negative", model: hatModel(), answer: null },
      { id: "l3-neuron", model: hatModel(), answer: null },
      { id: "l3-layer", model: prototypeModel(CANON), answer: null },
      { id: "l4-nudge", model: zeroModel(), answer: null },
      { id: "l4-loop", model: zeroModel(), answer: null },
      { id: "l4-improve", model: zeroModel(), answer: null },
      { id: "l5-split", model: zeroModel(), answer: null },
      { id: "l5-overfit", model: zeroModel(), answer: null },
      { id: "l5-fair", model: zeroModel(), answer: null },
      { id: "l6-split", model: zeroModel(), answer: null },
      { id: "l6-map", model: zeroModel(), answer: null, embeddings },
      { id: "l6-same", model: zeroModel(), answer: null },
      { id: "l7-on", model: zeroModel(), answer: null },
      { id: "l7-tie", model: zeroModel(), answer: null },
      { id: "l7-grow", model: zeroModel(), answer: null },
      { id: "l8-hand", model: zeroModel(), answer: null },
      { id: "l8-mat", model: zeroModel(), answer: null },
      { id: "l8-swap", model: zeroModel(), answer: null },
      { id: "l9-scale", model: zeroModel(), answer: null },
      { id: "l9-train", model: zeroModel(), answer: null },
      { id: "l9-window", model: zeroModel(), answer: null },
      { id: "l9-guess", model: zeroModel(), answer: null },
    ];
    for (const item of cases) {
      const answer = workedAnswer(item.id);
      const verdict = evaluateChallenge(item.id, answer!.script, item.model, item.answer, {
        embeddings: item.embeddings,
      });
      expect(verdict.pass, `${item.id}: ${verdict.message}`).toBe(true);
    }
  });
});
