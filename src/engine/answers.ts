import { blk } from "./tree";
import type { BlockInstance } from "./types";

export type WorkedAnswer = {
  script: BlockInstance[];
  why: string;
  /** A step that is not a block, such as painting a weight or choosing an answer. */
  also?: string;
};

function show(value: BlockInstance): BlockInstance {
  return blk("show", { inputs: { value } });
}

function scoreZero(): BlockInstance {
  return blk("set_var", { fields: { name: "score" }, literals: { value: "0" }, inputs: { value: null } });
}

function stemAdds(): BlockInstance[] {
  return [1, 2, 3, 4, 5].map((row) => blk("add_pixel", { fields: { row: String(row), col: "3" } }));
}

function decision(body: BlockInstance[]): BlockInstance[] {
  return [
    ...body,
    blk("if_else", {
      inputs: {
        cond: blk("gt", {
          inputs: { a: blk("var_get", { fields: { name: "score" } }), b: blk("threshold") },
        }),
      },
      inner: [blk("output", { literals: { value: "1" }, inputs: { value: null } })],
      elseInner: [blk("output", { literals: { value: "not 1" }, inputs: { value: null } })],
    }),
  ];
}

function nudgeFormula(pixel: BlockInstance): BlockInstance {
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

function predictWords(text: string): BlockInstance[] {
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

function attendScript(): BlockInstance[] {
  return [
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
    blk("set_var", {
      fields: { name: "probs" },
      inputs: {
        value: blk("softmax", {
          inputs: { v: blk("scores_for_next", { inputs: { v: blk("var_get", { fields: { name: "h" } }) } }) },
        }),
      },
    }),
    blk("output", { inputs: { value: blk("pick_next", { inputs: { v: blk("var_get", { fields: { name: "probs" } }) } }) } }),
  ];
}

const ANSWERS: Record<string, WorkedAnswer> = {
  "l1-center": {
    script: [show(blk("pixel_at", { fields: { row: "3", col: "3" } }))],
    why: "Row 3, column 3 of this digit 1 is ink, so the brightness is 1. A picture here is 25 numbers like that one.",
  },
  "l1-walk": {
    script: [blk("for_each_pixel", { inner: [show(blk("this_pixel"))] })],
    why: "The loop visits every cell, left to right and top to bottom. Showing this pixel reads the brightness of the cell the loop is standing on.",
  },
  "l1-ink": {
    script: [show(blk("sum_of", { inputs: { v: blk("all_pixels") } }))],
    why: "Adding every brightness gives the amount of ink. An 8 lights more cells than a 1, so choose The 8.",
    also: "After the sum appears, choose The 8, then press Check.",
  },
  "l2-stem": {
    script: [scoreZero(), ...stemAdds(), show(blk("var_get", { fields: { name: "score" } }))],
    why: "Column 3 of this 1 is five ink cells. Starting at 0 and adding those five cells makes the score 5.",
  },
  "l2-decide": {
    script: decision([scoreZero(), ...stemAdds()]),
    why: "The score for a 1 is 5, which is above 3, so the answer is 1. A 7 and a 4 have shorter stems in column 3, so they fall through to not 1.",
  },
  "l2-weights": {
    script: decision([
      scoreZero(),
      blk("for_each_pixel", {
        inner: [
          blk("change_var", {
            fields: { name: "score" },
            inputs: { n: blk("mul", { inputs: { a: blk("this_pixel"), b: blk("weight") } }) },
          }),
        ],
      }),
    ]),
    why: "Pixel times weight replaces the five hand-written adds. Weight 1 keeps a cell, and weight 0 ignores it. Column 3 still scores 5 on a 1.",
    also: "Before Check, paint column 3 with weight 1 and leave the other weights at 0. Turn on Stamp to paint the column.",
  },
  "l3-negative": {
    script: decision([
      blk("set_var", {
        fields: { name: "score" },
        inputs: { value: blk("dot", { inputs: { a: blk("all_pixels"), b: blk("weight_grid") } }) },
      }),
      blk("change_var", { fields: { name: "score" }, inputs: { n: blk("bias") } }),
    ]),
    why: "The hatted stem contains every ink cell of the plain 1, plus a hat. A negative weight on the hat subtracts, so the plain 1 can score higher.",
    also: "Set column 3 to +1. Set the two top corners to −1.",
  },
  "l3-neuron": {
    script: decision([
      blk("set_var", {
        fields: { name: "score" },
        inputs: {
          value: blk("neuron", { inputs: { w: blk("weight_grid"), b: blk("bias"), x: blk("all_pixels") } }),
        },
      }),
    ]),
    why: "A neuron is the dot product, the sum, and the bias in one block. It is the same detector you just built by hand.",
    also: "Keep a negative weight on the hat.",
  },
  "l3-layer": {
    script: [
      blk("for_each_class", {
        inner: [
          blk("change_var", {
            fields: { name: "scores" },
            inputs: {
              n: blk("neuron", { inputs: { w: blk("weight_grid"), b: blk("bias"), x: blk("all_pixels") } }),
            },
          }),
        ],
      }),
      blk("set_var", {
        fields: { name: "probs" },
        inputs: { value: blk("softmax", { inputs: { v: blk("var_get", { fields: { name: "scores" } }) } }) },
      }),
      blk("output", { inputs: { value: blk("pick_max", { inputs: { v: blk("var_get", { fields: { name: "probs" } }) } }) } }),
    ],
    why: "Each digit gets one detector. Softmax turns the ten scores into shares of one whole, and the highest share is the vote. A 4 and a 9 both light a tall side, so the second bar is close.",
  },
  "l4-nudge": {
    script: [
      blk("nudge_at", {
        fields: { row: "3", col: "3", class: "1" },
        inputs: { n: nudgeFormula(blk("pixel_at", { fields: { row: "3", col: "3" } })) },
      }),
    ],
    why: "The center cell is ink, and the target is higher than the current chance, so the weight moves up. One push makes the picture a little less wrong.",
  },
  "l4-loop": {
    script: [
      blk("repeat_n", {
        fields: { n: "20" },
        inner: [
          blk("for_each_weight", {
            inputs: { grid: blk("weight_grid") },
            inner: [blk("nudge_by", { inputs: { n: nudgeFormula(blk("this_pixel")) } })],
          }),
        ],
      }),
    ],
    why: "The same push now visits every weight, twenty times. When the error falls, that walk is gradient descent.",
  },
  "l4-improve": {
    script: [blk("improve", { fields: { n: "20" } })],
    why: "Improve repeats the nudge you already wrote, including the other classes and the bias. The falling error is still gradient descent.",
  },
  "l5-split": {
    script: [blk("split"), blk("show_compare")],
    why: "The shelf is cut into a practice pile and a held-out pile before any learning. Flat weights make every digit look the same, so the guess is 0.",
  },
  "l5-overfit": {
    script: [blk("train_epochs", { fields: { n: "12" } }), blk("show_compare")],
    why: "The practice pile is only three pictures, so training can recite them. The test pictures were never in the nudges, so that bar stays lower. The gap is overfitting.",
  },
  "l5-fair": {
    script: [blk("split"), blk("train_epochs", { fields: { n: "12" } }), blk("show_compare")],
    why: "Training on most of the shelf, and testing on the rest, asks whether the weights learned the digits. Both bars should rise.",
  },
  "l6-split": {
    script: [
      blk("set_var", {
        fields: { name: "tokens" },
        inputs: { value: blk("split_tokens", { literals: { text: "" } }) },
      }),
      show(blk("id_of", { inputs: { token: blk("token_at", { fields: { i: "2" } }) } })),
    ],
    why: "The sentence becomes six word chips. Position 2 is cat, and cat’s id is 1. The same spelling always gets the same id, and the id of “the” is 0.",
  },
  "l6-map": {
    script: [
      show(
        blk("row_of", {
          inputs: { n: blk("id_of", { inputs: { token: blk("token_at", { fields: { i: "2" } }) } }), matrix: blk("embedding_table") },
        }),
      ),
    ],
    why: "Cat’s id is 1, so row 1 is cat’s point. Moving that point changes where cat sits. The other words stay put.",
    also: "Choose cat under the map and move a slider before you press Check.",
  },
  "l6-same": {
    script: [
      blk("set_var", {
        fields: { name: "x" },
        inputs: {
          value: blk("row_of", {
            inputs: {
              n: blk("id_of", { inputs: { token: blk("token_at", { fields: { i: "1" } }) } }),
              matrix: blk("embedding_table"),
            },
          }),
        },
      }),
      show(blk("var_get", { fields: { name: "x" } })),
      blk("set_var", {
        fields: { name: "x" },
        inputs: {
          value: blk("row_of", {
            inputs: {
              n: blk("id_of", { inputs: { token: blk("token_at", { fields: { i: "5" } }) } }),
              matrix: blk("embedding_table"),
            },
          }),
        },
      }),
      show(blk("var_get", { fields: { name: "x" } })),
    ],
    why: "Both copies of “the” have id 0. Row 0 is one point, so both chips sit on it. Embed is that lookup in one block.",
  },
  "l7-on": {
    script: predictWords(""),
    why: "The last word is sat. In these three sentences, sat is followed by on, so the highest share is on.",
  },
  "l7-tie": {
    script: predictWords(""),
    why: "The last word is “the”. In this tiny shelf, “the” is followed by cat and also by mat. The two shares match, so neither one won.",
  },
  "l7-grow": {
    script: [
      blk("set_var", {
        fields: { name: "context" },
        inputs: { value: blk("split_tokens", { literals: { text: "" } }) },
      }),
      blk("generate", { fields: { n: "4" } }),
    ],
    why: "Each new word is glued onto the sentence and then used for the next guess. A tied guess can be forced into the sentence, so later guesses can loop.",
  },
  "l8-hand": {
    script: [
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
      blk("set_var", {
        fields: { name: "h" },
        inputs: { value: blk("weighted_sum", { inputs: { weights: blk("var_get", { fields: { name: "weights" } }) } }) },
      }),
    ],
    why: "The query is what the last “the” is looking for. Each earlier word offers a key, and the match score becomes a ribbon. The values are then mixed by those shares.",
  },
  "l8-mat": {
    script: attendScript(),
    why: "Attend is the look you just built. The thicker ribbons sit on sat, on, and cat, and the next word is mat.",
  },
  "l8-swap": {
    script: attendScript(),
    why: "The same look follows the words in this sentence, not a fixed slot. Here the next word leans toward cat. The multiply shown is only the worked example for “the”.",
  },
  "l9-scale": {
    script: predictWords("").slice(0, 3),
    why: "This shelf has 5 words. A real model has thousands of words and millions of parameters. Embed and softmax are the same steps, only bigger.",
  },
  "l9-train": {
    script: [
      blk("set_var", {
        fields: { name: "context" },
        inputs: { value: blk("split_tokens", { literals: { text: "" } }) },
      }),
      blk("generate", { fields: { n: "4" } }),
    ],
    why: "Training is the weight that moves. After that, generating only guesses the next word. The word points in this game were set so the lesson is easy to see.",
  },
  "l9-window": {
    script: [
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
    ],
    why: "The window keeps the last 4 words. Words before that are crossed out, and the ribbons cannot use them.",
  },
  "l9-guess": {
    script: predictWords(""),
    why: "Cat and mat are tied, and there is no button for “I don’t know.” A model still has to say a word. That forced guess is the same shape as a fluent hallucination.",
  },
};

export function workedAnswer(id: string): WorkedAnswer | null {
  return ANSWERS[id] ?? null;
}
