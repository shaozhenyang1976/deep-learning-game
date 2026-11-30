import { blockTitle } from "./blocks";
import { DEFAULT_POINTS, tokenize } from "./language";
import {
  CANON,
  HATTED,
  PLAIN_STEM,
  fullLibrary,
  heldOutShelf,
  tinyTrain,
  type SampleId,
} from "./digits";
import { runProgram, type RunOptions } from "./interpret";
import {
  cloneModel,
  crossEntropy,
  flattenGrid,
  formatPct,
  forward,
  hasNegativeWeight,
  prototypeModel,
  sum,
  zeroModel,
  zeroWeights,
} from "./math";
import { hasType, walk } from "./tree";
import { FUTURE_LEVELS } from "./future";
import type { BlockInstance, Frame, Model, RunResult } from "./types";

const library = fullLibrary();

export type WeightMode = "off" | "edit" | "watch";

export type Challenge = {
  id: string;
  level: number;
  title: string;
  kicker: string;
  prompt: string;
  hint: string;
  palette: string[];
  newBlocks: string[];
  showWeights: WeightMode;
  showThreshold: boolean;
  showBias: boolean;
  showLearningRate: boolean;
  showClassTabs: boolean;
  classLock: number | null;
  resetWeightsOnRun: boolean;
  init: "zero" | "prototype" | "copy";
  copyFrom?: string;
  defaultSample: SampleId;
  sampleSet: "digits" | "detector";
  showCode: boolean;
  data: "full" | "tiny";
  question?: { prompt: string; choices: { id: string; label: string }[] };
  defaultSentence?: string;
  sentences?: string[];
  showProjection?: boolean;
  lesson?: "scale" | "train" | "window" | "guess";
  window?: number;
};

export type Verdict = { pass: boolean; message: string; frames: Frame[] };

export const LEVELS: { id: number; title: string; idea: string }[] = [
  { id: 1, title: "Pixels are numbers", idea: "An image is a vector" },
  { id: 2, title: "One neuron", idea: "A weighted sum, then a threshold" },
  { id: 3, title: "A layer and softmax", idea: "Ten detectors vote" },
  { id: 4, title: "Learning", idea: "Nudge the weights downhill" },
  { id: 5, title: "Train and test", idea: "A practice sheet and a fresh sheet" },
  { id: 6, title: "Tokens and points", idea: "A word is a point on a map" },
  { id: 7, title: "The next word", idea: "Guess what comes next" },
  { id: 8, title: "Attention", idea: "Look at the words that matter" },
  { id: 9, title: "A real model", idea: "Bigger, but the same steps" },
];

export { FUTURE_LEVELS };

const L1A = ["pixel_at", "show"];
const L1B = [...L1A, "for_each_pixel", "this_pixel", "row", "col"];
const L1C = [...L1B, "all_pixels", "sum_of"];
const L2A = [...L1C, "set_var", "var_get", "add_pixel"];
const L2B = [...L2A, "gt", "if_else", "output", "threshold"];
const L2C = [...L2B, "change_var", "mul", "weight"];
const L3A = [...L2C, "weight_grid", "bias", "dot"];
const L3B = [...L3A, "neuron"];
const L3C = [...L3B, "for_each_class", "softmax", "pick_max"];
const L4A = [...L3C, "label", "prediction", "target", "sub", "learning_rate", "nudge_at", "error_of"];
const L4B = [...L4A, "repeat_n", "for_each_weight", "nudge_by"];
const L4C = [...L4B, "improve"];
const L5A = [...L4C, "data", "training_set", "test_set", "split", "accuracy", "show_compare", "for_each_example"];
const L5B = [...L5A, "train_epochs"];
const WORD_BASE = ["show", "output", "set_var", "var_get", "change_var", "softmax"];
const L6A = [...WORD_BASE, "split_tokens", "token_at", "id_of", "vocabulary"];
const L6B = [...L6A, "embedding_table", "row_of", "add_vectors", "last_token"];
const L6C = [...L6B, "embed"];
const L7A = [...L6C, "scores_for_next", "pick_next"];
const L7B = [...L7A];
const L7C = [...L7B, "append_token", "sample_next", "generate"];
const L8A = [...L7C, "query_of", "key_of", "value_of", "match", "attention_weights", "weighted_sum", "for_each_earlier", "this_token"];
const L8B = [...L8A, "attend"];
const L8C = [...L8B];
const L9 = [...L8C];

export const CHALLENGES: Challenge[] = [
  {
    id: "l1-center",
    level: 1,
    title: "The middle square",
    kicker: "One cell",
    prompt:
      "To the machine, this grid is not a drawing. It is 25 brightness numbers: digit 0 for empty, digit 1 for ink. The sample is a digit 1. Show the brightness of row 3, column 3. Run should light that cell while it reads.",
    hint: "Drag show onto the script, then drop pixel at row, col into its slot. Set the row and the column to 3.",
    palette: L1A,
    newBlocks: L1A,
    showWeights: "off",
    showThreshold: false,
    showBias: false,
    showLearningRate: false,
    showClassTabs: false,
    classLock: null,
    resetWeightsOnRun: false,
    init: "zero",
    defaultSample: "digit-1",
    sampleSet: "digits",
    showCode: false,
    data: "full",
  },
  {
    id: "l1-walk",
    level: 1,
    title: "Walk every cell",
    kicker: "The whole list",
    prompt:
      "One cell is not the picture. Put show this pixel inside for each pixel. Run should visit all 25 cells, left to right, top to bottom, and read each brightness.",
    hint: "Click the mouth of for each pixel so the next block lands inside it. The block inside should be show this pixel, not a typed number.",
    palette: L1B,
    newBlocks: ["for_each_pixel", "this_pixel", "row", "col"],
    showWeights: "off",
    showThreshold: false,
    showBias: false,
    showLearningRate: false,
    showClassTabs: false,
    classLock: null,
    resetWeightsOnRun: false,
    init: "zero",
    defaultSample: "digit-1",
    sampleSet: "digits",
    showCode: false,
    data: "full",
  },
  {
    id: "l1-ink",
    level: 1,
    title: "Which has more ink?",
    kicker: "A vector",
    prompt:
      "The whole picture is one list of 25 numbers. Add that list into a single total, and show the total. Check runs your script on a 1 and on an 8. Which digit lights more cells?",
    hint: "Show the sum of all the pixels. You do not need the loop. The total is a blunt tool: it separates some digits and fails as soon as two digits use the same amount of ink.",
    palette: L1C,
    newBlocks: ["all_pixels", "sum_of"],
    showWeights: "off",
    showThreshold: false,
    showBias: false,
    showLearningRate: false,
    showClassTabs: false,
    classLock: null,
    resetWeightsOnRun: false,
    init: "zero",
    defaultSample: "digit-1",
    sampleSet: "digits",
    showCode: false,
    data: "full",
    question: {
      prompt: "Which digit lights more cells?",
      choices: [
        { id: "1", label: "The 1" },
        { id: "8", label: "The 8" },
      ],
    },
  },
  {
    id: "l2-stem",
    level: 2,
    title: "Add the stem by hand",
    kicker: "A score",
    prompt:
      "A 1 is mostly a vertical stem in column 3. Set score to 0, then add each of the five pixels in that column, one block per cell. Show the score on the digit 1. You are doing the sum yourself.",
    hint: "Five add pixel blocks, rows 1 through 5, all in column 3. Then show score. The variable block is the gray score reporter.",
    palette: L2A,
    newBlocks: ["set_var", "var_get", "add_pixel"],
    showWeights: "off",
    showThreshold: false,
    showBias: false,
    showLearningRate: false,
    showClassTabs: false,
    classLock: null,
    resetWeightsOnRun: false,
    init: "zero",
    defaultSample: "digit-1",
    sampleSet: "digits",
    showCode: false,
    data: "full",
  },
  {
    id: "l2-decide",
    level: 2,
    title: "A threshold decides",
    kicker: "Yes or no",
    prompt:
      "A score is useful once it makes a decision. If score is above the threshold, output 1. Otherwise output not 1. The knob starts at 3. Check tries a 1, a 7, and a 4. Only the stem should pass.",
    hint: "Keep the five adds. Under them: if (score > threshold) then output 1, else output not 1. If a 7 sneaks through, the threshold is too low.",
    palette: L2B,
    newBlocks: ["gt", "if_else", "output", "threshold"],
    showWeights: "off",
    showThreshold: true,
    showBias: false,
    showLearningRate: false,
    showClassTabs: false,
    classLock: null,
    resetWeightsOnRun: false,
    init: "zero",
    defaultSample: "digit-1",
    sampleSet: "digits",
    showCode: false,
    data: "full",
  },
  {
    id: "l2-weights",
    level: 2,
    title: "Not every pixel counts the same",
    kicker: "Weights",
    prompt:
      "Adding a cell is just pixel times 1. A detector does not have to use 1 everywhere. Inside for each pixel, change score by this pixel times weight. Paint column 3 with weight 1 and leave the rest at 0. The same threshold should still accept a 1 and reject a 7 and a 4.",
    hint: "Select a weight cell, set it to 1, and turn on Stamp to paint the other cells in column 3. The script is: set score to 0, then the loop, then the same if / output as before.",
    palette: L2C,
    newBlocks: ["change_var", "mul", "weight"],
    showWeights: "edit",
    showThreshold: true,
    showBias: false,
    showLearningRate: false,
    showClassTabs: false,
    classLock: 0,
    resetWeightsOnRun: false,
    init: "zero",
    defaultSample: "digit-1",
    sampleSet: "digits",
    showCode: false,
    data: "full",
  },
  {
    id: "l3-negative",
    level: 3,
    title: "A hat should count against",
    kicker: "Negative weights",
    prompt:
      "Positive weights can only reward ink. Build the score as the dot product of all pixels and the weight grid, then add the bias. Output 1 for the plain stem, and not 1 for the hatted stem and the 7. The hatted stem lights every pixel the plain 1 lights, plus a hat. To rank the plain 1 higher, at least one hat pixel needs a negative weight.",
    hint: "Set column 3 to +1. The plain stem and the hatted stem then tie, because the hat sits on zeros. Set the two top corners to −1. Dot product lines the 25 pixels up with the 25 weights.",
    palette: L3A,
    newBlocks: ["weight_grid", "bias", "dot"],
    showWeights: "edit",
    showThreshold: true,
    showBias: true,
    showLearningRate: false,
    showClassTabs: false,
    classLock: 0,
    resetWeightsOnRun: false,
    init: "zero",
    defaultSample: "plain",
    sampleSet: "detector",
    showCode: true,
    data: "full",
  },
  {
    id: "l3-neuron",
    level: 3,
    title: "One block for that idea",
    kicker: "A neuron",
    prompt:
      "The products, the sum, and the bias are one idea: z = weight grid · pixels + bias. The neuron block does that whole job. Rebuild the same three-way detector with neuron, the weight grid, bias, and all pixels. Keep a negative weight on the hat.",
    hint: "set score to (neuron (weight grid) (bias) on (all pixels)), then the same if score > threshold. Show code is a Python-like reading of the blocks. You cannot edit it.",
    palette: L3B,
    newBlocks: ["neuron"],
    showWeights: "edit",
    showThreshold: true,
    showBias: true,
    showLearningRate: false,
    showClassTabs: false,
    classLock: 0,
    resetWeightsOnRun: false,
    init: "copy",
    copyFrom: "l3-negative",
    defaultSample: "plain",
    sampleSet: "detector",
    showCode: true,
    data: "full",
  },
  {
    id: "l3-layer",
    level: 3,
    title: "Ten votes",
    kicker: "Ten detectors",
    prompt:
      "One detector can only answer yes or no, such as whether the picture is a 1. This challenge asks for ten detectors, one for each digit, and a vote among them. The for each class block visits every digit from 0 through 9. On each visit, the weight grid is that digit’s stencil, and the bias belongs to that digit. Add the neuron’s score for all pixels onto the list called scores. When every digit has a score, softmax turns those scores into shares of one whole. Output then reports the digit chosen by pick max, which is the highest share. The ten weight grids are already given. You do not draw them in this challenge. Finding those weights is Level 4’s job. After the vote works, look at a 4 and a 9. They share a tall side, so two bars light up, and the taller one wins.",
    hint: "Inside for each class, use change scores by with the neuron block. Give that neuron the weight grid, the bias, and all pixels. After the loop, set probs to the softmax of scores, and output the pick max of those shares. The shares pick the same winner as the raw scores, and they also show the close second.",
    palette: L3C,
    newBlocks: ["for_each_class", "softmax", "pick_max"],
    showWeights: "edit",
    showThreshold: false,
    showBias: true,
    showLearningRate: false,
    showClassTabs: true,
    classLock: null,
    resetWeightsOnRun: false,
    init: "prototype",
    defaultSample: "digit-4",
    sampleSet: "digits",
    showCode: true,
    data: "full",
  },
  {
    id: "l4-nudge",
    level: 4,
    title: "Push one weight by hand",
    kicker: "A single step",
    prompt:
      "The weights are flat, so every digit looks equally likely. This picture is a 1, and row 3, column 3 is ink. Nudge class 1’s weight there by learning rate × that pixel × (target − prediction). Target is 1 for the correct digit and 0 for the others. Prediction is the chance the model currently gives that class. Show the error before and after. Smaller means less wrong.",
    hint: "The nudge block’s row and column start at 3. Fill its slot with learning rate × (pixel at row 3 col 3) × (target − prediction). Learning rate starts at 1 so one push is visible on the chance.",
    palette: L4A,
    newBlocks: ["label", "prediction", "target", "sub", "learning_rate", "nudge_at", "error_of"],
    showWeights: "watch",
    showThreshold: false,
    showBias: false,
    showLearningRate: true,
    showClassTabs: true,
    classLock: 1,
    resetWeightsOnRun: true,
    init: "zero",
    defaultSample: "digit-1",
    sampleSet: "digits",
    showCode: true,
    data: "full",
  },
  {
    id: "l4-loop",
    level: 4,
    title: "The same push, every weight",
    kicker: "By hand, then again",
    prompt:
      "One cell was the whole rule. Repeat it. Twenty times: for each weight in the weight grid, nudge weight by learning rate × this pixel × (target − prediction). Inside that loop, this pixel is the cell lined up with the weight. Watch the curve. When the error falls, the pane names the walk: gradient descent.",
    hint: "repeat 20 times, and inside it: for each weight in (weight grid), with nudge weight by (learning rate × this pixel × (target − prediction)). Only this digit’s grid is in the loop. Raising its lit pixels still makes the correct class more likely.",
    palette: L4B,
    newBlocks: ["repeat_n", "for_each_weight", "nudge_by"],
    showWeights: "watch",
    showThreshold: false,
    showBias: false,
    showLearningRate: true,
    showClassTabs: true,
    classLock: 1,
    resetWeightsOnRun: true,
    init: "zero",
    defaultSample: "digit-1",
    sampleSet: "digits",
    showCode: true,
    data: "full",
  },
  {
    id: "l4-improve",
    level: 4,
    title: "Pack the walk into a block",
    kicker: "Improve",
    prompt:
      "You already wrote the rule. improve model for 20 steps does those nudges for you, on this labeled picture. It also pushes the other classes, and the bias, by the same target − prediction idea. It is not a new trick. Run it from a fresh grid and watch the error fall.",
    hint: "One block is enough: improve model for 20 steps. Check always starts from flat weights, so the curve replays the same downhill walk.",
    palette: L4C,
    newBlocks: ["improve"],
    showWeights: "watch",
    showThreshold: false,
    showBias: false,
    showLearningRate: true,
    showClassTabs: true,
    classLock: 1,
    resetWeightsOnRun: true,
    init: "zero",
    defaultSample: "digit-1",
    sampleSet: "digits",
    showCode: true,
    data: "full",
  },
  {
    id: "l5-split",
    level: 5,
    title: "Two piles",
    kicker: "Before any learning",
    prompt:
      "A model should be graded on pictures it did not practice on. Split data into train 80%, then show train vs test. Nothing has been learned. Flat weights make every digit look the same, so the machine answers 0.",
    hint: "split (data) into train 80%, then show train vs test. data is the shelf of labeled digits. Training set and test set are the two piles after the split.",
    palette: L5A,
    newBlocks: ["data", "training_set", "test_set", "split", "accuracy", "show_compare", "for_each_example"],
    showWeights: "watch",
    showThreshold: false,
    showBias: false,
    showLearningRate: false,
    showClassTabs: false,
    classLock: null,
    resetWeightsOnRun: true,
    init: "zero",
    defaultSample: "digit-0",
    sampleSet: "digits",
    showCode: true,
    data: "full",
  },
  {
    id: "l5-overfit",
    level: 5,
    title: "A perfect practice score",
    kicker: "Overfitting",
    prompt:
      "The practice pile is only three pictures: a 2, a 5, and an 8. The test pile is the rest of the shelf, and training is not allowed to look at it. Train until the practice pile is perfect, then show train vs test. When practice is perfect and fresh pictures are not, that gap is overfitting.",
    hint: "Do not split. The piles are already set. train for 12 epochs, then show train vs test. Learning rate can stay at 1.",
    palette: L5B,
    newBlocks: ["train_epochs"],
    showWeights: "watch",
    showThreshold: false,
    showBias: false,
    showLearningRate: true,
    showClassTabs: false,
    classLock: null,
    resetWeightsOnRun: true,
    init: "zero",
    defaultSample: "digit-2",
    sampleSet: "digits",
    showCode: true,
    data: "tiny",
  },
  {
    id: "l5-fair",
    level: 5,
    title: "A fairer shelf",
    kicker: "Generalization",
    prompt:
      "Put the big shelf back. Split off about 80% for training, train for several epochs, and show both bars again. The test bar should rise too. That is what a test pile is for: it tells you whether the weights learned the digits, or just three memorized pictures.",
    hint: "split (data) into train 80%, train for 12 epochs, show train vs test. Check starts from flat weights, so the script has to contain the split and the training.",
    palette: L5B,
    newBlocks: [],
    showWeights: "watch",
    showThreshold: false,
    showBias: false,
    showLearningRate: true,
    showClassTabs: true,
    classLock: null,
    resetWeightsOnRun: true,
    init: "zero",
    defaultSample: "digit-4",
    sampleSet: "digits",
    showCode: true,
    data: "full",
  },
  {
    id: "l6-split",
    level: 6,
    title: "Cut the sentence",
    kicker: "Word chips",
    prompt:
      "A picture was 25 numbers. A word will be 2 numbers. An id is only a name, not a size or an importance. The meaning lives in the embedding, the point you will draw next. Split “the cat sat on the mat” into word chips. Then show the id of the word at position 2. That word is cat. The same spelling always gets the same id, and the id of “the” is 0.",
    hint: "Set tokens to the split of the highlighted sentence. Then show the id of the token at position 2. Positions count from 1, the same way rows do.",
    palette: L6A,
    newBlocks: ["split_tokens", "token_at", "id_of", "vocabulary"],
    showWeights: "off",
    showThreshold: false,
    showBias: false,
    showLearningRate: false,
    showClassTabs: false,
    classLock: null,
    resetWeightsOnRun: false,
    init: "zero",
    defaultSample: "blank",
    sampleSet: "digits",
    showCode: true,
    data: "full",
    defaultSentence: "the cat sat on the mat",
  },
  {
    id: "l6-map",
    level: 6,
    title: "Neighbors on a map",
    kicker: "Two numbers",
    prompt:
      "Each word is a point on a flat map, with two numbers for its place. Show the row of the embedding table for cat. Then move cat’s point with the sliders. The dot on the map should move with you.",
    hint: "Cat’s id is 1. Show row 1 of the embedding table. Choose cat under the map, then move the sliders. The other words stay put.",
    palette: L6B,
    newBlocks: ["embedding_table", "row_of", "add_vectors", "last_token"],
    showWeights: "off",
    showThreshold: false,
    showBias: false,
    showLearningRate: false,
    showClassTabs: false,
    classLock: null,
    resetWeightsOnRun: false,
    init: "zero",
    defaultSample: "blank",
    sampleSet: "digits",
    showCode: true,
    data: "full",
    defaultSentence: "the cat sat on the mat",
  },
  {
    id: "l6-same",
    level: 6,
    title: "The same word, the same point",
    kicker: "One the",
    prompt:
      "Look up a row of the embedding table by the word’s id. Do that for both copies of “the” in “the cat sat on the mat”. They are the same word, so they land on the same point. The embed block is the shortcut for that lookup.",
    hint: "The first “the” is the token at position 1, and its id is 0. The other “the” is the token at position 5, and its id is also 0. Row 0 of the embedding table is one point, so both chips sit on it.",
    palette: L6C,
    newBlocks: ["embed"],
    showWeights: "off",
    showThreshold: false,
    showBias: false,
    showLearningRate: false,
    showClassTabs: false,
    classLock: null,
    resetWeightsOnRun: false,
    init: "zero",
    defaultSample: "blank",
    sampleSet: "digits",
    showCode: true,
    data: "full",
    defaultSentence: "the cat sat on the mat",
  },
  {
    id: "l7-on",
    level: 7,
    title: "Sometimes the last word is enough",
    kicker: "Next word",
    prompt:
      "Take the point for the last word of “the cat sat”. Ask for a score for every word that could come next, turn those scores into shares, and output the word with the highest share. In these three sentences, sat is followed by on.",
    hint: "Set context to the tokens of the highlighted sentence. Set x to the point for the last word of context. Set probs to the shares of the next-word scores from x. Output the word with the highest share.",
    palette: L7A,
    newBlocks: ["scores_for_next", "pick_next"],
    showWeights: "off",
    showThreshold: false,
    showBias: false,
    showLearningRate: false,
    showClassTabs: false,
    classLock: null,
    resetWeightsOnRun: false,
    init: "zero",
    defaultSample: "blank",
    sampleSet: "digits",
    showCode: true,
    data: "full",
    defaultSentence: "the cat sat",
  },
  {
    id: "l7-tie",
    level: 7,
    title: "This the is not enough",
    kicker: "A tie",
    prompt:
      "Now try “the cat sat on the”, and stop there. The last word is “the”. In this tiny shelf, “the” is followed by cat and also by mat. Looking only at this “the”, both next words look right. The bars should show that tie.",
    hint: "Use the same blocks as the last challenge, on the sentence that ends with “the”. The output should name the tie. It should not crown cat or mat.",
    palette: L7B,
    newBlocks: [],
    showWeights: "off",
    showThreshold: false,
    showBias: false,
    showLearningRate: false,
    showClassTabs: false,
    classLock: null,
    resetWeightsOnRun: false,
    init: "zero",
    defaultSample: "blank",
    sampleSet: "digits",
    showCode: true,
    data: "full",
    defaultSentence: "the cat sat on the",
  },
  {
    id: "l7-grow",
    level: 7,
    title: "Keep saying the next words",
    kicker: "One more word",
    prompt:
      "Start from “the cat” and keep sticking the guessed word onto the sentence. Generate repeats that guess. The sentence grows one word at a time. A wrong guess stays in the sentence, so later guesses can wander or loop.",
    hint: "Set context to the tokens of “the cat”. Then generate 4 tokens. Watch the chips grow. You can also append one word at a time if you want to see a single step.",
    palette: L7C,
    newBlocks: ["append_token", "sample_next", "generate"],
    showWeights: "off",
    showThreshold: false,
    showBias: false,
    showLearningRate: false,
    showClassTabs: false,
    classLock: null,
    resetWeightsOnRun: false,
    init: "zero",
    defaultSample: "blank",
    sampleSet: "digits",
    showCode: true,
    data: "full",
    defaultSentence: "the cat",
  },
  {
    id: "l8-hand",
    level: 8,
    title: "Look, match, copy",
    kicker: "Ribbons",
    prompt:
      "The last “the” in “the cat sat on the” cannot decide alone. Send a query from that “the”. Match it with the key of each earlier word. Turn the match scores into shares, and mix the values by those shares. Query means what I am looking for. Key means what I have. Value means what I pass along.",
    hint: "Set context to this sentence. Set q to the query of the last word of context. Inside “for each earlier token”, change matches by the match of q with the key of this token. Then click the empty script area so the next block sits after the loop. Set weights to the attention weights of q over matches. Set h to the weighted sum of values by those weights.",
    palette: L8A,
    newBlocks: ["query_of", "key_of", "value_of", "match", "attention_weights", "weighted_sum", "for_each_earlier", "this_token"],
    showWeights: "off",
    showThreshold: false,
    showBias: false,
    showLearningRate: false,
    showClassTabs: false,
    classLock: null,
    resetWeightsOnRun: false,
    init: "zero",
    defaultSample: "blank",
    sampleSet: "digits",
    showCode: true,
    data: "full",
    defaultSentence: "the cat sat on the",
  },
  {
    id: "l8-mat",
    level: 8,
    title: "Pick mat",
    kicker: "The shortcut",
    prompt:
      "The hand-built look is one idea, so it has a shortcut. Attend to the sentence for the last “the”, then predict the next word the way you did before. On “the cat sat on the”, the ribbons should sit on sat, on, and cat, and the next word should be mat.",
    hint: "Set h to attend to context for the last word. Set probs to the shares of the next-word scores from h. Output the word with the highest share.",
    palette: L8B,
    newBlocks: ["attend"],
    showWeights: "off",
    showThreshold: false,
    showBias: false,
    showLearningRate: false,
    showClassTabs: false,
    classLock: null,
    resetWeightsOnRun: false,
    init: "zero",
    defaultSample: "blank",
    sampleSet: "digits",
    showCode: true,
    data: "full",
    defaultSentence: "the cat sat on the",
  },
  {
    id: "l8-swap",
    level: 8,
    title: "Try a new sentence",
    kicker: "Not a fixed slot",
    prompt:
      "Switch the highlighted sentence to “the mat sat on the”. Use the same attend block and predict the next word. If the model were only peeking at a fixed position, this story would not change. It should lean toward cat. The left side shows a multiply only for the query of “the”. It does not compute the key and value of every word. The attention shares are the same softmax idea as Level 3, and they are computed from this sentence. Mixing the values by those shares is a weighted sum, like the neuron. The keys and values here are hand-built toys. A real model learns them.",
    hint: "Keep the same script as the last challenge. Select “the mat sat on the”. Read the note under the ribbons: the multiply is only the worked example for “the”.",
    palette: L8C,
    newBlocks: [],
    showWeights: "off",
    showThreshold: false,
    showBias: false,
    showLearningRate: false,
    showClassTabs: false,
    classLock: null,
    resetWeightsOnRun: false,
    init: "zero",
    defaultSample: "blank",
    sampleSet: "digits",
    showCode: true,
    data: "full",
    defaultSentence: "the mat sat on the",
    sentences: ["the cat sat on the", "the mat sat on the"],
    showProjection: true,
  },
  {
    id: "l9-scale",
    level: 9,
    title: "Same steps, much bigger",
    kicker: "Scale",
    prompt:
      "Your vocabulary has 5 words. A real model has thousands of words or pieces, and millions of parameters, sometimes hundreds of millions. Take the point for the last word of this sentence, then turn the next-word scores into shares. The left side marks “used now” on the steps in this run. The other labels say “already used,” because you met them in earlier levels.",
    hint: "Set x to the point for the last word of this sentence. Set probs to the shares of the next-word scores from x. Embed and softmax should be marked as used now.",
    palette: L9,
    newBlocks: [],
    showWeights: "off",
    showThreshold: false,
    showBias: false,
    showLearningRate: false,
    showClassTabs: false,
    classLock: null,
    resetWeightsOnRun: false,
    init: "zero",
    defaultSample: "blank",
    sampleSet: "digits",
    showCode: true,
    data: "full",
    defaultSentence: "the cat sat on the mat",
    lesson: "scale",
  },
  {
    id: "l9-train",
    level: 9,
    title: "Train once, then guess",
    kicker: "Two jobs",
    prompt:
      "Training is when a weight actually changes. After that, a chat is only guessing the next word, over and over. Run will first move one digit weight, then generate a few words from “the cat”. Guessing does not move that weight. In this game the word points, the scores, and the ribbons were set so the lesson is easy to see. In a real model those are learned.",
    hint: "Set context to the tokens of “the cat”. Then generate 4 tokens. Read the training number on the left before you watch the sentence grow.",
    palette: L9,
    newBlocks: [],
    showWeights: "off",
    showThreshold: false,
    showBias: false,
    showLearningRate: false,
    showClassTabs: false,
    classLock: null,
    resetWeightsOnRun: false,
    init: "zero",
    defaultSample: "blank",
    sampleSet: "digits",
    showCode: true,
    data: "full",
    defaultSentence: "the cat",
    lesson: "train",
  },
  {
    id: "l9-window",
    level: 9,
    title: "A window of words",
    kicker: "Context",
    prompt:
      "A context window is a list of tokens with a cutoff. This longer line still uses only the, cat, sat, on, and mat. The window keeps the last 4 words. Words that fall outside disappear, and attention cannot use them.",
    hint: "Set context to the highlighted sentence. Set h to attend to context for the last word. The left side crosses out whatever fell outside the window.",
    palette: L9,
    newBlocks: [],
    showWeights: "off",
    showThreshold: false,
    showBias: false,
    showLearningRate: false,
    showClassTabs: false,
    classLock: null,
    resetWeightsOnRun: false,
    init: "zero",
    defaultSample: "blank",
    sampleSet: "digits",
    showCode: true,
    data: "full",
    defaultSentence: "the cat sat on the mat the mat sat",
    lesson: "window",
    window: 4,
  },
  {
    id: "l9-guess",
    level: 9,
    title: "It still has to guess",
    kicker: "No I don’t know",
    prompt:
      "Bring back “the cat sat on the”. Cat and mat are tied, but the model has no button for “I don’t know.” It still has to say a next word. A confident guess, when the evidence is a tie, is the same shape as a fluent hallucination.",
    hint: "Use the same next-word blocks as Level 7, on the sentence that ends with “the”. The left side should name the tie, and then name the forced guess.",
    palette: L9,
    newBlocks: [],
    showWeights: "off",
    showThreshold: false,
    showBias: false,
    showLearningRate: false,
    showClassTabs: false,
    classLock: null,
    resetWeightsOnRun: false,
    init: "zero",
    defaultSample: "blank",
    sampleSet: "digits",
    showCode: true,
    data: "full",
    defaultSentence: "the cat sat on the",
    lesson: "guess",
  },
];

export function getChallenge(id: string): Challenge {
  const found = CHALLENGES.find((challenge) => challenge.id === id);
  if (!found) return CHALLENGES[0];
  return found;
}

export function isChallengeOpen(id: string, cleared: readonly string[], unlockAll: boolean): boolean {
  if (unlockAll) return true;
  const index = CHALLENGES.findIndex((challenge) => challenge.id === id);
  if (index <= 0) return true;
  return cleared.includes(CHALLENGES[index - 1].id);
}

export function initialModel(challenge: Challenge, models: Record<string, Model>): Model {
  if (challenge.init === "prototype") return prototypeModel(CANON);
  if (challenge.init === "copy" && challenge.copyFrom && models[challenge.copyFrom]) {
    return cloneModel(models[challenge.copyFrom]);
  }
  return zeroModel();
}

export function modelForRun(challenge: Challenge, draft: Model): Model {
  const model = cloneModel(draft);
  if (challenge.resetWeightsOnRun) {
    const fresh = challenge.init === "prototype" ? prototypeModel(CANON) : zeroModel();
    model.weights = fresh.weights;
    model.bias = fresh.bias.slice();
  }
  return model;
}

export function newBlockLine(challenge: Challenge): string {
  if (challenge.newBlocks.length === 0) return "";
  return challenge.newBlocks.map((type) => blockTitle(type)).join(" · ");
}

export type LanguageCheck = { sentence?: string; embeddings?: number[][] };

export function evaluateChallenge(
  id: string,
  script: BlockInstance[],
  model: Model,
  answer: string | null,
  language?: LanguageCheck,
): Verdict {
  switch (id) {
    case "l1-center":
      return evalCenter(script, model);
    case "l1-walk":
      return evalWalk(script, model);
    case "l1-ink":
      return evalInk(script, model, answer);
    case "l2-stem":
      return evalStem(script, model);
    case "l2-decide":
      return evalDecide(script, model);
    case "l2-weights":
      return evalWeights(script, model);
    case "l3-negative":
      return evalNegative(script, model, false);
    case "l3-neuron":
      return evalNegative(script, model, true);
    case "l3-layer":
      return evalLayer(script, model);
    case "l4-nudge":
      return evalNudge(script, model);
    case "l4-loop":
      return evalLoop(script, model);
    case "l4-improve":
      return evalImprove(script, model);
    case "l5-split":
      return evalSplit(script, model);
    case "l5-overfit":
      return evalOverfit(script, model);
    case "l5-fair":
      return evalFair(script, model);
    case "l6-split":
      return guard("the cat sat on the mat", script, language, () => evalSplitWords(script, model));
    case "l6-map":
      return guard("the cat sat on the mat", script, language, () => evalMoveCat(script, model, language?.embeddings));
    case "l6-same":
      return guard("the cat sat on the mat", script, language, () => evalSameThe(script, model));
    case "l7-on":
      return guard("the cat sat", script, language, () => evalPredictOn(script, model));
    case "l7-tie":
      return guard("the cat sat on the", script, language, () => evalTheTie(script, model));
    case "l7-grow":
      return guard("the cat", script, language, () => evalGrow(script, model));
    case "l8-hand":
      return guard("the cat sat on the", script, language, () => evalRibbons(script, model));
    case "l8-mat":
      return guard("the cat sat on the", script, language, () => evalMat(script, model));
    case "l8-swap":
      return guard("the mat sat on the", script, language, () => evalSwap(script, model));
    case "l9-scale":
      return guard("the cat sat on the mat", script, language, () => evalScale(script, model));
    case "l9-train":
      return guard("the cat", script, language, () => evalTrainOnce(script, model));
    case "l9-window":
      return guard("the cat sat on the mat the mat sat", script, language, () => evalWindow(script, model));
    case "l9-guess":
      return guard("the cat sat on the", script, language, () => evalMustGuess(script, model));
    default:
      return { pass: false, message: "That challenge is missing.", frames: [] };
  }
}

function guard(expected: string, script: BlockInstance[], language: LanguageCheck | undefined, run: () => Verdict): Verdict {
  const issue = sentenceIssue(script, language?.sentence, expected);
  if (issue) return fail(issue, []);
  return run();
}

function typedSplit(script: BlockInstance[]): string | null {
  let typed: string | null = null;
  walk(script, (block) => {
    if (block.type !== "split_tokens" || block.inputs.text) return;
    const text = (block.literals.text ?? "").trim();
    if (text) typed = text;
  });
  return typed;
}

function sentenceIssue(script: BlockInstance[], chosen: string | undefined, expected: string): string | null {
  const heard = typedSplit(script) ?? (chosen ?? "").trim();
  if (!heard || heard === expected) return null;
  return `This challenge uses “${expected}”. This run is using “${heard}”. Change the sentence. The blocks can stay.`;
}

function evalCenter(script: BlockInstance[], model: Model): Verdict {
  const result = run(script, model, CANON[1], 1);
  if (result.error) return fail(result.error, result.frames);
  let pointed = false;
  walk(script, (block) => {
    if (block.type === "pixel_at" && block.fields.row === "3" && block.fields.col === "3") pointed = true;
  });
  if (!pointed) {
    return fail("Point a pixel block at row 3, column 3. A typed number does not light the cell.", result.frames);
  }
  const center = CANON[1][2][2];
  if (!result.shows.includes(center)) {
    return fail(
      `Row 3, column 3 is ${center === 1 ? "ink (1)" : "empty (0)"}. Show that pixel.`,
      result.frames,
    );
  }
  return pass(
    "The middle cell is ink. One number, read on purpose. A picture on this grid is 25 of those numbers.",
    result.frames,
  );
}

function evalWalk(script: BlockInstance[], model: Model): Verdict {
  const result = run(script, model, CANON[1], 1);
  if (result.error) return fail(result.error, result.frames);
  if (!loopShows(script, "this_pixel")) {
    return fail("Put show this pixel inside for each pixel. The loop should be what walks the grid.", result.frames);
  }
  const flat = flattenGrid(CANON[1]);
  const matches =
    result.shows.length === flat.length && result.shows.every((value, index) => value === flat[index]);
  if (!matches) {
    return fail(
      `The run showed ${result.shows.length} numbers. The loop should show this pixel once per cell, 25 numbers, and nothing else.`,
      result.frames,
    );
  }
  return pass("You walked the whole vector, cell by cell. all pixels will hand you that same list in one block.", result.frames);
}

function evalInk(script: BlockInstance[], model: Model, answer: string | null): Verdict {
  const digit1 = run(script, model, CANON[1], 1);
  const digit8 = run(script, model, CANON[8], 8);
  const frames = stitch([
    { title: "Digit 1", result: digit1, pixels: CANON[1] },
    { title: "Digit 8", result: digit8, pixels: CANON[8] },
  ]);
  if (digit1.error) return fail(digit1.error, frames);
  if (digit8.error) return fail(digit8.error, frames);
  if (!hasType(script, "sum_of") || !hasType(script, "all_pixels")) {
    return fail("Use sum of all pixels. The loop still works, but this challenge is the shortcut block.", frames);
  }
  const ink1 = sum(flattenGrid(CANON[1]));
  const ink8 = sum(flattenGrid(CANON[8]));
  if (!digit1.shows.includes(ink1) || !digit8.shows.includes(ink8)) {
    return fail(
      `Show the sum of all pixels. A 1 adds to ${ink1}. An 8 adds to ${ink8}.`,
      frames,
    );
  }
  if (answer !== "8") {
    return fail(
      `The sums are ${ink1} for the 1 and ${ink8} for the 8. Pick which digit lights more cells, then check again.`,
      frames,
    );
  }
  return pass(
    `A 1 lights ${ink1} cells. An 8 lights ${ink8}. The total already separates some digits, and it collapses as soon as two digits use the same amount of ink.`,
    frames,
  );
}

function evalStem(script: BlockInstance[], model: Model): Verdict {
  const result = run(script, model, CANON[1], 1);
  if (result.error) return fail(result.error, result.frames);
  if (!setsScoreToZero(script)) {
    return fail("Start with set score to 0, so the total does not depend on an old value.", result.frames);
  }
  const adds = new Set<string>();
  walk(script, (block) => {
    if (block.type === "add_pixel") adds.add(`${block.fields.row},${block.fields.col}`);
  });
  const missing = ["1,3", "2,3", "3,3", "4,3", "5,3"].filter((key) => !adds.has(key));
  if (missing.length > 0) {
    return fail("Add every cell of column 3: rows 1, 2, 3, 4, and 5. One block per cell.", result.frames);
  }
  const last = result.shows[result.shows.length - 1];
  if (last !== 5) {
    return fail(
      last == null
        ? "Show the score after the five adds."
        : `The score was ${last}. Column 3 of this 1 is five ink cells, so the score should be 5. Extra lit cells will raise it.`,
      result.frames,
    );
  }
  return pass("You added the stem by hand. The score is 5 because every cell in column 3 is ink.", result.frames);
}

function evalDecide(script: BlockInstance[], model: Model): Verdict {
  if (!hasType(script, "if_else") || !hasType(script, "threshold") || !hasType(script, "output")) {
    return fail("Use if score > threshold, then output 1, else output not 1.", []);
  }
  return judgeDigits(
    script,
    model,
    [
      { name: "digit 1", pixels: CANON[1], want: "1" },
      { name: "digit 7", pixels: CANON[7], want: "not 1" },
      { name: "digit 4", pixels: CANON[4], want: "not 1" },
    ],
    "Only the 1 clears a threshold of 3 when you count column 3. A 7 and a 4 have shorter stems there.",
    "The stem is a detector now: a score, a cutoff, and two answers.",
  );
}

function evalWeights(script: BlockInstance[], model: Model): Verdict {
  if (!hasType(script, "for_each_pixel") || !hasType(script, "mul") || !hasType(script, "weight")) {
    return fail("Use the loop. change score by this pixel × weight. The five add-pixel blocks were the hand version.", []);
  }
  const cases = [
    { name: "digit 1", pixels: CANON[1], want: "1" },
    { name: "digit 7", pixels: CANON[7], want: "not 1" },
    { name: "digit 4", pixels: CANON[4], want: "not 1" },
  ];
  const judged = judgeDigits(
    script,
    model,
    cases,
    "Paint column 3 with weight 1 and leave the other weights at 0. Threshold 3 still works: the 1 scores 5, the 7 scores 3, the 4 scores 1.",
    "The loop plus a weight replaced five hand-written adds. Next, a negative weight will matter.",
  );
  if (!judged.pass) return judged;
  if (classifies(script, zeroWeights(model), cases)) {
    return fail("The weights are not actually deciding. Wiping the grid left the answers unchanged.", judged.frames);
  }
  return judged;
}

function evalNegative(script: BlockInstance[], model: Model, useNeuron: boolean): Verdict {
  const cases = [
    { name: "plain 1", pixels: PLAIN_STEM, want: "1" },
    { name: "hatted stem", pixels: HATTED, want: "not 1" },
    { name: "digit 7", pixels: CANON[7], want: "not 1" },
  ];
  if (useNeuron) {
    if (!hasType(script, "neuron")) {
      return fail("Use the neuron block. It is the dot product, the sum, and the bias in one piece.", []);
    }
  } else if (!hasType(script, "dot") || !hasType(script, "weight_grid")) {
    return fail("Build the score with the dot product of all pixels and the weight grid.", []);
  }
  const judged = judgeDigits(
    script,
    model,
    cases,
    useNeuron
      ? "Keep a negative weight on the hat. The neuron should still accept only the plain stem."
      : "The hatted stem contains the whole plain 1, plus extra ink. With only positive weights that extra ink can only raise the score. Put a negative weight on a hat pixel, such as the top corners.",
    useNeuron
      ? "The neuron block is the weighted sum you just built. Next you will line up ten of them."
      : "A negative weight is a vote against ink. The hat is evidence against “this is a 1.”",
  );
  if (!judged.pass) return judged;
  if (!hasNegativeWeight(model, 0)) {
    return fail(
      "The answers came out right, but no weight is negative. This challenge wants a weight below zero on the hat. Positive weights cannot prefer a picture over another picture that contains all of its ink.",
      judged.frames,
    );
  }
  if (classifies(script, zeroWeights(model), cases)) {
    return fail("The weight grid is not what decides. Wiping every weight left the answers the same.", judged.frames);
  }
  const probe = run(script, model, PLAIN_STEM, 1, { selectedClass: 0 });
  if (useNeuron && !probe.frames.some((frame) => frame.op === "neuron" || frame.op === "neuron-done")) {
    return fail("The neuron block has to actually run. Drop it into the score, then use that score in the if.", probe.frames);
  }
  return judged;
}

function evalLayer(script: BlockInstance[], model: Model): Verdict {
  const misses: string[] = [];
  let correct = 0;
  let playback: Frame[] = [];
  let failure = "";
  for (let digit = 0; digit < 10; digit += 1) {
    const result = run(script, model, CANON[digit], digit);
    if (result.error && !failure) failure = result.error;
    if (normOut(result.output) === String(digit)) correct += 1;
    else misses.push(`${digit} (said ${result.output ?? "nothing"})`);
    if (digit === 4) playback = result.frames;
  }
  if (failure) return fail(failure, playback);
  if (!playback.some((frame) => frame.op === "softmax")) {
    return fail(
      "Run softmax on the ten scores, then pick max of those shares. The winner matches pick max of the raw scores; the shares show the near misses.",
      playback,
    );
  }
  if (!hasType(script, "for_each_class") || !hasType(script, "neuron") || !hasType(script, "pick_max")) {
    return fail(
      "Use for each class, a neuron on that class’s weight grid, softmax, and pick max.",
      playback,
    );
  }
  if (correct < 8) {
    return fail(
      `The stencils got ${correct} of the 10 clean digits. Missed ${misses.join(", ")}. Inside the class loop, change scores by the neuron. After the loop, set probs to softmax of scores and output pick max of probs.`,
      playback,
    );
  }
  const seen = forward(model, CANON[4]);
  const order = seen.probs
    .map((prob, index) => ({ index, prob }))
    .sort((a, b) => b.prob - a.prob);
  const [first, second] = order;
  return pass(
    `Clean digits correct: ${correct} of 10. On a 4, the top share is digit ${first.index} (${formatPct(first.prob)}) and the runner-up is digit ${second.index} (${formatPct(second.prob)}). A 4 and a 9 share a tall side, so the second bar is the interesting one. Open Show code to read the same blocks as Python-like text.`,
    playback,
  );
}

function evalNudge(script: BlockInstance[], model: Model): Verdict {
  const before = crossEntropy(forward(model, CANON[1]).probs, 1);
  const result = run(script, model, CANON[1], 1, { selectedClass: 1 });
  if (result.error) return fail(result.error, result.frames);
  const nudges = collect(script, "nudge_at");
  if (nudges.length === 0) {
    return fail("Use nudge weight at row, col, of class. The sliders are not the program.", result.frames);
  }
  if (!nudges.some((block) => formulaIn(block, "n"))) {
    return fail(
      "Fill the nudge with learning rate × pixel × (target − prediction). Target minus prediction, in that order.",
      result.frames,
    );
  }
  const center = result.model.weights[1][2][2];
  if (!(center > 1e-6)) {
    return fail(
      "Class 1’s center weight should move up. Row 3, column 3 is ink on this 1, and the target is above the prediction, so the step is positive.",
      result.frames,
    );
  }
  if (result.finalError == null || !(result.finalError < before - 1e-4)) {
    return fail(
      "The error did not fall. Check the sign: target − prediction. A backward subtraction pushes the weight the wrong way.",
      result.frames,
    );
  }
  const chance = result.finalChance ?? 0;
  return pass(
    `The center weight is now ${center.toFixed(2)}. The chance this is a 1 moved up to ${formatPct(chance)}. One lit pixel, one push, less wrong. Doing that for every weight is the learning rule.`,
    result.frames,
  );
}

function evalLoop(script: BlockInstance[], model: Model): Verdict {
  const before = crossEntropy(forward(model, CANON[1]).probs, 1);
  const result = run(script, model, CANON[1], 1, { selectedClass: 1 });
  if (result.error) return fail(result.error, result.frames);
  if (!hasType(script, "repeat_n") || !hasType(script, "for_each_weight") || !hasType(script, "nudge_by")) {
    return fail("Use repeat, for each weight in the weight grid, and nudge weight by the formula.", result.frames);
  }
  const nudges = collect(script, "nudge_by");
  if (!nudges.some((block) => formulaIn(block, "n"))) {
    return fail(
      "Inside the weight loop, nudge by learning rate × this pixel × (target − prediction).",
      result.frames,
    );
  }
  if (result.finalError == null || !(result.finalError < before - 0.4)) {
    return fail(
      `The error only moved from ${before.toFixed(2)} to ${(result.finalError ?? before).toFixed(2)}. Repeat the sweep about 20 times, with learning rate near 1.`,
      result.frames,
    );
  }
  return pass(
    `Error went from ${before.toFixed(2)} to ${result.finalError.toFixed(2)}. You wrote the update by hand. When it falls, the name for that walk is gradient descent.`,
    result.frames,
  );
}

function evalImprove(script: BlockInstance[], model: Model): Verdict {
  const before = crossEntropy(forward(model, CANON[1]).probs, 1);
  const result = run(script, model, CANON[1], 1, { selectedClass: 1 });
  if (result.error) return fail(result.error, result.frames);
  const blocks = collect(script, "improve");
  if (blocks.length === 0) return fail("Use improve model for N steps. That block is your loop, packed up.", result.frames);
  const steps = Math.round(Number(blocks[0].fields.n));
  if (!Number.isFinite(steps) || steps < 10) {
    return fail("Give it at least 10 steps so the curve has time to fall.", result.frames);
  }
  if (result.finalError == null || !(result.finalError < before * 0.5)) {
    return fail(
      `The error went from ${before.toFixed(2)} to ${(result.finalError ?? before).toFixed(2)}. That is not a clear downhill. Try 20 steps and a learning rate around 1.`,
      result.frames,
    );
  }
  if (!result.frames.some((frame) => frame.formal === "gradient descent")) {
    return fail("The run should show the error falling. That falling walk is gradient descent.", result.frames);
  }
  return pass(
    `Error went from ${before.toFixed(2)} to ${result.finalError.toFixed(2)}. improve did the nudges you already know how to write. The formal name is gradient descent.`,
    result.frames,
  );
}

function evalSplit(script: BlockInstance[], model: Model): Verdict {
  const result = run(script, model, CANON[0], 0);
  if (result.error) return fail(result.error, result.frames);
  if (!hasType(script, "split") || !hasType(script, "show_compare")) {
    return fail("Split data into train 80%, then show train vs test.", result.frames);
  }
  if (!result.frames.some((frame) => frame.op === "bars")) {
    return fail("show train vs test has to run after the split, so both bars get numbers.", result.frames);
  }
  const train = result.trainAcc ?? 0;
  const test = result.testAcc ?? 0;
  return pass(
    `Training accuracy ${formatPct(train)}. Test accuracy ${formatPct(test)}. With flat weights the machine answers 0 for every picture, so both bars are just “how much of this pile is the digit 0.” Nothing has been learned yet.`,
    result.frames,
  );
}

function evalOverfit(script: BlockInstance[], model: Model): Verdict {
  if (hasType(script, "split")) {
    return fail("Leave the piles as they are. This test shelf is already set aside. Split is for the full shelf, in the next challenge.", []);
  }
  const result = run(script, model, CANON[2], 2, {
    library: tinyTrain(library),
    train: tinyTrain(library),
    test: heldOutShelf(library),
  });
  if (result.error) return fail(result.error, result.frames);
  if (!hasType(script, "train_epochs") || !hasType(script, "show_compare")) {
    return fail("Train for a dozen epochs, then show train vs test. Do not split.", result.frames);
  }
  const train = result.trainAcc ?? 0;
  const test = result.testAcc ?? 0;
  if (train < 0.99 || test > train - 0.25) {
    return fail(
      `Practice accuracy ${formatPct(train)}, test accuracy ${formatPct(test)}. Train longer on the three pictures until practice is perfect and the test bar is clearly lower. Learning rate near 1, about 12 epochs.`,
      result.frames,
    );
  }
  return pass(
    `Practice accuracy ${formatPct(train)}. Test accuracy ${formatPct(test)}. It can recite the three pictures it studied. The rest of the shelf was never in the nudges. That gap is overfitting.`,
    result.frames,
  );
}

function evalFair(script: BlockInstance[], model: Model): Verdict {
  const result = run(script, model, CANON[4], 4);
  if (result.error) return fail(result.error, result.frames);
  if (!hasType(script, "split") || !hasType(script, "train_epochs") || !hasType(script, "show_compare")) {
    return fail("Split data into train 80%, train for several epochs, then show train vs test.", result.frames);
  }
  const train = result.trainAcc ?? 0;
  const test = result.testAcc ?? 0;
  if (train < 0.75 || test < 0.55) {
    return fail(
      `Practice accuracy ${formatPct(train)}, test accuracy ${formatPct(test)}. The test bar should climb too. Use the full shelf, a split near 80%, and about 12 epochs at learning rate 1.`,
      result.frames,
    );
  }
  return pass(
    `Practice accuracy ${formatPct(train)}. Test accuracy ${formatPct(test)}. The test pictures were held out of the nudges, and the model still reads a lot of them. That is the difference between three memorized drawings and a shelf of digits.`,
    result.frames,
  );
}

type Case = { name: string; pixels: number[][]; want: string };

function judgeDigits(
  script: BlockInstance[],
  model: Model,
  cases: Case[],
  failHint: string,
  success: string,
): Verdict {
  const parts = cases.map((item) => ({
    title: item.name,
    pixels: item.pixels,
    result: run(script, model, item.pixels, null, { selectedClass: 0 }),
    want: item.want,
  }));
  const frames = stitch(parts.map((part) => ({ title: part.title, result: part.result, pixels: part.pixels })));
  for (const part of parts) {
    if (part.result.error) return fail(`${part.title}: ${part.result.error}`, frames);
    if (normOut(part.result.output) !== part.want) {
      return fail(
        `On the ${part.title} the program said “${part.result.output ?? "nothing"}”. It should say “${part.want}”. ${failHint}`,
        frames,
      );
    }
  }
  return pass(success, frames);
}

function classifies(script: BlockInstance[], model: Model, cases: Case[]): boolean {
  return cases.every((item) => {
    const result = run(script, model, item.pixels, null, { selectedClass: 0 });
    return !result.error && normOut(result.output) === item.want;
  });
}

function run(
  script: BlockInstance[],
  model: Model,
  pixels: number[][],
  label: number | null,
  extra?: Partial<RunOptions>,
): RunResult {
  return runProgram(script, {
    pixels,
    label,
    model,
    selectedClass: 0,
    library,
    train: null,
    test: null,
    ...extra,
  });
}

function evalSplitWords(script: BlockInstance[], model: Model): Verdict {
  const result = run(script, model, CANON[0], null, { sentence: "the cat sat on the mat" });
  if (result.error) return fail(result.error, result.frames);
  if (!hasType(script, "split_tokens") || !hasType(script, "id_of") || !hasType(script, "token_at")) {
    return fail("Split the sentence into tokens, then show the id of token at 2.", result.frames);
  }
  if (!result.shows.includes(1)) {
    return fail("Position 2 is cat, and cat’s id is 1. the is 0, sat is 2, on is 3, and mat is 4.", result.frames);
  }
  const chips = result.frames.find((frame) => (frame.tokens?.length ?? 0) >= 6);
  if (!chips) return fail("The left side should show six word chips for the cat sat on the mat.", result.frames);
  return pass("Six chips, and cat’s id is 1. A sentence is now a list of words the machine can point at.", result.frames);
}

function evalMoveCat(script: BlockInstance[], model: Model, embeddings?: number[][]): Verdict {
  const points = embeddings ?? DEFAULT_POINTS;
  const result = run(script, model, CANON[0], null, { sentence: "the cat sat on the mat", embeddings: points });
  if (result.error) return fail(result.error, result.frames);
  if (!hasType(script, "embedding_table") && !hasType(script, "row_of") && !hasType(script, "embed")) {
    return fail("Show a row of the embedding table so the map has a reason to draw the points.", result.frames);
  }
  const moved = Math.hypot(points[1][0] - DEFAULT_POINTS[1][0], points[1][1] - DEFAULT_POINTS[1][1]);
  if (moved < 0.25) {
    return fail("Cat is still on its starting dot. Move cat with the sliders, then run again.", result.frames);
  }
  return pass("Cat’s point moved, and the other words stayed. A word is two numbers and a place on the map.", result.frames);
}

function evalSameThe(script: BlockInstance[], model: Model): Verdict {
  const result = run(script, model, CANON[0], null, { sentence: "the cat sat on the mat" });
  if (result.error) return fail(result.error, result.frames);
  const usesTable = hasType(script, "row_of") && hasType(script, "embedding_table");
  const usesEmbed = hasType(script, "embed");
  if (!usesTable && !usesEmbed) {
    return fail("Look up row 0 of the embedding table. Both copies of “the” have id 0, so they share that point.", result.frames);
  }
  if (!usesTable) {
    return fail("Look the row up by hand first: row 0 of the embedding table. Embed is the shortcut you unlock once that lookup is in the script.", result.frames);
  }
  const tokens = tokenize("the cat sat on the mat");
  if (tokens[0].id !== tokens[4].id) return fail("The two thes should share an id.", result.frames);
  return pass("Both thes have id 0, so they sit on one point. embed is that lookup packed into one block.", result.frames);
}

function evalPredictOn(script: BlockInstance[], model: Model): Verdict {
  const result = run(script, model, CANON[0], null, { sentence: "the cat sat" });
  if (result.error) return fail(result.error, result.frames);
  if (normOut(result.output) !== "on") {
    return fail(`The next word after the cat sat should be on. The program said “${result.output ?? "nothing"}”.`, result.frames);
  }
  return pass("Sat is followed by on in this shelf, and the last word was enough to say so.", result.frames);
}

function evalTheTie(script: BlockInstance[], model: Model): Verdict {
  const result = run(script, model, CANON[0], null, { sentence: "the cat sat on the" });
  if (result.error) return fail(result.error, result.frames);
  const probs = result.frames.map((frame) => frame.wordProbs).filter((row): row is number[] => Array.isArray(row) && row.length === 5).at(-1);
  if (!probs) return fail("Ask for the next-word scores from the point for the last the, then look at the bars.", result.frames);
  const cat = probs[1];
  const mat = probs[4];
  if (cat < 0.25 || mat < 0.25 || Math.abs(cat - mat) > 0.08) {
    return fail("Looking only at this the, cat and mat should both look like fair next words. The bars are not showing that tie.", result.frames);
  }
  if (normOut(result.output) === "cat" || normOut(result.output) === "mat") {
    return fail("Cat and mat are tied. The output should not pretend one of them already won.", result.frames);
  }
  if (hasType(script, "pick_next") && !result.frames.some((frame) => frame.tieWords?.includes("cat") && frame.tieWords?.includes("mat"))) {
    return fail("The pick should report the tie, not a single winner.", result.frames);
  }
  return pass("This the cannot choose. Cat and mat are both fair next words. The model needs to look at more than the last word.", result.frames);
}

function evalScale(script: BlockInstance[], model: Model): Verdict {
  const result = run(script, model, CANON[0], null, { sentence: "the cat sat on the mat", lesson: "scale" });
  if (result.error) return fail(result.error, result.frames);
  if (!hasType(script, "embed") && !hasType(script, "scores_for_next")) {
    return fail("Use the point for a word, then the next-word scores. Those are the same steps a bigger model still uses.", result.frames);
  }
  const lit = result.frames.flatMap((frame) => frame.lesson?.lit ?? []);
  if (!lit.includes("embed") || !lit.includes("softmax")) {
    return fail("The left side should light the point lookup and the shares. Run both steps.", result.frames);
  }
  return pass("Five words here. Thousands of words, and millions of parameters, in a real model. The steps are the same.", result.frames);
}

function evalTrainOnce(script: BlockInstance[], model: Model): Verdict {
  const result = run(script, model, CANON[0], null, { sentence: "the cat", lesson: "train" });
  if (result.error) return fail(result.error, result.frames);
  if (!hasType(script, "generate")) return fail("Generate the next words. Training already happened. Chatting only guesses.", result.frames);
  const grew = result.frames.some((frame) => (frame.tokens?.length ?? 0) > 2 && frame.op === "generate");
  if (!grew) return fail("The sentence should grow. Generate a few tokens from the cat.", result.frames);
  const honest = result.frames.some((frame) => frame.note.includes("set so the lesson is easy to see"));
  if (!honest) return fail("The left side should say that the points in this game were set for the lesson, and that a real model learns them.", result.frames);
  const trained = result.frames.some((frame) => frame.text.includes("Training moved"));
  if (!trained) return fail("The left side should show one weight change before the sentence grows.", result.frames);
  return pass("Training changes the numbers. After that, the model only guesses the next word. In this game those numbers were set so you could see the lesson.", result.frames);
}

function evalWindow(script: BlockInstance[], model: Model): Verdict {
  const sentence = "the cat sat on the mat the mat sat";
  const result = run(script, model, CANON[0], null, { sentence, lesson: "window", window: 4 });
  if (result.error) return fail(result.error, result.frames);
  if (!hasType(script, "attend")) return fail("Attend to the sentence. The window should hide the words that fell off the front.", result.frames);
  const dropped = result.frames.map((frame) => frame.lesson?.dropped ?? []).find((words) => words.length > 0);
  if (!dropped) return fail("Some words should fall outside the window. The left side should cross them out.", result.frames);
  const ribbons = result.frames.flatMap((frame) => frame.ribbons ?? []);
  const droppedAt = new Set(dropped.map((token) => token.at));
  if (ribbons.some((ribbon) => droppedAt.has(ribbon.from))) {
    return fail("A ribbon reached a word outside the window. Those words are gone.", result.frames);
  }
  return pass("The window kept the last 4 words. The earlier words disappeared, so attention could not use them.", result.frames);
}

function evalMustGuess(script: BlockInstance[], model: Model): Verdict {
  const result = run(script, model, CANON[0], null, { sentence: "the cat sat on the", lesson: "guess" });
  if (result.error) return fail(result.error, result.frames);
  if (normOut(result.output) === "cat" || normOut(result.output) === "mat") {
    return fail("Do not crown cat or mat. The evidence is a tie, even though a model still has to say a word.", result.frames);
  }
  const named = result.frames.some((frame) => frame.text.toLowerCase().includes("hallucination") && frame.tieWords?.includes("cat") && frame.tieWords?.includes("mat"));
  if (!named) return fail("Show the tie, and name the forced guess. That is the same shape as a fluent hallucination.", result.frames);
  return pass("Cat and mat are tied, and the model still has to say a word. A fluent answer is not the same as knowing.", result.frames);
}

function evalGrow(script: BlockInstance[], model: Model): Verdict {
  const result = run(script, model, CANON[0], null, { sentence: "the cat" });
  if (result.error) return fail(result.error, result.frames);
  if (!hasType(script, "generate") && !hasType(script, "append_token")) {
    return fail("Use generate, or append the next word onto the sentence yourself.", result.frames);
  }
  const grew = result.frames.some((frame) => (frame.tokens?.length ?? 0) > 2 && frame.op !== "vocab");
  if (!grew) return fail("The sentence should grow past the cat. Generate a few tokens and watch the chips.", result.frames);
  return pass("The sentence grew one word at a time. A guess that sticks around can tug the next guess off course.", result.frames);
}

function evalRibbons(script: BlockInstance[], model: Model): Verdict {
  const result = run(script, model, CANON[0], null, { sentence: "the cat sat on the" });
  if (result.error) return fail(result.error, result.frames);
  if (!hasType(script, "for_each_earlier") || !hasType(script, "match") || !hasType(script, "query_of")) {
    return fail("Build it by hand: a query from the last the, a match with each earlier key, then a mix of the values.", result.frames);
  }
  const ribbons = result.frames.flatMap((frame) => frame.ribbons ?? []);
  if (ribbons.length < 3) return fail("The left side should draw a ribbon to each earlier word.", result.frames);
  return pass("Ribbons of different thickness connect the last the to the earlier words. Query, key, and value are the three jobs in that look.", result.frames);
}

function evalMat(script: BlockInstance[], model: Model): Verdict {
  const result = run(script, model, CANON[0], null, { sentence: "the cat sat on the" });
  if (result.error) return fail(result.error, result.frames);
  if (!hasType(script, "attend")) return fail("Use attend to context for the last token, then predict the next word from that mix.", result.frames);
  if (normOut(result.output) !== "mat") {
    return fail(`After attention, the next word should be mat. The program said “${result.output ?? "nothing"}”.`, result.frames);
  }
  return pass("The ribbons sit on sat, on, and cat, and the next word is mat. The shortcut is the look you just built.", result.frames);
}

function evalSwap(script: BlockInstance[], model: Model): Verdict {
  const result = run(script, model, CANON[0], null, { sentence: "the mat sat on the", reveal: true });
  if (result.error) return fail(result.error, result.frames);
  if (!hasType(script, "attend")) return fail("Keep the attend block, and only change the sentence.", result.frames);
  if (normOut(result.output) !== "cat") {
    return fail(`On the mat sat on the, the next word should lean toward cat. The program said “${result.output ?? "nothing"}”.`, result.frames);
  }
  if (!result.frames.some((frame) => frame.projection)) {
    return fail("The left side should show that a query is a small weight grid times the word’s point.", result.frames);
  }
  return pass("The ribbons followed the words in this sentence, not a fixed slot, and the guess leaned toward cat. Query = Wq × embed(token).", result.frames);
}

function pass(message: string, frames: Frame[]): Verdict {
  return { pass: true, message, frames };
}

function fail(message: string, frames: Frame[]): Verdict {
  return { pass: false, message, frames };
}

function stitch(parts: { title: string; result: RunResult; pixels: number[][] }[]): Frame[] {
  const frames: Frame[] = [];
  for (const part of parts) {
    frames.push(banner(part.title, part.pixels));
    frames.push(...part.result.frames);
  }
  return frames;
}

function banner(title: string, pixels: number[][]): Frame {
  return {
    op: "banner",
    text: title,
    formula: "",
    highlight: null,
    pixels,
    output: null,
    shows: [],
    scores: null,
    probs: null,
    error: null,
    chance: null,
    errorHistory: [],
    trainAcc: null,
    testAcc: null,
    weights: null,
    bias: null,
    note: "",
    formal: "",
  };
}

function normOut(value: string | null): string {
  return (value ?? "").trim().toLowerCase().replace(/\s+/g, " ");
}

function loopShows(script: BlockInstance[], reporter: string): boolean {
  let ok = false;
  walk(script, (block) => {
    if (block.type !== "for_each_pixel") return;
    walk(block.inner ?? [], (inner) => {
      if (inner.type === "show" && inner.inputs.value?.type === reporter) ok = true;
    });
  });
  return ok;
}

function setsScoreToZero(script: BlockInstance[]): boolean {
  let ok = false;
  walk(script, (block) => {
    if (block.type === "set_var" && block.fields.name === "score") {
      const child = block.inputs.value;
      const literal = block.literals.value ?? "";
      if (!child && Number(literal) === 0) ok = true;
      if (child?.type === "threshold") return;
    }
  });
  return ok;
}

function collect(script: BlockInstance[], type: string): BlockInstance[] {
  const found: BlockInstance[] = [];
  walk(script, (block) => {
    if (block.type === type) found.push(block);
  });
  return found;
}

function formulaIn(block: BlockInstance, slot: string): boolean {
  const child = block.inputs[slot];
  if (!child) return false;
  const types = new Set<string>();
  walk([child], (item) => types.add(item.type));
  const pixel = types.has("pixel_at") || types.has("this_pixel");
  return types.has("learning_rate") && types.has("target") && types.has("prediction") && types.has("sub") && pixel;
}

export function runOptionsFor(
  challenge: Challenge,
  model: Model,
  pixels: number[][],
  label: number | null,
  selectedClass = 0,
  embeddings?: number[][],
): RunOptions {
  const selected = challenge.classLock ?? selectedClass;
  const language = {
    sentence: challenge.defaultSentence,
    embeddings,
    reveal: Boolean(challenge.showProjection),
    lesson: challenge.lesson,
    window: challenge.window,
  };
  if (challenge.data === "tiny") {
    return {
      pixels,
      label,
      model,
      selectedClass: selected,
      library: tinyTrain(library),
      train: tinyTrain(library),
      test: heldOutShelf(library),
      ...language,
    };
  }
  return {
    pixels,
    label,
    model,
    selectedClass: selected,
    library,
    train: null,
    test: null,
    ...language,
  };
}
