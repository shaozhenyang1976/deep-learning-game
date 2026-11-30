# Architecture

The game is a Vite + React + TypeScript app. The block engine does not depend on React, so tests can run a script the same way Run does.

## What a Run actually does

`runProgram` in `src/engine/interpret.ts` walks the block tree and returns a list of frames. The page plays those frames on a timer. A frame can highlight a cell, show a formula, update class bars, append to the error curve, or set the train and test bars. The picture on the left is the picture the interpreter just touched. Training does not animate all 25 multiplies of every epoch; it does show each epoch, the example it is on, and the accuracies it measured.

The forward pass used by `neuron`, by Check, and by `train` / `improve` is the same function: `z = Wx + b`, then softmax. The learning step is

```text
Δw = learning rate × pixel × (target − prediction)
```

`target` is 1 for the labeled class and 0 for the others. `prediction` is that class’s probability. `improve` and `train` also update biases with `learning rate × (target − prediction)`. `train` only loops the training pile.

## Blocks

Categories and colors live in `src/engine/blocks.ts`:

| Category | Color   | Job                                      |
| -------- | ------- | ---------------------------------------- |
| Look     | Blue    | Read pixels, labels, and datasets        |
| Math     | Green   | Arithmetic, comparisons, dot products    |
| Control  | Gray    | Loops, branches, variables               |
| Decide   | Orange  | Thresholds, neurons, softmax, answers    |
| Learn    | Purple  | Error, nudges, improve, train, and test  |
| Attend   | Yellow  | Query, key, value, match, and attention  |

A challenge’s `palette` is the only list of blocks the editor will create. Passing a challenge does not dump the next level’s blocks into the current one.

## Levels 6–8

Playable, on the toy vocabulary only: the, cat, sat, on, mat. The three whole sentences are `the cat sat`, `the cat sat on the mat`, and `the mat sat on the cat`. Level 9 stays on those words. It does not train a real model. `src/engine/future.ts` stays empty.

- **Level 6.** Split a sentence into word chips, then read a row of a 2D embedding table. The same word is the same id and the same point, so both copies of “the” stack.
- **Level 7.** Score the next word from the last word’s point, then softmax and pick. “the cat sat” goes to on. “the cat sat on the” ties cat with mat.
- **Level 8.** Query, key, and value start as three vectors that come with each word. Students hand-build the match loop, then use `attend`. Ribbons get thicker for the words that matter. On the last challenge the left pane shows that a query is a small weight grid times the word’s point, the same kind of multiply as a neuron. That worked example is true for “the”.
- **Level 9.** Same steps at a larger scale, train once then generate, a context window that drops words, and a tie that still has to become a next word. No new block category.
