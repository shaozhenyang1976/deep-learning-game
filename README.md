# Deep Learning Game

Author: Zhenyang Shao (letterroller.game@gmail.com)

Play it at [https://learn.letterroller.com/](https://learn.letterroller.com/).

A browser game that teaches a small neural network by building it out of snap-together blocks. The left side shows the calculation. The right side is the block editor. Every Run animates that calculation. On the picture levels the left side is a 5×5 digit grid. On the word levels it is word chips, points, score bars, and attention ribbons.

## Levels

All nine levels are playable.

1. **Pixels are numbers.** A picture is a vector of brightness values.
2. **One neuron.** A weighted sum, then a threshold.
3. **A layer and softmax.** Ten detectors vote.
4. **Learning.** Nudge the weights downhill.
5. **Train and test.** A practice sheet and a fresh sheet.
6. **Tokens and points.** A word is a point on a map.
7. **The next word.** Guess what comes next.
8. **Attention.** Look at the words that matter.
9. **A real model.** Bigger, but the same steps.

Levels 6–9 use only the toy words the, cat, sat, on, and mat. Level 9 does not train a real model. It only shows what gets bigger, and that training and guessing are different jobs. See [docs/architecture.md](docs/architecture.md).

## Run it with Docker

Clone the repo once. You do not need Node.js on the computer. You do need Docker Desktop.

```bash
git checkout main
docker compose up --build
```

Open [http://localhost:8080](http://localhost:8080). The teacher shortcut [http://localhost:8080/?unlock=all](http://localhost:8080/?unlock=all) opens every challenge. Blocks still appear only on the challenge that introduces them.

## Run it with Node

```bash
npm install
npm run dev
```

The dev server listens on [http://127.0.0.1:43123](http://127.0.0.1:43123).

```bash
npm test          # math plus challenge scripts through all nine levels
npm run build     # typecheck and production bundle
npm run preview   # serve the production bundle on port 43123
```

No API keys. Progress (your scripts and which challenges you have passed) is stored in the browser.

Add `?unlock=all` to open every challenge. That is a teacher shortcut. Blocks still appear only on the challenge that introduces them.

## How a challenge works

Each level asks you to build something by hand, then gives you a block that does that job, then asks you to use the block inside a larger program. New blocks show up in the palette with a “New” tag. Click a block to snap it onto the yellow marker, or drag it. Click a slot, then click a value block, to fill the slot.

**How to do this** can be opened at any time. It lists the clicks. After a second failed Check, **Answer** shows the finished blocks and a short reason.

Canned digits 0–9 sit above the grid. You can also draw. On the detector challenges, use **Plain 1** and **Hatted**.

Weights, when they matter, are the colored 5×5 under the digit. Blue is positive, red is negative, and the sliders run from −2 to +2. Learning can step past that range; the hand sliders do not.

## License

This game is [MIT](LICENSE), copyright 2026 Zhenyang Shao.

Fonts and React have their own notices in [public/THIRD_PARTY_NOTICES.txt](public/THIRD_PARTY_NOTICES.txt). React is MIT. Fraunces and Outfit are SIL Open Font License 1.1. Those font files are not sold separately.
