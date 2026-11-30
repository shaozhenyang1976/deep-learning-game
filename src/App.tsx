import { useEffect, useMemo, useState } from "react";
import { toPython } from "./engine/codegen";
import {
  CHALLENGES,
  evaluateChallenge,
  getChallenge,
  initialModel,
  isChallengeOpen,
  modelForRun,
  runOptionsFor,
  LEVELS,
} from "./engine/challenges";
import { CANON, copyPixels, samplePixels, type SampleId } from "./engine/digits";
import { clonePoints } from "./engine/language";
import { runProgram } from "./engine/interpret";
import { cloneModel, prototypeModel, zeroModel } from "./engine/math";
import { sanitizeScript } from "./engine/tree";
import type { BlockInstance, Frame, Model } from "./engine/types";
import { Editor } from "./ui/editor";
import { Stage } from "./ui/stage";

const STORAGE_KEY = "deep-learning-game-v1";

type Save = {
  challengeId: string;
  cleared: string[];
  scripts: Record<string, BlockInstance[]>;
  answers: Record<string, string>;
};

function loadSave(): Save {
  const empty: Save = { challengeId: CHALLENGES[0].id, cleared: [], scripts: {}, answers: {} };
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return empty;
    const parsed = JSON.parse(raw) as Partial<Save>;
    const scripts: Record<string, BlockInstance[]> = {};
    if (parsed.scripts && typeof parsed.scripts === "object") {
      for (const [id, value] of Object.entries(parsed.scripts)) scripts[id] = sanitizeScript(value);
    }
    const challengeId = CHALLENGES.some((item) => item.id === parsed.challengeId)
      ? (parsed.challengeId as string)
      : CHALLENGES[0].id;
    return {
      challengeId,
      cleared: Array.isArray(parsed.cleared) ? parsed.cleared.filter((id) => typeof id === "string") : [],
      scripts,
      answers: parsed.answers && typeof parsed.answers === "object" ? parsed.answers : {},
    };
  } catch {
    return empty;
  }
}

export default function App() {
  const unlockAll = new URLSearchParams(window.location.search).get("unlock") === "all";
  const [saved] = useState(loadSave);
  const opening = getChallenge(saved.challengeId);
  const openingPicture = samplePixels(opening.defaultSample);
  const [challengeId, setChallengeId] = useState(saved.challengeId);
  const [cleared, setCleared] = useState<string[]>(saved.cleared);
  const [scripts, setScripts] = useState<Record<string, BlockInstance[]>>(saved.scripts);
  const [answers, setAnswers] = useState<Record<string, string>>(saved.answers);
  const [models, setModels] = useState<Record<string, Model>>(() => ({
    [opening.id]: initialModel(opening, {}),
  }));
  const [sample, setSample] = useState<SampleId | "custom">(opening.defaultSample);
  const [pixels, setPixels] = useState<number[][]>(openingPicture.pixels);
  const [label, setLabel] = useState<number | null>(openingPicture.label);
  const [frames, setFrames] = useState<Frame[]>([]);
  const [frameIndex, setFrameIndex] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState<"slow" | "fast">("slow");
  const [codeOpen, setCodeOpen] = useState(false);
  const [verdict, setVerdict] = useState<{ pass: boolean; message: string } | null>(null);
  const [fails, setFails] = useState<Record<string, number>>({});
  const [classIndex, setClassIndex] = useState(opening.classLock ?? (opening.level >= 3 ? 1 : 0));
  const [stamp, setStamp] = useState(false);
  const [brush, setBrush] = useState(1);
  const [sentence, setSentence] = useState(opening.defaultSentence ?? "the cat sat on the mat");
  const [embeddings, setEmbeddings] = useState<number[][]>(() => clonePoints());

  const challenge = getChallenge(challengeId);
  const script = scripts[challengeId] ?? [];
  const draft = models[challengeId] ?? initialModel(challenge, models);
  const activeClass = challenge.classLock ?? classIndex;

  useEffect(() => {
    const payload: Save = { challengeId, cleared, scripts, answers };
    localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
  }, [challengeId, cleared, scripts, answers]);

  useEffect(() => {
    if (!playing || frames.length === 0 || frameIndex >= frames.length - 1) return;
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const base = reduce ? 28 : speed === "slow" ? 120 : 46;
    const budget = reduce ? 3500 : 9000;
    const delay = Math.max(16, Math.min(base, budget / Math.max(frames.length, 1)));
    const timer = window.setTimeout(() => {
      const next = frameIndex + 1;
      if (next >= frames.length - 1) setPlaying(false);
      setFrameIndex(Math.min(next, frames.length - 1));
    }, delay);
    return () => window.clearTimeout(timer);
  }, [playing, frameIndex, frames.length, speed]);

  function goTo(id: string) {
    const next = getChallenge(id);
    const picture = samplePixels(next.defaultSample);
    setChallengeId(next.id);
    setPixels(picture.pixels);
    setLabel(picture.label);
    setSample(next.defaultSample);
    setFrames([]);
    setFrameIndex(0);
    setPlaying(false);
    setVerdict(null);
    setCodeOpen(false);
    setClassIndex(next.classLock ?? (next.level >= 3 ? 1 : 0));
    setSentence(next.defaultSentence ?? "the cat sat on the mat");
    setEmbeddings(clonePoints());
    setModels((prev) => (prev[next.id] ? prev : { ...prev, [next.id]: initialModel(next, prev) }));
  }

  const projected = useMemo(() => project(frames, frameIndex), [frames, frameIndex]);
  const viewPixels = projected.frame?.pixels ?? pixels;
  const weights = (projected.weights ?? draft.weights)[activeClass] ?? draft.weights[0];

  function updateModel(mutator: (model: Model) => void) {
    setModels((prev) => {
      const current = cloneModel(prev[challenge.id] ?? initialModel(challenge, prev));
      mutator(current);
      return { ...prev, [challenge.id]: current };
    });
  }

  function play(next: Frame[]) {
    setFrames(next);
    setFrameIndex(0);
    setPlaying(next.length > 1);
  }

  function onRun() {
    if (playing) {
      setPlaying(false);
      return;
    }
    const start = modelForRun(challenge, models[challenge.id] ?? draft);
    const result = runProgramSafe(script, challenge, start, pixels, label, activeClass, sentence, embeddings);
    play(result);
  }

  function onCheck() {
    const start = modelForRun(challenge, models[challenge.id] ?? draft);
    const result = evaluateChallenge(challenge.id, script, start, answers[challenge.id] ?? null, {
      sentence,
      embeddings,
    });
    setVerdict({ pass: result.pass, message: result.message });
    if (result.frames.length > 0) play(result.frames);
    if (result.pass) {
      setCleared((prev) => (prev.includes(challenge.id) ? prev : [...prev, challenge.id]));
    } else {
      setFails((prev) => ({ ...prev, [challenge.id]: (prev[challenge.id] ?? 0) + 1 }));
    }
  }

  const next = CHALLENGES[CHALLENGES.findIndex((item) => item.id === challenge.id) + 1];

  return (
    <div className="app">
      <header>
        <div className="brand">
          <span className="mark" aria-hidden="true" />
          <div>
            <p className="eyebrow">A block game about pixels, neurons, and learning</p>
            <h1>Deep Learning Game</h1>
            <p className="byline">
              Zhenyang Shao · <a href="mailto:letterroller.game@gmail.com">letterroller.game@gmail.com</a>
            </p>
          </div>
        </div>
        <nav className="levels" aria-label="Levels">
          {LEVELS.map((level) => {
            const first = CHALLENGES.find((item) => item.level === level.id);
            const open = first ? isChallengeOpen(first.id, cleared, unlockAll) : false;
            const done = CHALLENGES.filter((item) => item.level === level.id).every((item) => cleared.includes(item.id));
            return (
              <button
                key={level.id}
                type="button"
                className={challenge.level === level.id ? "level on" : "level"}
                disabled={!open}
                onClick={() => {
                if (!first || challenge.level === level.id) return;
                const resume =
                  CHALLENGES.find((item) => item.level === level.id && !cleared.includes(item.id)) ?? first;
                goTo(resume.id);
              }}
              >
                <strong>{level.id}</strong>
                <span>{done ? "Done" : level.title}</span>
              </button>
            );
          })}
        </nav>
        <div className="runbar">
          <button type="button" className="ghost light" onClick={() => setSpeed((value) => (value === "slow" ? "fast" : "slow"))}>
            {speed === "slow" ? "Slow" : "Fast"}
          </button>
        </div>
      </header>
      <div className="challenges" aria-label="Challenges">
        {CHALLENGES.filter((item) => item.level === challenge.level).map((item) => {
          const open = isChallengeOpen(item.id, cleared, unlockAll);
          return (
            <button
              key={item.id}
              type="button"
              className={item.id === challenge.id ? "pill on" : "pill"}
              disabled={!open}
              onClick={() => goTo(item.id)}
            >
              {cleared.includes(item.id) ? "✓ " : ""}
              {item.title}
            </button>
          );
        })}
      </div>
      <div className="columns">
        <Stage
          challenge={challenge}
          pixels={viewPixels}
          label={label}
          sample={sample}
          onSample={(id) => {
            const picture = samplePixels(id);
            setPixels(picture.pixels);
            setLabel(picture.label);
            setSample(id);
            setFrames([]);
            setPlaying(false);
          }}
          onToggle={(row, col) => {
            setFrames([]);
            setPlaying(false);
            setSample("custom");
            setPixels((current) => {
              const base = projected.frame ? copyPixels(projected.frame.pixels) : current.map((line) => line.slice());
              base[row][col] = base[row][col] ? 0 : 1;
              return base;
            });
          }}
          onLabel={(nextLabel) => {
            setLabel(nextLabel);
            setSample("custom");
          }}
          frame={projected.frame}
          step={frames.length === 0 ? 0 : frameIndex + 1}
          steps={frames.length}
          weights={weights}
          classIndex={activeClass}
          onClass={setClassIndex}
          onWeight={(row, col, value) => {
            const clamped = Math.max(-2, Math.min(2, value));
            updateModel((model) => {
              model.weights[activeClass][row][col] = clamped;
            });
          }}
          onResetWeights={() => {
            updateModel((model) => {
              const fresh = challenge.init === "prototype" ? prototypeModel(CANON) : zeroModel();
              model.weights = fresh.weights;
              model.bias = fresh.bias.slice();
            });
          }}
          threshold={draft.threshold}
          onThreshold={(value) => updateModel((model) => { model.threshold = clamp(value, 0, 8); })}
          learningRate={draft.learningRate}
          onLearningRate={(value) => updateModel((model) => { model.learningRate = clamp(value, 0.1, 2); })}
          bias={draft.bias[activeClass] ?? 0}
          onBias={(value) => updateModel((model) => { model.bias[activeClass] = clamp(value, -2, 2); })}
          stamp={stamp}
          onStamp={setStamp}
          brush={brush}
          onBrush={setBrush}
          answer={answers[challenge.id] ?? null}
          onAnswer={(id) => setAnswers((prev) => ({ ...prev, [challenge.id]: id }))}
          fails={fails[challenge.id] ?? 0}
          verdict={verdict}
          onCheck={onCheck}
          onNext={verdict?.pass && next && isChallengeOpen(next.id, [...cleared, challenge.id], unlockAll) ? () => goTo(next.id) : null}
          sentence={sentence}
          onSentence={(nextSentence) => {
            setSentence(nextSentence);
            setFrames([]);
            setPlaying(false);
          }}
          embeddings={embeddings}
          onPoint={(id, x, y) => {
            setEmbeddings((current) => current.map((point, index) => (index === id ? [x, y] : point.slice())));
          }}
        />
        <div className="editor-column">
          <Editor
            palette={challenge.palette}
            newBlocks={challenge.newBlocks}
            level={challenge.level}
            script={script}
            onScript={(nextScript) => setScripts((prev) => ({ ...prev, [challenge.id]: nextScript }))}
            live={{
              threshold: draft.threshold,
              learningRate: draft.learningRate,
              bias: draft.bias[activeClass] ?? 0,
            }}
            onLive={(kind, value) => {
              if (kind === "threshold") updateModel((model) => { model.threshold = clamp(value, 0, 8); });
              if (kind === "learningRate") updateModel((model) => { model.learningRate = clamp(value, 0.1, 2); });
              if (kind === "bias") updateModel((model) => { model.bias[activeClass] = clamp(value, -2, 2); });
            }}
            showCode={challenge.showCode}
            codeOpen={codeOpen}
            onToggleCode={() => setCodeOpen((open) => !open)}
            code={toPython(script)}
            playing={playing}
            onRun={onRun}
            canSkip={frames.length > 0}
            onSkip={() => {
              setPlaying(false);
              setFrameIndex(Math.max(0, frames.length - 1));
            }}
          />
        </div>
      </div>
      <footer>
        <p>
          Levels 6–9 use only the words the, cat, sat, on, and mat. A real model is described, not trained.
          {unlockAll ? " Teacher unlock is on." : ""}
        </p>
        <p>
          Author: Zhenyang Shao · <a href="mailto:letterroller.game@gmail.com">letterroller.game@gmail.com</a>
          {" · "}
          <a href="/THIRD_PARTY_NOTICES.txt">Licenses</a>
        </p>
      </footer>
    </div>
  );
}

function runProgramSafe(
  script: BlockInstance[],
  challenge: ReturnType<typeof getChallenge>,
  model: Model,
  pixels: number[][],
  label: number | null,
  selectedClass: number,
  sentence: string,
  embeddings: number[][],
): Frame[] {
  try {
    return runProgram(script, {
      ...runOptionsFor(challenge, model, pixels, label, selectedClass, embeddings),
      sentence,
    }).frames;
  } catch (error) {
    const message = error instanceof Error ? error.message : "The run stopped.";
    return [
      {
        op: "error",
        text: message,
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
      },
    ];
  }
}

function project(frames: Frame[], index: number): { frame: Frame | null; weights: number[][][] | null } {
  if (frames.length === 0) return { frame: null, weights: null };
  const last = Math.min(Math.max(index, 0), frames.length - 1);
  let weights: number[][][] | null = null;
  let frame = frames[0];
  for (let i = 0; i <= last; i += 1) {
    frame = frames[i];
    if (frame.weights) weights = frame.weights;
  }
  return { frame, weights };
}

function clamp(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) return min;
  return Math.max(min, Math.min(max, value));
}
