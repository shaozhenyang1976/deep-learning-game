import { useEffect, useState } from "react";
import { workedAnswer } from "../engine/answers";
import { ReadonlyScript } from "./editor";
import { Words } from "./words";
import { VOCAB } from "../engine/language";
import { CHALLENGES, type Challenge } from "../engine/challenges";
import { CANON, type SampleId } from "../engine/digits";
import { formatNum, formatPct } from "../engine/math";
import type { Frame } from "../engine/types";

type StageProps = {
  challenge: Challenge;
  pixels: number[][];
  label: number | null;
  sample: SampleId | "custom";
  onSample: (id: SampleId) => void;
  onToggle: (row: number, col: number) => void;
  onLabel: (label: number | null) => void;
  frame: Frame | null;
  step: number;
  steps: number;
  weights: number[][] | null;
  classIndex: number;
  onClass: (index: number) => void;
  onWeight: (row: number, col: number, value: number) => void;
  onResetWeights: () => void;
  threshold: number;
  onThreshold: (value: number) => void;
  learningRate: number;
  onLearningRate: (value: number) => void;
  bias: number;
  onBias: (value: number) => void;
  stamp: boolean;
  onStamp: (value: boolean) => void;
  brush: number;
  onBrush: (value: number) => void;
  answer: string | null;
  onAnswer: (id: string) => void;
  sentence: string;
  onSentence: (sentence: string) => void;
  embeddings: number[][];
  onPoint: (id: number, x: number, y: number) => void;
  fails: number;
  verdict: { pass: boolean; message: string } | null;
  onCheck: () => void;
  onNext: (() => void) | null;
};

export function Stage(props: StageProps) {
  const { challenge, frame } = props;
  const highlight = frame?.highlight ?? null;
  const probs = frame?.probs ?? null;
  const history = frame?.errorHistory ?? [];
  return (
    <section className="stage">
      <article className="card">
        <p className="kicker">
          Level {challenge.level} · Challenge {challengeIndexLabel(challenge)} · {challenge.kicker}
        </p>
        <h2>{challenge.title}</h2>
        <p>{renderClassroomText(challenge.prompt)}</p>
        {challenge.question ? (
          <fieldset className="question">
            <legend>{challenge.question.prompt}</legend>
            {challenge.question.choices.map((choice) => (
              <label key={choice.id}>
                <input
                  type="radio"
                  name={challenge.id}
                  checked={props.answer === choice.id}
                  onChange={() => props.onAnswer(choice.id)}
                />
                {choice.label}
              </label>
            ))}
          </fieldset>
        ) : null}
        <HowTo id={challenge.id} failed={props.fails > 0} text={challenge.hint} />
        {props.fails >= 2 ? <AnswerCard id={challenge.id} /> : null}
        {props.verdict ? (
          <div className={props.verdict.pass ? "verdict pass" : "verdict fail"} role="status">
            <p>{props.verdict.message}</p>
            {props.verdict.pass && props.onNext ? (
              <button type="button" className="next" onClick={props.onNext}>
                Next challenge
              </button>
            ) : null}
          </div>
        ) : null}
        <button type="button" className="check" onClick={props.onCheck}>
          Check: am I done?
        </button>
      </article>

      {challenge.defaultSentence ? (
        <Words
          sentence={props.sentence || challenge.defaultSentence}
          choices={challenge.sentences ?? [challenge.defaultSentence ?? ""]}
          onSentence={props.onSentence}
          tokens={frame?.tokens ?? []}
          focus={frame?.tokenFocus ?? null}
          showMap={challenge.level === 6 && challenge.id !== "l6-split"}
          points={props.embeddings.map((point, id) => ({ word: VOCAB[id] ?? "", id, x: point[0], y: point[1] }))}
          onPoint={props.onPoint}
          ribbons={frame?.ribbons ?? []}
          wordProbs={frame?.wordProbs ?? null}
          projection={frame?.projection ?? null}
          lesson={frame?.lesson ?? (challenge.lesson ? { kind: challenge.lesson, lit: [], dropped: [], window: challenge.window ?? null } : null)}
          tieWords={frame?.tieWords ?? null}
          forcedGuess={frame?.forcedGuess ?? null}
        />
      ) : null}

      {challenge.defaultSentence ? null : <div className="samples">
        {props.challenge.sampleSet === "detector" ? (
          <>
            <button type="button" className={props.sample === "plain" ? "sample on" : "sample"} onClick={() => props.onSample("plain")}>
              Plain 1
            </button>
            <button type="button" className={props.sample === "hatted" ? "sample on" : "sample"} onClick={() => props.onSample("hatted")}>
              Hatted
            </button>
          </>
        ) : null}
        {CANON.map((_, digit) => (
          <button
            key={digit}
            type="button"
            className={props.sample === `digit-${digit}` ? "sample on" : "sample"}
            onClick={() => props.onSample(`digit-${digit}` as SampleId)}
          >
            {digit}
          </button>
        ))}
        <button type="button" className="sample" onClick={() => props.onSample("blank")}>
          Clear
        </button>
      </div>}

      {challenge.defaultSentence ? null : (
      <div className={props.weights && challenge.showWeights !== "off" ? "grid-wrap with-weights" : "grid-wrap"}>
        <div className="picture-col">
        <div className="digit" role="grid" aria-label="5 by 5 digit">
          {props.pixels.map((row, r) => (
            <div className="digit-row" role="row" key={r}>
              {row.map((value, c) => {
                const hot = highlight?.r === r && highlight?.c === c;
                return (
                  <button
                    key={`${r}-${c}`}
                    type="button"
                    role="gridcell"
                    className={value ? "cell ink" : "cell"}
                    data-hot={hot ? "true" : undefined}
                    aria-label={`Row ${r + 1}, column ${c + 1}, ${value ? "ink" : "empty"}`}
                    onClick={() => props.onToggle(r, c)}
                  />
                );
              })}
            </div>
          ))}
        </div>
        </div>
        {props.weights && challenge.showWeights !== "off" ? (
          <WeightEditor {...props} grid={props.weights} />
        ) : null}
      </div>
      )}

      <div className="readout">
        <p className="step">
          {props.steps > 0 ? `Step ${props.step} of ${props.steps}` : "Waiting for Run"}
        </p>
        <p className="frame-text">{frame?.text ?? (challenge.defaultSentence ? "Press Run. Each step lights up on the words." : "Press Run. Every step lights up on this grid.")}</p>
        {frame?.formula ? <p className="formula">{frame.formula}</p> : null}
        {frame?.tieWords && frame.tieWords.length > 1 ? (
          <p className="output tie">Tie: {frame.tieWords.join(" and ")}. Neither one won.</p>
        ) : frame?.output ? (
          <p className="output">Output {frame.output}</p>
        ) : null}
        {frame?.chance != null ? (
          <p className="chance">
            Chance of the right digit <strong>{formatPct(frame.chance)}</strong>
          </p>
        ) : null}
        {frame?.error != null ? <p className="error-num">Error {formatNum(frame.error)} · smaller means less wrong</p> : null}
        {frame?.note ? <p className="note">{frame.note}</p> : null}
        {frame?.formal ? <p className="formal">{frame.formal}</p> : null}
        {frame && frame.shows.length > 0 ? (
          <p className="tape">Shown: {frame.shows.slice(-6).join("  ")}</p>
        ) : null}
      </div>

      {challenge.defaultSentence ? null : <label className="label-pick">
        Label
        <select
          value={props.label == null ? "" : String(props.label)}
          onChange={(event) => props.onLabel(event.target.value === "" ? null : Number(event.target.value))}
        >
          <option value="">unlabeled drawing</option>
          {CANON.map((_, digit) => (
            <option key={digit} value={digit}>
              {digit}
            </option>
          ))}
        </select>
      </label>}

      {challenge.defaultSentence || !probs ? null : <Bars probs={probs} scores={frame?.scores ?? null} />}
      {history.length > 1 ? <Spark values={history} /> : null}
      {frame && (frame.trainAcc != null || frame.testAcc != null) ? (
        <Compare train={frame.trainAcc} test={frame.testAcc} />
      ) : null}

      {challenge.showThreshold ? (
        <label className="knob">
          Threshold {formatNum(props.threshold)}
          <input
            type="range"
            min={0}
            max={8}
            step={0.5}
            value={props.threshold}
            onChange={(event) => props.onThreshold(Number(event.target.value))}
          />
        </label>
      ) : null}
      {challenge.showLearningRate ? (
        <label className="knob">
          Learning rate {formatNum(props.learningRate)}
          <input
            type="range"
            min={0.1}
            max={2}
            step={0.1}
            value={props.learningRate}
            onChange={(event) => props.onLearningRate(Number(event.target.value))}
          />
        </label>
      ) : null}
      {challenge.showBias ? (
        <label className="knob">
          Bias {formatNum(props.bias)}
          <input
            type="range"
            min={-2}
            max={2}
            step={0.1}
            value={props.bias}
            onChange={(event) => props.onBias(Number(event.target.value))}
          />
        </label>
      ) : null}

      </section>
  );
}

function Bars({ probs, scores }: { probs: number[]; scores: number[] | null }) {
  const top = probs.reduce((best, value, index) => (value > probs[best] ? index : best), 0);
  return (
    <div className="bars" aria-label="Class scores">
      {probs.map((prob, index) => (
        <div key={index} className={index === top ? "bar-row winner" : "bar-row"}>
          <span>{index}</span>
          <span className="track">
            <span className="fill" style={{ width: `${Math.max(2, prob * 100)}%` }} />
          </span>
          <span className="pct">
            {formatPct(prob)}
            {scores ? <small> {formatNum(scores[index] ?? 0)}</small> : null}
          </span>
        </div>
      ))}
    </div>
  );
}

function Spark({ values }: { values: number[] }) {
  const width = 240;
  const height = 56;
  const min = Math.min(...values);
  const max = Math.max(...values);
  const points = values
    .map((value, index) => {
      const x = (index / Math.max(1, values.length - 1)) * width;
      const y = max === min ? height / 2 : height - 6 - ((value - min) / (max - min)) * (height - 12);
      return `${x},${y}`;
    })
    .join(" ");
  return (
    <figure className="spark">
      <figcaption>Error, newest on the right</figcaption>
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Error over steps">
        <polyline points={points} />
      </svg>
    </figure>
  );
}

function Compare({ train, test }: { train: number | null; test: number | null }) {
  return (
    <div className="compare" aria-label="Train versus test">
      <BarMeter label="Train" value={train} />
      <BarMeter label="Test" value={test} />
    </div>
  );
}

function BarMeter({ label, value }: { label: string; value: number | null }) {
  const amount = value == null ? 0 : Math.max(0, Math.min(1, value));
  return (
    <div className="meter">
      <div className="meter-col">
        <span style={{ height: `${amount * 100}%` }} />
      </div>
      <p>
        {label}
        <strong>{value == null ? "—" : formatPct(value)}</strong>
      </p>
    </div>
  );
}

function WeightEditor(props: StageProps & { grid: number[][] }) {
  const [picked, setPicked] = useState<{ r: number; c: number } | null>({ r: 0, c: 2 });
  const editable = props.challenge.showWeights === "edit";

  function write(value: number) {
    const clamped = Math.max(-2, Math.min(2, value));
    props.onBrush(clamped);
    if (picked && editable) props.onWeight(picked.r, picked.c, clamped);
  }

  return (
    <div className="weights">
      <div className="weight-head">
        <h3>{editable ? "Weight grid" : "Weights changing"}</h3>
        {props.challenge.showClassTabs && props.challenge.classLock == null ? (
          <div className="class-tabs" role="tablist" aria-label="Digit class">
            {CANON.map((_, digit) => (
              <button
                key={digit}
                type="button"
                className={props.classIndex === digit ? "sample on" : "sample"}
                onClick={() => props.onClass(digit)}
              >
                {digit}
              </button>
            ))}
          </div>
        ) : (
          <p className="class-lock">Class {props.classIndex}</p>
        )}
      </div>
      <div className="weight-grid" role="grid" aria-label="Weights">
        {props.grid.map((row, r) => (
          <div key={r} className="digit-row" role="row">
            {row.map((value, c) => {
              const on = picked?.r === r && picked?.c === c;
              return (
                <button
                  key={`${r}-${c}`}
                  type="button"
                  className={on ? "wcell picked" : "wcell"}
                  style={{ background: weightColor(value), color: Math.abs(value) > 1.1 ? "#fffaf1" : "#1c2430" }}
                  disabled={!editable}
                  onClick={() => {
                    if (!editable) return;
                    if (props.stamp) {
                      props.onWeight(r, c, props.brush);
                      setPicked({ r, c });
                      return;
                    }
                    setPicked({ r, c });
                    props.onBrush(value);
                  }}
                >
                  {formatNum(value)}
                </button>
              );
            })}
          </div>
        ))}
      </div>
      {editable ? (
        <div className="weight-tools">
          <label>
            Selected cell {formatNum(props.brush)}
            <input
              type="range"
              min={-2}
              max={2}
              step={0.1}
              value={props.brush}
              onChange={(event) => write(Number(event.target.value))}
            />
          </label>
          <label className="stamp">
            <input type="checkbox" checked={props.stamp} onChange={(event) => props.onStamp(event.target.checked)} />
            Stamp
          </label>
          <button type="button" className="ghost" onClick={() => write(1)}>
            +1
          </button>
          <button type="button" className="ghost" onClick={() => write(0)}>
            0
          </button>
          <button type="button" className="ghost" onClick={() => write(-1)}>
            −1
          </button>
          <button type="button" className="ghost" onClick={props.onResetWeights}>
            Reset weights
          </button>
        </div>
      ) : (
        <p className="legend">
          <span className="swatch neg" /> negative
          <span className="swatch pos" /> positive
        </p>
      )}
    </div>
  );
}

function renderClassroomText(text: string) {
  return text.split(/(\d+)/).map((part, index) =>
    /^\d+$/.test(part) ? (
      <span key={index} className="numeral">
        {part}
      </span>
    ) : (
      <span key={index}>{part}</span>
    ),
  );
}

function HowTo({ id, failed, text }: { id: string; failed: boolean; text: string }) {
  const [open, setOpen] = useState(false);
  useEffect(() => {
    setOpen(false);
  }, [id]);
  useEffect(() => {
    if (failed) setOpen(true);
  }, [failed, id]);
  return (
    <details
      className="hint"
      open={open}
      onToggle={(event) => setOpen(event.currentTarget.open)}
    >
      <summary>How to do this</summary>
      <p>{text}</p>
    </details>
  );
}

function AnswerCard({ id }: { id: string }) {
  const answer = workedAnswer(id);
  if (!answer) return null;
  return (
    <div className="answer">
      <p className="kicker">Answer</p>
      <p>{answer.why}</p>
      {answer.also ? <p>{answer.also}</p> : null}
      <ReadonlyScript script={answer.script} />
    </div>
  );
}

function challengeIndexLabel(challenge: Challenge): string {
  const inLevel = CHALLENGES.filter((item) => item.level === challenge.level);
  const index = inLevel.findIndex((item) => item.id === challenge.id);
  return `${index + 1} of ${inLevel.length}`;
}

function weightColor(value: number): string {
  const t = Math.max(-1, Math.min(1, value / 2));
  if (t >= 0) return mix("#f6f0e4", "#2155a8", t);
  return mix("#f6f0e4", "#c23b2e", -t);
}

function mix(from: string, to: string, amount: number): string {
  const a = hex(from);
  const b = hex(to);
  const channels = a.map((channel, index) => Math.round(channel + (b[index] - channel) * amount));
  return `rgb(${channels.join(",")})`;
}

function hex(value: string): [number, number, number] {
  const raw = value.slice(1);
  return [parseInt(raw.slice(0, 2), 16), parseInt(raw.slice(2, 4), 16), parseInt(raw.slice(4, 6), 16)];
}
