import { useState } from "react";
import { VOCAB, tokenize, type Tok } from "../engine/language";
import type { Frame } from "../engine/types";

type Point = { word: string; id: number; x: number; y: number };
type Ribbon = { from: number; to: number; weight: number };

type WordsProps = {
  sentence: string;
  choices: string[];
  onSentence: (sentence: string) => void;
  tokens: Tok[];
  focus: number | null;
  showMap: boolean;
  points: Point[];
  onPoint: (id: number, x: number, y: number) => void;
  ribbons: Ribbon[];
  wordProbs: number[] | null;
  projection: string | null;
  lesson: Frame["lesson"];
  tieWords: string[] | null;
  forcedGuess: { tied: string[]; word: string } | null;
};

export function Words(props: WordsProps) {
  const tokens = props.tokens.length ? props.tokens : safeTokens(props.sentence);
  const [picked, setPicked] = useState(1);
  const selected = props.points[picked] ? picked : 0;
  const point = props.points[selected] ?? props.points[0];
  const stacked = tokens.filter((token) => token.id === 0).length > 1;
  const top = props.wordProbs ? Math.max(...props.wordProbs) : 0;
  const dropped = new Set((props.lesson?.dropped ?? []).map((token) => token.at));
  return (
    <div className="words">
      <Lesson lesson={props.lesson} tieWords={props.tieWords} />
      {props.forcedGuess ? (
        <p className="tie-banner">
          {props.forcedGuess.tied.join(" and ")} are tied. “{props.forcedGuess.word}” is a forced guess, not a winner.
        </p>
      ) : null}
      {props.choices.length > 1 ? (
        <div className="samples" aria-label="Sentences">
          {props.choices.map((sentence) => (
            <button
              key={sentence}
              type="button"
              className={props.sentence === sentence ? "sample on" : "sample"}
              onClick={() => props.onSentence(sentence)}
            >
              {sentence}
            </button>
          ))}
        </div>
      ) : (
        <p className="sentence-note">This challenge uses “{props.sentence}”.</p>
      )}
      <div className="word-board">
        {dropped.size ? (
          <div className="word-row" aria-label="Outside the window">
            {tokens.filter((token) => dropped.has(token.at)).map((token) => (
              <div key={`${token.at}-${token.word}`} className={chipClass(false, true)}>
                <strong>{token.word}</strong>
                <span>outside</span>
              </div>
            ))}
          </div>
        ) : null}
        <div className="word-row" aria-label="Tokens">
          {(dropped.size ? tokens.filter((token) => !dropped.has(token.at)) : tokens).map((token) => (
            <div key={`${token.at}-${token.word}`} className={chipClass(props.focus === token.at, false, props.forcedGuess?.word === token.word && props.focus === token.at)}>
              <strong>{token.word}</strong>
              <span>id {token.id}</span>
            </div>
          ))}
        </div>
        {props.ribbons.length > 0 ? (
          <Ribbons
            tokens={dropped.size ? tokens.filter((token) => !dropped.has(token.at)) : tokens}
            ribbons={props.ribbons.filter((ribbon) => !dropped.has(ribbon.from) && !dropped.has(ribbon.to))}
          />
        ) : null}
      </div>
      {props.showMap ? (
        <div className="map-wrap">
          <WordMap points={props.points} selected={selected} stacked={stacked} />
          {point ? (
            <div className="weight-tools">
              <p>{stacked ? "Both copies of “the” sit on one point." : "Each word is one point."}</p>
              <div className="samples" aria-label="Word to move">
                {VOCAB.map((word, id) => (
                  <button key={word} type="button" className={selected === id ? "sample on" : "sample"} onClick={() => setPicked(id)}>
                    {word}
                  </button>
                ))}
              </div>
              <p>
                Move <strong>{VOCAB[selected]}</strong>
              </p>
              <label>
                x {point.x.toFixed(1)}
                <input
                  type="range"
                  min={-2}
                  max={2}
                  step={0.1}
                  value={clamp(point.x)}
                  onChange={(event) => props.onPoint(selected, Number(event.target.value), point.y)}
                />
              </label>
              <label>
                y {point.y.toFixed(1)}
                <input
                  type="range"
                  min={-2}
                  max={2}
                  step={0.1}
                  value={clamp(point.y)}
                  onChange={(event) => props.onPoint(selected, point.x, Number(event.target.value))}
                />
              </label>
            </div>
          ) : null}
        </div>
      ) : null}
      {props.wordProbs ? (
        <div className="bars" aria-label="Next word">
          {props.wordProbs.map((prob, index) => (
            <div key={VOCAB[index]} className={prob >= top - 0.02 ? "bar-row winner" : "bar-row"}>
              <span>{VOCAB[index]}</span>
              <span className="track">
                <span className="fill" style={{ width: `${Math.max(2, prob * 100)}%` }} />
              </span>
              <span className="pct">{Math.round(prob * 100)}%</span>
            </div>
          ))}
        </div>
      ) : null}
      {props.projection ? <p className="projection">{props.projection}</p> : null}
    </div>
  );
}

function chipClass(hot: boolean, gone: boolean, forced = false): string {
  return ["chip-word", forced ? "forced" : hot ? "hot" : "", gone ? "gone" : ""].filter(Boolean).join(" ");
}

function Lesson({ lesson, tieWords }: { lesson: Frame["lesson"]; tieWords: string[] | null }) {
  if (!lesson && !tieWords) return null;
  if (lesson?.kind === "scale") {
    return (
      <section className="lesson-card" aria-label="Scale">
        <div className="scale-grid">
          <div>
            <strong>This game</strong>
            <p>5 words. A handful of points, scores, and ribbons, set so the lesson is easy to see.</p>
          </div>
          <div>
            <strong>A real model</strong>
            <p>Thousands of words or pieces. Millions of parameters, sometimes hundreds of millions. Learned, not placed by hand.</p>
          </div>
        </div>
        <div className="step-lights" aria-label="Same steps">
          {["embed", "weighted sum", "softmax", "attention"].map((step) => (
            <span key={step} className={lesson.lit.includes(step) ? "on" : "known"}>
              {step}
              <small>{lesson.lit.includes(step) ? "used now" : "already used"}</small>
            </span>
          ))}
        </div>
      </section>
    );
  }
  if (lesson?.kind === "train") {
    return (
      <section className="lesson-card" aria-label="Train and generate">
        <div className="train-split">
          <div>
            <strong>Train once</strong>
            {lesson.trained ? (
              <p className="weight-readout">
                <span>{lesson.trained.before.toFixed(2)}</span>
                <span aria-hidden="true"> → </span>
                <span className="after">{lesson.trained.after.toFixed(2)}</span>
              </p>
            ) : (
              <p>Run the script. One digit weight will change.</p>
            )}
            <p>This number changes during training.</p>
          </div>
          <div>
            <strong>Guess many times</strong>
            <p className="weight-readout">
              {lesson.trained ? <span className="after">{lesson.trained.after.toFixed(2)}</span> : <span>—</span>}
            </p>
            <p>{lesson.trained ? "Still the same number. New words did not move it." : "The sentence grows here. The weight stays put."}</p>
          </div>
        </div>
        <p>In this game the points, the scores, and the ribbons were set so the lesson is easy to see. In a real model those numbers are learned.</p>
      </section>
    );
  }
  if (lesson?.kind === "window") {
    const gone = lesson.dropped.map((token) => token.word).join(" ");
    return (
      <section className="lesson-card" aria-label="Context window">
        <p>The window keeps the last {lesson.window ?? 4} words. Words outside it disappear.</p>
        {gone ? <p>Gone: {gone}. The model cannot use those words.</p> : <p>Run the script. Words that fall off the front will be crossed out.</p>}
      </section>
    );
  }
  if (lesson?.kind === "guess" || (tieWords && tieWords.length > 1)) {
    return (
      <section className="lesson-card" aria-label="Obligatory guess">
        <p>{tieWords && tieWords.length > 1 ? `${tieWords.join(" and ")} are tied.` : "When the evidence is a tie, the model still has to answer."}</p>
        {lesson?.kind === "guess" ? (
          <p>There is no button for “I don’t know.” A confident next word, when the evidence is thin, is the same shape as a fluent hallucination.</p>
        ) : null}
      </section>
    );
  }
  return null;
}

function WordMap({ points, selected, stacked }: { points: Point[]; selected: number; stacked: boolean }) {
  const width = 280;
  const height = 220;
  const project = (value: number, size: number) => ((value + 2.4) / 4.8) * (size - 28) + 14;
  return (
    <svg className="map" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Word points">
      <line x1={project(0, width)} y1={12} x2={project(0, width)} y2={height - 12} />
      <line x1={12} y1={project(0, height)} x2={width - 12} y2={project(0, height)} />
      {points.map((point) => (
        <g key={point.word}>
          <circle
            cx={project(point.x, width)}
            cy={height - project(point.y, height)}
            r={point.id === selected ? 8 : 6}
            className={point.id === selected ? "dot on" : "dot"}
          />
          <text x={project(point.x, width) + 10} y={height - project(point.y, height) + 4}>
            {stacked && point.word === "the" ? "the ×2" : point.word}
          </text>
        </g>
      ))}
    </svg>
  );
}

function Ribbons({ tokens, ribbons }: { tokens: Tok[]; ribbons: Ribbon[] }) {
  const pitch = 72;
  const width = Math.max(pitch, tokens.length * pitch - 8);
  const height = 88;
  const indexOf = new Map(tokens.map((token, index) => [token.at, index]));
  const xAt = (at: number) => 32 + (indexOf.get(at) ?? 0) * pitch;
  const max = Math.max(...ribbons.map((ribbon) => ribbon.weight), 0.01);
  const ordered = [...ribbons].sort((a, b) => a.weight - b.weight);
  return (
    <svg className="ribbons" width={width} height={height} viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Attention ribbons">
      {ordered.map((ribbon) => {
        const x1 = xAt(ribbon.from);
        const x2 = xAt(ribbon.to);
        const drop = 14 + Math.abs(ribbon.to - ribbon.from) * 16;
        const strength = ribbon.weight / max;
        return (
          <path
            key={`${ribbon.from}-${ribbon.to}`}
            d={`M ${x1} 4 Q ${(x1 + x2) / 2} ${drop} ${x2} 4`}
            strokeWidth={1.4 + strength * 7}
            opacity={0.4 + strength * 0.6}
          />
        );
      })}
    </svg>
  );
}

function safeTokens(sentence: string): Tok[] {
  try {
    return tokenize(sentence);
  } catch {
    return [];
  }
}

function clamp(value: number): number {
  return Math.max(-2, Math.min(2, value));
}
