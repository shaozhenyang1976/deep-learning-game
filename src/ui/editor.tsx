import {
  createContext,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type PointerEvent as ReactPointerEvent,
  type ReactNode,
} from "react";
import {
  CATEGORIES,
  blockTitle,
  canPlug,
  categoryColor,
  getDef,
  socketsOf,
  variableOptions,
  type BlockDef,
} from "../engine/blocks";
import {
  containsId,
  createBlock,
  findBlock,
  firstGrabSocket,
  insertBlocks,
  removalSpan,
  setInput,
  takeBlocks,
  updateField,
  updateLiteral,
  type ContainerId,
} from "../engine/tree";
import type { BlockInstance, CategoryId } from "../engine/types";

type SocketPick = { owner: string; name: string };
type InsertPick = { container: ContainerId; index: number };
type Live = { threshold: number; learningRate: number; bias: number };

type Drag =
  | { kind: "new"; type: string; x: number; y: number; originX: number; originY: number }
  | { kind: "move"; id: string; x: number; y: number; originX: number; originY: number };

type Drop =
  | { kind: "socket"; owner: string; name: string }
  | { kind: "gap"; container: ContainerId; index: number }
  | { kind: "trash" };

type EditorProps = {
  palette: string[];
  newBlocks: string[];
  level: number;
  script: BlockInstance[];
  onScript: (script: BlockInstance[]) => void;
  live: Live;
  onLive: (kind: keyof Live, value: number) => void;
  showCode: boolean;
  codeOpen: boolean;
  onToggleCode: () => void;
  code: string;
  playing: boolean;
  onRun: () => void;
  canSkip: boolean;
  onSkip: () => void;
};

export function Editor(props: EditorProps) {
  const { palette, script, onScript } = props;
  const [category, setCategory] = useState<CategoryId>("look");
  const newKey = props.newBlocks.join("|");
  useEffect(() => {
    const next = getDef(props.newBlocks[0] ?? "")?.category;
    if (next) setCategory(next);
  }, [newKey]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [socket, setSocket] = useState<SocketPick | null>(null);
  const [insert, setInsert] = useState<InsertPick>({ container: "root", index: 9999 });
  const [notice, setNotice] = useState("Click a block to snap it on. You can also drag.");
  const [drag, setDrag] = useState<Drag | null>(null);
  const [hover, setHover] = useState<Drop | null>(null);
  const scriptRef = useRef(script);
  const dragRef = useRef<Drag | null>(null);
  const placeRef = useRef<(type: string) => void>(() => undefined);
  const dropNewRef = useRef<(type: string, target: Drop | null) => void>(() => undefined);
  const dropMoveRef = useRef<(id: string, target: Drop | null) => void>(() => undefined);

  const samples = useMemo(() => {
    const map = new Map<string, BlockInstance>();
    for (const type of palette) map.set(type, createBlock(type));
    return map;
  }, [palette]);

  const fallbackCategory = getDef(palette[0] ?? "")?.category ?? "look";
  const shownCategory = palette.some((type) => getDef(type)?.category === category) ? category : fallbackCategory;
  const typesHere = palette.filter((type) => getDef(type)?.category === shownCategory);

  function rememberDrag(next: Drag | null) {
    dragRef.current = next;
    setDrag(next);
  }

  function place(type: string) {
    const def = getDef(type);
    if (!def) return;
    const current = scriptRef.current;
    const block = createBlock(type);
    if (def.shape === "reporter" || def.shape === "boolean") {
      const target = socket ?? firstOpenSocket(current, type);
      if (!target) {
        setNotice("Click a matching slot first, then click this block.");
        return;
      }
      const owner = findBlock(current, target.owner);
      const spec = owner ? socketsOf(getDef(owner.type)!).find((item) => item.name === target.name) : undefined;
      if (!owner || !spec || !canPlug(type, spec.accept)) {
        setNotice("That block does not fit the selected slot.");
        return;
      }
      const next = setInput(current, target.owner, target.name, block);
      onScript(next);
      const nested = firstGrabSocket(block);
      if (nested) {
        setSocket(nested);
        setNotice(`Next slot: fill ${nested.name}.`);
        return;
      }
      const ownerAfter = findBlock(next, target.owner);
      const follow = ownerAfter ? firstGrabSocket(ownerAfter) : null;
      if (follow) {
        setSocket(follow);
        setNotice(SLOT_WAITING);
        return;
      }
      setSocket(null);
      if (ownerAfter?.inner && (ownerAfter.type === "if_else" || ownerAfter.type === "for_each_pixel")) {
        setInsert({ container: `inner:${ownerAfter.id}`, index: 0 });
        setNotice("The next stack block lands inside this block.");
      } else {
        setNotice("");
      }
      return;
    }
    const next = insertBlocks(current, insert.container, insert.index, [block]);
    onScript(next);
    setSelectedId(block.id);
    const grab = firstGrabSocket(block);
    if (grab) {
      setSocket(grab);
      setNotice("Fill the highlighted slot.");
      return;
    }
    setSocket(null);
    if (block.inner) {
      setInsert({ container: `inner:${block.id}`, index: 0 });
      setNotice("The next block lands inside. Click the empty script area to put a block after this loop.");
      return;
    }
    setInsert({ container: insert.container, index: insert.index + 1 });
    setNotice("Snapped on.");
  }

  function dropNew(type: string, target: Drop | null) {
    const def = getDef(type);
    if (!def || !target || target.kind === "trash") return;
    const block = createBlock(type);
    const current = scriptRef.current;
    if (target.kind === "socket") {
      const owner = findBlock(current, target.owner);
      const spec = owner ? socketsOf(getDef(owner.type)!).find((item) => item.name === target.name) : undefined;
      if (!owner || !spec || !canPlug(type, spec.accept)) {
        setNotice("That block does not fit this slot.");
        return;
      }
      onScript(setInput(current, target.owner, target.name, block));
      setSocket(null);
      setNotice("");
      return;
    }
    if (def.shape === "reporter" || def.shape === "boolean") {
      setNotice("Value blocks snap into a slot.");
      return;
    }
    onScript(insertBlocks(current, target.container, target.index, [block]));
    setInsert({ container: target.container, index: target.index + 1 });
    setNotice("Snapped on.");
  }

  function dropMove(id: string, target: Drop | null) {
    const current = scriptRef.current;
    const moving = findBlock(current, id);
    if (!moving) return;
    if (!target) return;
    const shape = getDef(moving.type)?.shape ?? "stack";
    const withTail = shape === "stack" || shape === "c" || shape === "celse";
    if (target.kind === "trash") {
      const removed = takeBlocks(current, id, withTail);
      if (removed) onScript(removed.script);
      setSelectedId(null);
      setNotice(removed && removed.script.length === 0 ? "" : "Removed.");
      return;
    }
    if (target.kind === "socket") {
      if (withTail) {
        setNotice("Stack blocks snap between other blocks, not into a slot.");
        return;
      }
      const specOwner = findBlock(current, target.owner);
      const spec = specOwner
        ? socketsOf(getDef(specOwner.type)!).find((item) => item.name === target.name)
        : undefined;
      if (!spec || !canPlug(moving.type, spec.accept) || containsId(moving, target.owner)) {
        setNotice("That block does not fit this slot.");
        return;
      }
      const removed = takeBlocks(current, id, false);
      if (!removed) return;
      onScript(setInput(removed.script, target.owner, target.name, removed.taken[0]));
      setSocket(null);
      setNotice("");
      return;
    }
    if (!withTail) {
      setNotice("Value blocks snap into a slot.");
      return;
    }
    const span = removalSpan(current, id, true);
    if (span && span.container === target.container && target.index > span.index && target.index <= span.index + span.count) {
      return;
    }
    const removed = takeBlocks(current, id, true);
    if (!removed) return;
    let index = target.index;
    if (span && span.container === target.container && span.index < target.index) index -= span.count;
    if (target.container !== "root") {
      const host = target.container.slice(target.container.indexOf(":") + 1);
      if (removed.taken.some((block) => block.id === host || containsId(block, host))) return;
    }
    onScript(insertBlocks(removed.script, target.container, Math.max(0, index), removed.taken));
    setNotice("Snapped.");
  }

  useEffect(() => {
    scriptRef.current = script;
    placeRef.current = place;
    dropNewRef.current = dropNew;
    dropMoveRef.current = dropMove;
  });

  useEffect(() => {
    function onMove(event: PointerEvent) {
      const current = dragRef.current;
      if (!current) return;
      const next = { ...current, x: event.clientX, y: event.clientY };
      dragRef.current = next;
      setDrag(next);
      setHover(hitTest(event.clientX, event.clientY, current.kind === "move" ? current.id : null));
    }
    function onUp(event: PointerEvent) {
      const current = dragRef.current;
      if (!current) return;
      dragRef.current = null;
      setDrag(null);
      const target = hitTest(event.clientX, event.clientY, current.kind === "move" ? current.id : null);
      setHover(null);
      const moved = Math.hypot(event.clientX - current.originX, event.clientY - current.originY) > 6;
      if (!moved && current.kind === "new") {
        placeRef.current(current.type);
        return;
      }
      if (!moved && current.kind === "move") {
        setSelectedId(current.id);
        return;
      }
      if (current.kind === "new") dropNewRef.current(current.type, target);
      else dropMoveRef.current(current.id, target);
    }
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    return () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
    };
  }, []);

  useEffect(() => {
    function onKey(event: KeyboardEvent) {
      if (event.key !== "Backspace" && event.key !== "Delete") return;
      const target = event.target;
      if (target instanceof HTMLElement && target.closest("input, select, textarea")) return;
      if (!selectedId) return;
      const removed = takeBlocks(scriptRef.current, selectedId, false);
      if (!removed) return;
      event.preventDefault();
      onScript(removed.script);
      setSelectedId(null);
      setNotice(removed.script.length === 0 ? "" : "Removed.");
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onScript, selectedId]);

  function startPalette(event: ReactPointerEvent, type: string) {
    rememberDrag({
      kind: "new",
      type,
      x: event.clientX,
      y: event.clientY,
      originX: event.clientX,
      originY: event.clientY,
    });
  }

  function startMove(event: ReactPointerEvent, block: BlockInstance) {
    if (event.button !== 0) return;
    const target = event.target;
    if (target instanceof HTMLElement && target.closest("input, select, button, .socket")) return;
    event.preventDefault();
    rememberDrag({
      kind: "move",
      id: block.id,
      x: event.clientX,
      y: event.clientY,
      originX: event.clientX,
      originY: event.clientY,
    });
  }

  const api: ViewApi = {
    mode: "workspace",
    selectedId,
    socket,
    insert,
    hover,
    live: props.live,
    onSocket: (owner, name) => {
      setSocket({ owner, name });
      const ownerBlock = findBlock(script, owner);
      setNotice(ownerBlock?.inputs[name] ? "" : "Slot selected. Click a value block to fill it.");
    },
    onInsert: (container, index) => {
      setInsert({ container, index });
      setSocket(null);
    },
    onField: (id, name, value) => onScript(updateField(script, id, name, value)),
    onLiteral: (id, name, value) => onScript(updateLiteral(script, id, name, value)),
    onLive: props.onLive,
    onEject: (owner, name) => {
      onScript(setInput(script, owner, name, null));
      setSocket({ owner, name });
      setNotice(SLOT_WAITING);
    },
    onPointerDown: startMove,
    draggingId: drag?.kind === "move" ? drag.id : null,
    level: props.level,
  };

  return (
    <section className="editor">
      {props.newBlocks.length > 0 ? (
        <div className="unlocked">
          <span className="unlocked-label">New blocks</span>
          <ul>
            {props.newBlocks.map((type) => (
              <li key={type}>
                <button
                  type="button"
                  className="new-jump"
                  onClick={() => {
                    const next = getDef(type)?.category;
                    if (next) setCategory(next);
                  }}
                >
                  {blockTitle(type)}
                </button>
              </li>
            ))}
          </ul>
        </div>
      ) : null}
      <div className="chips" role="tablist" aria-label="Block categories">
        {CATEGORIES.filter((item) => item.id !== "attend" || palette.some((type) => getDef(type)?.category === "attend")).map((item) => {
          const count = palette.filter((type) => getDef(type)?.category === item.id).length;
          if (count === 0) return null;
          return (
            <button
              key={item.id}
              type="button"
              role="tab"
              aria-selected={shownCategory === item.id}
              className={shownCategory === item.id ? "chip on" : "chip"}
              style={{ background: item.color }}
              onClick={() => setCategory(item.id)}
            >
              {item.label}
            </button>
          );
        })}
        {props.level >= 5 && props.level < 8 ? (
          <button type="button" className="chip soon" disabled>
            Attend later
          </button>
        ) : null}
      </div>
      <div className="flyout" aria-label={`${shownCategory} blocks`}>
        {typesHere.map((type) => {
          const sample = samples.get(type);
          if (!sample) return null;
          const fresh = props.newBlocks.includes(type);
          return (
            <div
              key={type}
              className="palette-item"
              onPointerDown={(event) => startPalette(event, type)}
            >
              {fresh ? <span className="badge">New</span> : null}
              <ViewApiProvider value={{ ...api, mode: "palette" }}>
                <BlockView block={sample} />
              </ViewApiProvider>
            </div>
          );
        })}
        <button type="button" className="trash" data-trash="true">
          Trash
        </button>
      </div>
      {script.length > 0 && notice && !slotHintIsStale(notice, socket, script) ? (
        <p className="notice">{notice}</p>
      ) : null}
      <div className="script-run">
        <button type="button" className="run" onClick={props.onRun}>
          {props.playing ? "Stop" : "Run: watch it work"}
        </button>
        <button type="button" className="ghost" disabled={!props.canSkip} onClick={props.onSkip}>
          Skip
        </button>
      </div>
      <div
        className="workspace"
        onClick={(event) => {
          if (event.target === event.currentTarget) {
            setInsert({ container: "root", index: 9999 });
            setSocket(null);
          }
        }}
      >
        <ViewApiProvider value={api}>
          <Stack blocks={script} container="root" />
        </ViewApiProvider>
        {script.length === 0 ? (
          <p className="empty-script">The script is empty. Click a block above and it snaps to the yellow marker.</p>
        ) : null}
        {insert.container !== "root" ? (
          <p className="notice">Click this empty area to place the next block after the loop.</p>
        ) : null}
      </div>
      {props.showCode ? (
        <div className="code-dock">
          <button type="button" className="ghost" onClick={props.onToggleCode} aria-pressed={props.codeOpen}>
            {props.codeOpen ? "Hide code" : "Show code"}
          </button>
          {props.codeOpen ? (
            <pre className="code" aria-readonly="true" tabIndex={0}>
              {props.code}
            </pre>
          ) : (
            <p className="code-note">A Python-like reading of these blocks. It is not editable.</p>
          )}
        </div>
      ) : null}
      {drag ? <DragPreview drag={drag} script={script} samples={samples} /> : null}
    </section>
  );
}

function DragPreview({
  drag,
  script,
  samples,
}: {
  drag: Drag;
  script: BlockInstance[];
  samples: Map<string, BlockInstance>;
}) {
  const block = drag.kind === "new" ? samples.get(drag.type) : findBlock(script, drag.id);
  if (!block) return null;
  return (
    <div className="preview" data-preview="true" style={{ left: drag.x + 8, top: drag.y + 8 }}>
      <ViewApiProvider
        value={{
          mode: "palette",
          selectedId: null,
          socket: null,
          insert: { container: "root", index: 0 },
          hover: null,
          live: { threshold: 0, learningRate: 1, bias: 0 },
          onSocket: () => undefined,
          onInsert: () => undefined,
          onField: () => undefined,
          onLiteral: () => undefined,
          onLive: () => undefined,
          onEject: () => undefined,
          onPointerDown: () => undefined,
          draggingId: null,
          level: 8,
        }}
      >
        <BlockView block={block} />
      </ViewApiProvider>
    </div>
  );
}

function firstOpenSocket(script: BlockInstance[], type: string): SocketPick | null {
  let found: SocketPick | null = null;
  const visit = (blocks: BlockInstance[]) => {
    for (const block of blocks) {
      if (found) return;
      const def = getDef(block.type);
      if (def) {
        for (const spec of socketsOf(def)) {
          if (!spec.grab || block.inputs[spec.name]) continue;
          if (canPlug(type, spec.accept)) {
            found = { owner: block.id, name: spec.name };
            return;
          }
        }
      }
      for (const child of Object.values(block.inputs)) if (child) visit([child]);
      if (block.inner) visit(block.inner);
      if (block.elseInner) visit(block.elseInner);
    }
  };
  visit(script);
  return found;
}

function hitTest(x: number, y: number, dragId: string | null): Drop | null {
  const elements = document.elementsFromPoint(x, y);
  for (const element of elements) {
    if (!(element instanceof HTMLElement)) continue;
    if (element.closest("[data-preview]")) continue;
    if (dragId && element.closest(`[data-block-id="${cssEscape(dragId)}"]`)) continue;
    const socket = element.closest("[data-socket-owner]") as HTMLElement | null;
    if (socket?.dataset.socketOwner && socket.dataset.socketName) {
      return { kind: "socket", owner: socket.dataset.socketOwner, name: socket.dataset.socketName };
    }
    const gap = element.closest("[data-gap]") as HTMLElement | null;
    if (gap?.dataset.container && gap.dataset.index) {
      return {
        kind: "gap",
        container: gap.dataset.container as ContainerId,
        index: Number(gap.dataset.index),
      };
    }
    if (element.closest("[data-trash]")) return { kind: "trash" };
  }
  return null;
}

function cssEscape(value: string): string {
  if (typeof CSS !== "undefined" && CSS.escape) return CSS.escape(value);
  return value.replace(/"/g, "");
}

type ViewApi = {
  mode: "palette" | "workspace";
  selectedId: string | null;
  socket: SocketPick | null;
  insert: InsertPick;
  hover: Drop | null;
  live: Live;
  onSocket: (owner: string, name: string) => void;
  onInsert: (container: ContainerId, index: number) => void;
  onField: (id: string, name: string, value: string) => void;
  onLiteral: (id: string, name: string, value: string) => void;
  onLive: (kind: keyof Live, value: number) => void;
  onEject: (owner: string, name: string) => void;
  onPointerDown: (event: ReactPointerEvent, block: BlockInstance) => void;
  draggingId: string | null;
  level: number;
};

const ViewContext = createContext<ViewApi | null>(null);

function ViewApiProvider({ value, children }: { value: ViewApi; children: ReactNode }) {
  return <ViewContext.Provider value={value}>{children}</ViewContext.Provider>;
}

function useView(): ViewApi {
  const value = useContext(ViewContext);
  if (!value) throw new Error("Block view is outside the editor.");
  return value;
}

function Stack({ blocks, container }: { blocks: BlockInstance[]; container: ContainerId }) {
  const api = useView();
  return (
    <div className="stack">
      <Gap container={container} index={0} last={blocks.length === 0} />
      {blocks.map((block, index) => (
        <div key={block.id} className="stack-item">
          <BlockView block={block} />
          <Gap container={container} index={index + 1} last={index + 1 === blocks.length} />
        </div>
      ))}
      {blocks.length === 0 && api.mode === "workspace" ? <span className="mouth-hint">drop blocks here</span> : null}
    </div>
  );
}

function Gap({ container, index, last = false }: { container: ContainerId; index: number; last?: boolean }) {
  const api = useView();
  if (api.mode === "palette") return null;
  const marked =
    api.insert.container === container &&
    (api.insert.index === index || (last && api.insert.index > index));
  const hot =
    marked || (api.hover?.kind === "gap" && api.hover.container === container && api.hover.index === index);
  return (
    <button
      type="button"
      className={hot ? "gap hot" : "gap"}
      data-gap="true"
      data-container={container}
      data-index={String(index)}
      aria-label={`Insert at position ${index + 1}`}
      onClick={(event) => {
        event.stopPropagation();
        api.onInsert(container, index);
      }}
    />
  );
}

function BlockView({ block }: { block: BlockInstance }) {
  const api = useView();
  const def = getDef(block.type);
  if (!def) return null;
  const selected = api.mode === "workspace" && api.selectedId === block.id;
  const dragging = api.draggingId === block.id;
  return (
    <div
      className={`block ${def.shape} ${selected ? "selected" : ""} ${dragging ? "dragging" : ""}`}
      style={{ background: categoryColor(def.category) }}
      data-block-id={block.id}
      onPointerDown={(event) => api.onPointerDown(event, block)}
    >
      <div className="block-row">{def.parts.map((part, index) => renderPart(block, part, index))}</div>
      {def.shape === "c" || def.shape === "celse" ? (
        <div className="mouth">
          <Stack blocks={block.inner ?? []} container={`inner:${block.id}`} />
        </div>
      ) : null}
      {def.shape === "celse" ? (
        <>
          <div className="else-label">else</div>
          <div className="mouth">
            <Stack blocks={block.elseInner ?? []} container={`else:${block.id}`} />
          </div>
        </>
      ) : null}
    </div>
  );
}

function renderPart(block: BlockInstance, part: BlockDef["parts"][number], index: number): ReactNode {
  if (part.kind === "text") {
    if (part.text === "threshold" || part.text === "learning rate" || part.text === "bias") {
      return <LiveKnob key={index} block={block} text={part.text} />;
    }
    return (
      <span key={index} className="words">
        {part.text}
      </span>
    );
  }
  if (part.kind === "field") {
    return <FieldControl key={part.name} block={block} name={part.name} />;
  }
  return <SocketView key={part.socket.name} block={block} name={part.socket.name} />;
}

function LiveKnob({ text }: { block: BlockInstance; text: string }) {
  const api = useView();
  const kind = text === "threshold" ? "threshold" : text === "learning rate" ? "learningRate" : "bias";
  const value = api.live[kind];
  return (
    <label className="live">
      <span className="words">{text}</span>
      <input
        aria-label={text}
        type="number"
        step={kind === "learningRate" ? 0.1 : 0.5}
        value={formatField(value)}
        disabled={api.mode === "palette"}
        onPointerDown={(event) => event.stopPropagation()}
        onChange={(event) => api.onLive(kind, Number(event.target.value))}
      />
    </label>
  );
}

function FieldControl({ block, name }: { block: BlockInstance; name: string }) {
  const api = useView();
  const def = getDef(block.type);
  const field = def?.parts.find((part) => part.kind === "field" && part.name === name);
  if (!field || field.kind !== "field") return null;
  const spec = field.field;
  if (spec.kind === "select") {
    const options = name === "name" && block.type !== "append_token" ? variableOptions(api.level) : spec.options;
    return (
      <select
        aria-label={name}
        value={options.includes(block.fields[name] ?? spec.def) ? (block.fields[name] ?? spec.def) : options[0]}
        disabled={api.mode === "palette"}
        onPointerDown={(event) => event.stopPropagation()}
        onChange={(event) => api.onField(block.id, name, event.target.value)}
      >
        {options.map((option) => (
          <option key={option} value={option}>
            {option}
          </option>
        ))}
      </select>
    );
  }
  if (spec.kind === "number") {
    return (
      <input
        aria-label={name}
        className="field"
        type="number"
        min={spec.min}
        max={spec.max}
        step={spec.step}
        value={block.fields[name] ?? spec.def}
        disabled={api.mode === "palette"}
        onPointerDown={(event) => event.stopPropagation()}
        onChange={(event) => api.onField(block.id, name, event.target.value)}
      />
    );
  }
  return (
    <input
      aria-label={name}
      className="field text"
      type="text"
      value={block.fields[name] ?? ""}
      disabled={api.mode === "palette"}
      onPointerDown={(event) => event.stopPropagation()}
      onChange={(event) => api.onField(block.id, name, event.target.value)}
    />
  );
}

function SocketView({ block, name }: { block: BlockInstance; name: string }) {
  const api = useView();
  const def = getDef(block.type);
  const spec = def ? socketsOf(def).find((item) => item.name === name) : undefined;
  if (!spec) return null;
  const child = block.inputs[name];
  const selected = api.socket?.owner === block.id && api.socket.name === name;
  const hovered = api.hover?.kind === "socket" && api.hover.owner === block.id && api.hover.name === name;
  const bool = spec.accept.length === 1 && spec.accept[0] === "boolean";
  return (
    <div
      className={`socket ${bool ? "bool" : ""} ${selected || hovered ? "selected" : ""}`}
      data-socket-owner={api.mode === "workspace" ? block.id : undefined}
      data-socket-name={api.mode === "workspace" ? name : undefined}
      onPointerDown={(event) => event.stopPropagation()}
      onClick={(event) => {
        event.stopPropagation();
        if (api.mode === "workspace") api.onSocket(block.id, name);
      }}
    >
      {child ? (
        <>
          <BlockView block={child} />
          {api.mode === "workspace" ? (
            <button
              type="button"
              className="eject"
              aria-label={`Remove ${blockTitle(child.type)}`}
              onClick={(event) => {
                event.stopPropagation();
                api.onEject(block.id, name);
              }}
            >
              ×
            </button>
          ) : null}
        </>
      ) : spec.literal ? (
        <input
          aria-label={name}
          className="literal"
          type={spec.literal === "number" ? "number" : "text"}
          placeholder={spec.literal === "number" ? "0" : name === "text" ? "this sentence" : "text"}
          value={block.literals[name] ?? ""}
          disabled={api.mode === "palette"}
          onPointerDown={(event) => event.stopPropagation()}
          onChange={(event) => api.onLiteral(block.id, name, event.target.value)}
        />
      ) : (
        <span className="slot-hint">{bool ? " " : "•"}</span>
      )}
    </div>
  );
}

const READONLY_API: ViewApi = {
  mode: "palette",
  selectedId: null,
  socket: null,
  insert: { container: "root", index: 0 },
  hover: null,
  live: { threshold: 3, learningRate: 1, bias: 0 },
  onSocket: () => undefined,
  onInsert: () => undefined,
  onField: () => undefined,
  onLiteral: () => undefined,
  onLive: () => undefined,
  onEject: () => undefined,
  onPointerDown: () => undefined,
  draggingId: null,
  level: 9,
};

export function ReadonlyScript({ script }: { script: BlockInstance[] }) {
  return (
    <div className="answer-script">
      <ViewApiProvider value={READONLY_API}>
        <Stack blocks={script} container="root" />
      </ViewApiProvider>
    </div>
  );
}

const SLOT_WAITING = "Slot selected. Click a value block to fill it.";

function slotHintIsStale(notice: string, socket: SocketPick | null, script: BlockInstance[]): boolean {
  if (notice !== SLOT_WAITING) return false;
  if (!socket) return true;
  const owner = findBlock(script, socket.owner);
  return Boolean(owner?.inputs[socket.name]);
}

function formatField(value: number): string {
  if (!Number.isFinite(value)) return "0";
  return String(Math.round(value * 1000) / 1000);
}
