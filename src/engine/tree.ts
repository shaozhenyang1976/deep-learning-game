import { fieldsOf, getDef, prefillFor, socketsOf } from "./blocks";
import type { BlockInstance } from "./types";

let seq = 1;

export function nextId(): string {
  seq += 1;
  return `b${seq.toString(36)}`;
}

export function createBlock(type: string): BlockInstance {
  const def = getDef(type);
  if (!def) throw new Error(`Unknown block ${type}`);
  const fields: Record<string, string> = {};
  for (const item of fieldsOf(def)) fields[item.name] = item.field.def;
  const literals: Record<string, string> = {};
  const inputs: Record<string, BlockInstance | null> = {};
  for (const socket of socketsOf(def)) {
    inputs[socket.name] = null;
    if (socket.literal) literals[socket.name] = socket.def ?? "";
  }
  const block: BlockInstance = { id: nextId(), type, fields, literals, inputs };
  if (def.shape === "c" || def.shape === "celse") block.inner = [];
  if (def.shape === "celse") block.elseInner = [];
  const prefill = prefillFor(type);
  if (prefill) {
    for (const [name, childType] of Object.entries(prefill)) {
      block.inputs[name] = createBlock(childType);
    }
  }
  return block;
}

export function blk(
  type: string,
  opts?: {
    fields?: Record<string, string>;
    literals?: Record<string, string>;
    inputs?: Record<string, BlockInstance | null>;
    inner?: BlockInstance[];
    elseInner?: BlockInstance[];
  },
): BlockInstance {
  const block = createBlock(type);
  if (opts?.fields) block.fields = { ...block.fields, ...opts.fields };
  if (opts?.literals) block.literals = { ...block.literals, ...opts.literals };
  if (opts?.inputs) block.inputs = { ...block.inputs, ...opts.inputs };
  if (opts?.inner) block.inner = opts.inner;
  if (opts?.elseInner) block.elseInner = opts.elseInner;
  return block;
}

export function walk(blocks: BlockInstance[], visit: (block: BlockInstance) => void): void {
  for (const block of blocks) {
    visit(block);
    for (const child of Object.values(block.inputs)) {
      if (child) walk([child], visit);
    }
    if (block.inner) walk(block.inner, visit);
    if (block.elseInner) walk(block.elseInner, visit);
  }
}

export function hasType(blocks: BlockInstance[], type: string): boolean {
  let found = false;
  walk(blocks, (block) => {
    if (block.type === type) found = true;
  });
  return found;
}

export function findBlock(blocks: BlockInstance[], id: string): BlockInstance | null {
  let found: BlockInstance | null = null;
  walk(blocks, (block) => {
    if (block.id === id) found = block;
  });
  return found;
}

export type ContainerId = "root" | `inner:${string}` | `else:${string}`;

function mapTree(
  blocks: BlockInstance[],
  container: ContainerId,
  mapper: (list: BlockInstance[], container: ContainerId) => BlockInstance[] | null,
): BlockInstance[] | null {
  const replaced = mapper(blocks, container);
  if (replaced) return replaced;
  let changed = false;
  const next = blocks.map((block) => {
    let inner = block.inner;
    let elseInner = block.elseInner;
    let inputs = block.inputs;
    if (block.inner) {
      const mapped = mapTree(block.inner, `inner:${block.id}`, mapper);
      if (mapped) {
        inner = mapped;
        changed = true;
      }
    }
    if (block.elseInner) {
      const mapped = mapTree(block.elseInner, `else:${block.id}`, mapper);
      if (mapped) {
        elseInner = mapped;
        changed = true;
      }
    }
    let inputsChanged = false;
    const nextInputs: Record<string, BlockInstance | null> = {};
    for (const [name, child] of Object.entries(block.inputs)) {
      if (!child) {
        nextInputs[name] = null;
        continue;
      }
      const mapped = mapTree([child], container, mapper);
      if (mapped) {
        nextInputs[name] = mapped[0] ?? null;
        inputsChanged = true;
      } else {
        nextInputs[name] = child;
      }
    }
    if (inputsChanged) {
      inputs = nextInputs;
      changed = true;
    }
    if (inner === block.inner && elseInner === block.elseInner && inputs === block.inputs) return block;
    return { ...block, inner, elseInner, inputs };
  });
  return changed ? next : null;
}

export function insertBlocks(
  script: BlockInstance[],
  container: ContainerId,
  index: number,
  blocks: BlockInstance[],
): BlockInstance[] {
  if (container === "root") {
    const next = script.slice();
    next.splice(Math.max(0, Math.min(index, next.length)), 0, ...blocks);
    return next;
  }
  const mapped = mapTree(script, "root", (list, id) => {
    if (id !== container) return null;
    const next = list.slice();
    next.splice(Math.max(0, Math.min(index, next.length)), 0, ...blocks);
    return next;
  });
  return mapped ?? script;
}

export function removalSpan(
  script: BlockInstance[],
  id: string,
  withTail: boolean,
): { container: ContainerId; index: number; count: number } | null {
  const located = locate(script, id);
  if (!located || located.socket) return null;
  const count = withTail ? located.list.length - located.index : 1;
  return { container: located.container, index: located.index, count };
}

export function takeBlocks(
  script: BlockInstance[],
  id: string,
  withTail: boolean,
): { script: BlockInstance[]; taken: BlockInstance[] } | null {
  const located = locate(script, id);
  if (!located) return null;
  if (located.socket) {
    const taken = located.socket.child;
    const next = setInput(script, located.socket.ownerId, located.socket.name, null);
    return { script: next, taken: [taken] };
  }
  const start = located.index;
  const end = withTail ? located.list.length : start + 1;
  const taken = located.list.slice(start, end);
  const remain = located.list.slice(0, start).concat(located.list.slice(end));
  if (located.container === "root") return { script: remain, taken };
  const mapped = mapTree(script, "root", (_list, container) => (container === located.container ? remain : null));
  return { script: mapped ?? script, taken };
}

type Location = {
  container: ContainerId;
  list: BlockInstance[];
  index: number;
  socket: { ownerId: string; name: string; child: BlockInstance } | null;
};

function locate(script: BlockInstance[], id: string): Location | null {
  function inList(list: BlockInstance[], container: ContainerId): Location | null {
    for (let index = 0; index < list.length; index += 1) {
      const block = list[index];
      if (block.id === id) return { container, list, index, socket: null };
      for (const [name, child] of Object.entries(block.inputs)) {
        if (!child) continue;
        if (child.id === id) {
          return { container, list, index, socket: { ownerId: block.id, name, child } };
        }
        const nested = inList([child], container);
        if (nested?.socket || (nested && findBlock([child], id))) {
          const deep = locate([child], id);
          if (deep?.socket) {
            return { container, list, index, socket: deep.socket };
          }
        }
      }
      if (block.inner) {
        const hit = inList(block.inner, `inner:${block.id}`);
        if (hit) return hit;
      }
      if (block.elseInner) {
        const hit = inList(block.elseInner, `else:${block.id}`);
        if (hit) return hit;
      }
    }
    return null;
  }
  return inList(script, "root");
}

export function setInput(
  script: BlockInstance[],
  ownerId: string,
  name: string,
  child: BlockInstance | null,
): BlockInstance[] {
  const mapped = mapInputs(script, (block) => {
    if (block.id !== ownerId || !(name in block.inputs)) return null;
    return { ...block, inputs: { ...block.inputs, [name]: child } };
  });
  return mapped ?? script;
}

function mapInputs(
  blocks: BlockInstance[],
  mapper: (block: BlockInstance) => BlockInstance | null,
): BlockInstance[] | null {
  let changed = false;
  const next = blocks.map((block) => {
    const replaced = mapper(block);
    const current = replaced ?? block;
    let inner = current.inner;
    let elseInner = current.elseInner;
    let inputs = current.inputs;
    if (current.inner) {
      const mapped = mapInputs(current.inner, mapper);
      if (mapped) {
        inner = mapped;
        changed = true;
      }
    }
    if (current.elseInner) {
      const mapped = mapInputs(current.elseInner, mapper);
      if (mapped) {
        elseInner = mapped;
        changed = true;
      }
    }
    const nextInputs: Record<string, BlockInstance | null> = {};
    let inputsChanged = false;
    for (const [name, child] of Object.entries(current.inputs)) {
      if (!child) {
        nextInputs[name] = null;
        continue;
      }
      const mapped = mapInputs([child], mapper);
      if (mapped) {
        nextInputs[name] = mapped[0] ?? null;
        inputsChanged = true;
      } else {
        nextInputs[name] = child;
      }
    }
    if (inputsChanged) {
      inputs = nextInputs;
      changed = true;
    }
    if (replaced || inner !== block.inner || elseInner !== block.elseInner || inputs !== block.inputs) {
      changed = true;
      return { ...current, inner, elseInner, inputs };
    }
    return block;
  });
  return changed ? next : null;
}

export function updateField(
  script: BlockInstance[],
  id: string,
  name: string,
  value: string,
): BlockInstance[] {
  const mapped = mapInputs(script, (block) => {
    if (block.id !== id) return null;
    return { ...block, fields: { ...block.fields, [name]: value } };
  });
  return mapped ?? script;
}

export function updateLiteral(
  script: BlockInstance[],
  id: string,
  name: string,
  value: string,
): BlockInstance[] {
  const mapped = mapInputs(script, (block) => {
    if (block.id !== id) return null;
    return { ...block, literals: { ...block.literals, [name]: value } };
  });
  return mapped ?? script;
}

export function containsId(block: BlockInstance, id: string): boolean {
  if (block.id === id) return true;
  for (const child of Object.values(block.inputs)) {
    if (child && containsId(child, id)) return true;
  }
  if (block.inner?.some((child) => containsId(child, id))) return true;
  if (block.elseInner?.some((child) => containsId(child, id))) return true;
  return false;
}

export function firstGrabSocket(block: BlockInstance): { owner: string; name: string } | null {
  const def = getDef(block.type);
  if (!def) return null;
  for (const spec of socketsOf(def)) {
    if (spec.grab && !block.inputs[spec.name]) return { owner: block.id, name: spec.name };
  }
  return null;
}

export function firstEmptyGrab(script: BlockInstance[]): { owner: string; name: string } | null {
  let found: { owner: string; name: string } | null = null;
  walk(script, (block) => {
    if (found) return;
    const socket = firstGrabSocket(block);
    if (socket) found = socket;
  });
  return found;
}

export function sanitizeScript(value: unknown): BlockInstance[] {
  if (!Array.isArray(value)) return [];
  const out: BlockInstance[] = [];
  for (const item of value) {
    const block = sanitizeBlock(item);
    if (block) out.push(block);
  }
  return out;
}

function sanitizeBlock(value: unknown): BlockInstance | null {
  if (!value || typeof value !== "object") return null;
  const raw = value as Partial<BlockInstance>;
  if (typeof raw.type !== "string" || !getDef(raw.type)) return null;
  const fresh = createBlock(raw.type);
  const fields = { ...fresh.fields };
  if (raw.fields && typeof raw.fields === "object") {
    for (const key of Object.keys(fields)) {
      const next = raw.fields[key];
      if (typeof next === "string") fields[key] = next;
    }
  }
  const literals = { ...fresh.literals };
  if (raw.literals && typeof raw.literals === "object") {
    for (const key of Object.keys(literals)) {
      const next = raw.literals[key];
      if (typeof next === "string") literals[key] = next;
    }
  }
  const inputs: Record<string, BlockInstance | null> = {};
  for (const key of Object.keys(fresh.inputs)) {
    const child = raw.inputs && typeof raw.inputs === "object" ? raw.inputs[key] : null;
    inputs[key] = child ? sanitizeBlock(child) : null;
  }
  const block: BlockInstance = {
    id: typeof raw.id === "string" ? raw.id : fresh.id,
    type: raw.type,
    fields,
    literals,
    inputs,
  };
  if (fresh.inner) block.inner = sanitizeScript(raw.inner);
  if (fresh.elseInner) block.elseInner = sanitizeScript(raw.elseInner);
  return block;
}
