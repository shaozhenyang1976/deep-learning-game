import type { BlockInstance } from "./types";

/** Python-like reading of a block stack. Not executable as a full program, and not editable. */
export function toPython(script: BlockInstance[]): string {
  const body = emitList(script, 0, false);
  const lines = [
    "# Read-only preview. The blocks are the program.",
    "# image is 5 by 5. pixel(row, col) counts from 1.",
    "",
  ];
  if (body.length === 0) lines.push("# (no blocks yet)");
  else lines.push(...body);
  return lines.join("\n");
}

function emitList(blocks: BlockInstance[], indent: number, inClass: boolean): string[] {
  const lines: string[] = [];
  for (const block of blocks) lines.push(...emitStmt(block, indent, inClass));
  return lines;
}

function emitStmt(block: BlockInstance, indent: number, inClass: boolean): string[] {
  const pad = "    ".repeat(indent);
  switch (block.type) {
    case "show":
      return [`${pad}show(${expr(block.inputs.value, block.literals.value, inClass)})`];
    case "output":
      return [`${pad}output(${quoteIfText(block)})`];
    case "set_var":
      return [`${pad}${block.fields.name} = ${expr(block.inputs.value, block.literals.value, inClass)}`];
    case "change_var": {
      const name = block.fields.name;
      const value = expr(block.inputs.n, block.literals.n, inClass);
      if (name === "scores") return [`${pad}scores.append(${value})`];
      return [`${pad}${name} += ${value}`];
    }
    case "add_pixel":
      return [`${pad}score += pixel(${block.fields.row}, ${block.fields.col})  # weight 1`];
    case "for_each_pixel":
      return [
        `${pad}for row in range(1, 6):`,
        `${pad}    for col in range(1, 6):`,
        ...indentBody(block.inner ?? [], indent + 2, inClass),
      ];
    case "for_each_class":
      return [
        `${pad}scores = []`,
        `${pad}for digit in range(10):`,
        ...indentBody(block.inner ?? [], indent + 1, true),
      ];
    case "for_each_weight":
      return [
        `${pad}for (rr, cc) in each_cell(${expr(block.inputs.grid, "", inClass)}):`,
        ...indentBody(block.inner ?? [], indent + 1, inClass),
      ];
    case "for_each_example":
      return [
        `${pad}for example in ${expr(block.inputs.data, "", inClass)}:`,
        ...indentBody(block.inner ?? [], indent + 1, inClass),
      ];
    case "repeat_n":
      return [`${pad}for _ in range(${num(block.fields.n)}):`, ...indentBody(block.inner ?? [], indent + 1, inClass)];
    case "if_else": {
      const lines = [
        `${pad}if ${expr(block.inputs.cond, "", inClass)}:`,
        ...indentBody(block.inner ?? [], indent + 1, inClass),
      ];
      if ((block.elseInner ?? []).length > 0) {
        lines.push(`${pad}else:`, ...indentBody(block.elseInner ?? [], indent + 1, inClass));
      }
      return lines;
    }
    case "nudge_at":
      return [
        `${pad}nudge(class_=${block.fields.class}, row=${block.fields.row}, col=${block.fields.col}, by=${expr(block.inputs.n, block.literals.n, inClass)})`,
      ];
    case "nudge_by":
      return [`${pad}nudge(current_weight, by=${expr(block.inputs.n, block.literals.n, inClass)})`];
    case "improve":
      return [
        `${pad}improve(model, steps=${num(block.fields.n)})  # gradient descent on this labeled picture`,
      ];
    case "split":
      return [
        `${pad}training_set, test_set = split(${expr(block.inputs.data, "data", inClass)}, train_percent=${num(block.fields.pct)})`,
      ];
    case "train_epochs":
      return [`${pad}train(epochs=${num(block.fields.n)})  # training pile only`];
    case "show_compare":
      return [`${pad}show_train_vs_test()`];
    case "append_token":
      return [`${pad}${block.fields.name}.append(${expr(block.inputs.token, "", inClass)})`];
    case "generate":
      return [`${pad}generate(${num(block.fields.n)})  # predict and append, training pile not involved`];
    case "for_each_earlier":
      return [`${pad}for token in earlier_tokens(context):`, ...indentBody(block.inner ?? [], indent + 1, inClass)];
    default:
      return [`${pad}# ${block.type}`];
  }
}

function indentBody(blocks: BlockInstance[], indent: number, inClass: boolean): string[] {
  if (blocks.length === 0) return ["    ".repeat(indent) + "pass"];
  return emitList(blocks, indent, inClass);
}

function expr(block: BlockInstance | null | undefined, literal: string | undefined, inClass: boolean): string {
  if (!block) return literal && literal.trim() !== "" ? literal : "None";
  switch (block.type) {
    case "pixel_at":
      return `pixel(${block.fields.row}, ${block.fields.col})`;
    case "all_pixels":
      return "pixels";
    case "this_pixel":
      return "pixel(row, col)";
    case "row":
      return "row";
    case "col":
      return "col";
    case "label":
      return "label";
    case "data":
      return "data";
    case "training_set":
      return "training_set";
    case "test_set":
      return "test_set";
    case "sum_of":
      return `sum(${expr(block.inputs.v, "", inClass)})`;
    case "mul":
      return `(${expr(block.inputs.a, block.literals.a, inClass)} * ${expr(block.inputs.b, block.literals.b, inClass)})`;
    case "sub":
      return `(${expr(block.inputs.a, block.literals.a, inClass)} - ${expr(block.inputs.b, block.literals.b, inClass)})`;
    case "gt":
      return `(${expr(block.inputs.a, block.literals.a, inClass)} > ${expr(block.inputs.b, block.literals.b, inClass)})`;
    case "dot":
      return `dot(${expr(block.inputs.a, "", inClass)}, ${expr(block.inputs.b, "", inClass)})`;
    case "var_get":
      return block.fields.name || "score";
    case "threshold":
      return "threshold";
    case "weight":
      return "weight(row, col)";
    case "weight_grid":
      return inClass ? "weight_grid[digit]" : "weight_grid";
    case "bias":
      return inClass ? "bias[digit]" : "bias";
    case "neuron":
      return `neuron(${expr(block.inputs.w, "", inClass)}, ${expr(block.inputs.b, "", inClass)}, ${expr(block.inputs.x, "", inClass)})`;
    case "softmax":
      return `softmax(${expr(block.inputs.v, "", inClass)})`;
    case "pick_max":
      return `pick_max(${expr(block.inputs.v, "", inClass)})`;
    case "prediction":
      return "prediction";
    case "target":
      return "target";
    case "error_of":
      return `error(${expr(block.inputs.pred, "", inClass)}, ${expr(block.inputs.lab, "", inClass)})`;
    case "learning_rate":
      return "learning_rate";
    case "accuracy":
      return `accuracy(${expr(block.inputs.data, "", inClass)})`;
    case "split_tokens":
      return `split(${expr(block.inputs.text, JSON.stringify(block.literals.text ?? ""), inClass)})`;
    case "token_at":
      return `token_at(${num(block.fields.i)})`;
    case "last_token":
      return `last_token(${expr(block.inputs.tokens, "", inClass)})`;
    case "id_of":
      return `id_of(${expr(block.inputs.token, "", inClass)})`;
    case "vocabulary":
      return "vocabulary";
    case "embedding_table":
      return "embedding_table";
    case "row_of":
      return `row(${expr(block.inputs.n, block.literals.n, inClass)}, ${expr(block.inputs.matrix, "", inClass)})`;
    case "embed":
      return `embed(${expr(block.inputs.token, "", inClass)})`;
    case "add_vectors":
      return `(${expr(block.inputs.a, "", inClass)} + ${expr(block.inputs.b, "", inClass)})`;
    case "this_token":
      return "this_token";
    case "scores_for_next":
      return `scores_for_next_token(${expr(block.inputs.v, "", inClass)})`;
    case "pick_next":
      return `pick_next_token(${expr(block.inputs.v, "", inClass)})`;
    case "sample_next":
      return `sample_next_token(${expr(block.inputs.v, "", inClass)})`;
    case "query_of":
      return `query(${expr(block.inputs.token, "", inClass)})`;
    case "key_of":
      return `key(${expr(block.inputs.token, "", inClass)})`;
    case "value_of":
      return `value(${expr(block.inputs.token, "", inClass)})`;
    case "match":
      return `match(${expr(block.inputs.q, "", inClass)}, ${expr(block.inputs.k, "", inClass)})`;
    case "attention_weights":
      return `softmax(${expr(block.inputs.keys, "", inClass)})`;
    case "weighted_sum":
      return `weighted_sum(values, ${expr(block.inputs.weights, "", inClass)})`;
    case "attend":
      return `attend(${expr(block.inputs.context, "", inClass)}, ${expr(block.inputs.token, "", inClass)})`;
    default:
      return block.type;
  }
}

function quoteIfText(block: BlockInstance): string {
  const child = block.inputs.value;
  if (child) return expr(child, undefined, false);
  const literal = block.literals.value ?? "";
  return JSON.stringify(literal);
}

function num(raw: string | undefined): string {
  const value = Number(raw);
  return Number.isFinite(value) ? String(value) : "0";
}
