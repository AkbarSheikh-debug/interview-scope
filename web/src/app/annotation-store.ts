// Dev-server side of review mode: validate one posted review and append it as a JSONL line.
// Node only (imported by vite.config.ts and tests), never by the browser bundle.
import { appendFileSync, mkdirSync } from "node:fs";
import { dirname } from "node:path";
import { checkAnnotation } from "./annotation";

export function appendAnnotation(path: string, body: string): { status: number; text: string } {
  let value: unknown;
  try {
    value = JSON.parse(body);
  } catch {
    return { status: 400, text: "body is not JSON" };
  }
  const err = checkAnnotation(value);
  if (err) return { status: 400, text: err };
  mkdirSync(dirname(path), { recursive: true });
  appendFileSync(path, `${JSON.stringify(value)}\n`, "utf8");
  return { status: 201, text: "saved" };
}
