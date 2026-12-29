/**
 * Cross-platform path-confinement & trajectory-query extension for @mariozechner/pi-coding-agent.
 *
 * Enforces:
 *   - read: strictly confined within ROBOTWIN_SANDBOX_ROOT (resolving symlinks)
 *   - write / edit: strictly confined within <ROBOTWIN_SANDBOX_ROOT>/out
 *   - query_trajectory: read-only helper for slicing history/round_XX/raw/phase_YY_trajectory.csv
 */
import * as fs from "node:fs";
import * as path from "node:path";

export function checkSandboxPath(rootDir: string, rawPath: string, mode: "read" | "write"): { allowed: boolean; resolved: string; reason?: string } {
  const realRoot = fs.realpathSync(path.resolve(rootDir));
  const targetBase = mode === "write" ? path.join(realRoot, "out") : realRoot;
  if (rawPath && rawPath.includes("\0")) {
    return { allowed: false, resolved: "", reason: `Blocked null byte in path: ${rawPath}` };
  }

  // Resolve symlinks component-by-component using lstatSync/readlinkSync so dangling symlinks cannot escape.
  const resolveWithDanglingSymlinks = (inputPath: string): string => {
    let cur = path.resolve(realRoot, inputPath || ".");
    for (let hops = 0; hops < 40; hops++) {
      const parsed = path.parse(cur);
      const rest = cur.slice(parsed.root.length).split(/[\\/]+/).filter(Boolean);
      let built = parsed.root;
      let expanded = false;
      for (let i = 0; i < rest.length; i++) {
        built = path.join(built, rest[i]);
        let st: fs.Stats | null = null;
        try {
          st = fs.lstatSync(built);
        } catch {
          st = null;
        }
        if (st && st.isSymbolicLink()) {
          const linkTarget = fs.readlinkSync(built);
          const resolvedLink = path.resolve(path.dirname(built), linkTarget);
          const tail = rest.slice(i + 1);
          cur = tail.length ? path.join(resolvedLink, ...tail) : resolvedLink;
          expanded = true;
          break;
        }
      }
      if (!expanded) {
        return cur;
      }
    }
    throw new Error(`Too many symlink levels while resolving ${inputPath}`);
  };

  let resolved: string;
  try {
    resolved = resolveWithDanglingSymlinks(rawPath);
  } catch (err: any) {
    return { allowed: false, resolved: "", reason: String(err?.message || err) };
  }

  const normBase = process.platform === "win32" ? targetBase.toLowerCase() : targetBase;
  const normResolved = process.platform === "win32" ? resolved.toLowerCase() : resolved;
  const rel = path.relative(normBase, normResolved);
  const escaped = rel === ".." || rel.startsWith(".." + path.sep) || path.isAbsolute(rel);

  if (escaped) {
    return {
      allowed: false,
      resolved,
      reason: `Blocked ${mode} outside sandbox boundary (${targetBase}): ${rawPath}`,
    };
  }
  return { allowed: true, resolved };
}

export default function piPathGuard(pi: any) {
  const rootDir = process.env.ROBOTWIN_SANDBOX_ROOT || process.cwd();

  pi.on("tool_call", async (event: any) => {
    const name = String(event?.toolName || event?.name || "").toLowerCase();
    if (name !== "read" && name !== "write" && name !== "edit") {
      return;
    }
    const input = event?.input || event?.args || {};
    const rawPath = String(input.path || input.file_path || input.filePath || "");
    const mode = name === "read" ? "read" : "write";
    const verdict = checkSandboxPath(rootDir, rawPath, mode);
    if (!verdict.allowed) {
      return { block: true, reason: verdict.reason };
    }
  });

  if (typeof pi.registerTool === "function") {
    pi.registerTool({
      name: "query_trajectory",
      label: "Query Trajectory Slice",
      description:
        "Read-only helper to slice a phase trajectory CSV inside history/round_XX/raw/phase_YY_trajectory.csv by time window and stride.",
      parameters: {
        type: "object",
        properties: {
          round: { type: "integer", description: "Round number (e.g., 1 for round_01)" },
          phase_id: { type: "integer", description: "Phase ID (e.g., 7 for phase_07)" },
          t_min: { type: "number", description: "Optional minimum sim time (s)" },
          t_max: { type: "number", description: "Optional maximum sim time (s)" },
          stride: { type: "integer", description: "Row stride >= 1 (default 1)" },
          max_rows: { type: "integer", description: "Maximum returned rows (default 120)" },
        },
        required: ["round", "phase_id"],
      },
      async execute(_toolCallId: string, params: any) {
        const roundNum = Math.max(1, Number(params.round || 1));
        const phaseId = Math.max(1, Number(params.phase_id || 1));
        const stride = Math.max(1, Number(params.stride || 1));
        const maxRows = Math.min(500, Math.max(1, Number(params.max_rows || 120)));
        const tMin = params.t_min !== undefined ? Number(params.t_min) : -Infinity;
        const tMax = params.t_max !== undefined ? Number(params.t_max) : Infinity;

        const relPath = path.join(
          "history",
          `round_${String(roundNum).padStart(2, "0")}`,
          "raw",
          `phase_${String(phaseId).padStart(2, "0")}_trajectory.csv`
        );
        const verdict = checkSandboxPath(rootDir, relPath, "read");
        if (!verdict.allowed || !fs.existsSync(verdict.resolved)) {
          return {
            content: [{ type: "text", text: `Trajectory file not found: ${relPath}` }],
          };
        }
        const lines = fs.readFileSync(verdict.resolved, "utf8").split(/\r?\n/).filter(Boolean);
        const header = lines[0] || "t,x,y,z,speed";
        const matched: string[] = [];
        for (let i = 1; i < lines.length; i++) {
          const tVal = Number(lines[i].split(",", 1)[0]);
          if (tVal >= tMin && tVal <= tMax) {
            matched.push(lines[i]);
          }
        }
        const sampled = matched.filter((_, idx) => idx % stride === 0).slice(0, maxRows);
        const body = [header, ...sampled].join("\n");
        return {
          content: [
            {
              type: "text",
              text: `${relPath} (matched=${matched.length}, returned=${sampled.length})\n${body}`,
            },
          ],
        };
      },
    });
  }
}
