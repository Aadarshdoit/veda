import type {
  TaskStatus,
  V1HealthResponse,
  V1TaskResponse,
  V1ConversationResponse,
  V1PlanStepResult,
  V1ToolObservation,
  V1VerifierResult,
} from "./models";

type JsonRecord = Record<string, unknown>;

function isRecord(value: unknown): value is JsonRecord {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function requireString(value: unknown, field: string): string {
  if (typeof value !== "string") {
    throw new Error(`Local VEDA API returned an invalid ${field}.`);
  }
  return value;
}

function requireTaskStatus(value: unknown): TaskStatus {
  if (
    value !== "pending" && value !== "running" && value !== "completed" &&
    value !== "failed" && value !== "denied"
  ) {
    throw new Error("Local VEDA API returned an invalid task status.");
  }
  return value;
}

function parseStep(value: unknown): V1PlanStepResult {
  if (!isRecord(value) || !isRecord(value.arguments)) {
    throw new Error("Local VEDA API returned an invalid plan step.");
  }
  const status = value.status;
  if (
    status !== "pending" && status !== "running" && status !== "succeeded" &&
    status !== "failed" && status !== "denied" && status !== "skipped"
  ) {
    throw new Error("Local VEDA API returned an invalid step status.");
  }
  return {
    name: requireString(value.name, "step name"),
    tool: requireString(value.tool, "tool name"),
    arguments: value.arguments,
    status,
  };
}

function parseObservation(value: unknown): V1ToolObservation {
  if (!isRecord(value) || typeof value.success !== "boolean" || !isRecord(value.evidence)) {
    throw new Error("Local VEDA API returned an invalid tool observation.");
  }
  return {
    step_name: requireString(value.step_name, "observation step"),
    tool: requireString(value.tool, "observation tool"),
    success: value.success,
    evidence: value.evidence,
    error: value.error === null ? null : requireString(value.error, "observation error"),
  };
}

function parseVerifier(value: unknown): V1VerifierResult | null {
  if (value === null) return null;
  if (
    !isRecord(value) || typeof value.success !== "boolean" ||
    !isRecord(value.evidence) || !Array.isArray(value.failures) ||
    !value.failures.every((failure) => typeof failure === "string")
  ) {
    throw new Error("Local VEDA API returned an invalid verifier result.");
  }
  return {
    success: value.success,
    evidence: value.evidence,
    failures: value.failures,
  };
}

function parseTaskResponse(value: unknown): V1TaskResponse {
  if (!isRecord(value) || !isRecord(value.result)) {
    throw new Error("Local VEDA API returned an invalid task result.");
  }
  const result = value.result;
  if (
    !isRecord(result.task) || !isRecord(result.plan) ||
    !Array.isArray(result.plan.steps) || !Array.isArray(result.observations)
  ) {
    throw new Error("Local VEDA API returned an incomplete task result.");
  }
  const error = result.error === null ? null : requireString(result.error, "task error");
  return {
    task_id: requireString(value.task_id, "task ID"),
    created_at: requireString(value.created_at, "task timestamp"),
    result: {
      task: {
        description: requireString(result.task.description, "task objective"),
        status: requireTaskStatus(result.task.status),
      },
      plan: { steps: result.plan.steps.map(parseStep) },
      observations: result.observations.map(parseObservation),
      verifier: parseVerifier(result.verifier),
      status: requireTaskStatus(result.status),
      error,
    },
  };
}

async function requestJson(path: string, init?: RequestInit): Promise<unknown> {
  let response: Response;
  try {
    response = await fetch(path, init);
  } catch {
    throw new Error("Cannot reach the local VEDA API. Start the API server and retry.");
  }

  let payload: unknown;
  try {
    payload = await response.json();
  } catch {
    throw new Error("Local VEDA API returned an unreadable response.");
  }
  if (!response.ok) {
    const message = isRecord(payload) && typeof payload.error === "string"
      ? payload.error
      : `Local VEDA API request failed (${response.status}).`;
    throw new Error(message);
  }
  return payload;
}

export async function fetchV1Health(): Promise<V1HealthResponse> {
  const payload = await requestJson("/api/health");
  if (
    !isRecord(payload) || payload.status !== "ok" || payload.runtime !== "v1" ||
    typeof payload.write_approval_enabled !== "boolean"
  ) {
    throw new Error("Local VEDA API returned an invalid health response.");
  }
  return {
    status: "ok",
    runtime: "v1",
    write_approval_enabled: payload.write_approval_enabled,
  };
}

export async function submitV1Objective(objective: string): Promise<V1TaskResponse> {
  const payload = await requestJson("/api/tasks", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ objective }),
  });
  return parseTaskResponse(payload);
}

export async function submitConversationMessage(
  sessionId: string,
  message: string,
): Promise<V1ConversationResponse> {
  const payload = await requestJson("/api/conversations", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sessionId, message }),
  });
  if (
    !isRecord(payload) ||
    payload.session_id !== sessionId ||
    typeof payload.response !== "string"
  ) {
    throw new Error("Local VEDA API returned an invalid conversation response.");
  }
  return {
    session_id: sessionId,
    response: payload.response,
  };
}
