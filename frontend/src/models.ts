export type TaskStatus = "pending" | "running" | "completed" | "queued" | "failed" | "denied";
export type StepStatus = "completed" | "running" | "pending" | "failed" | "denied" | "skipped" | "succeeded";
export type EventKind = "decision" | "tool" | "observation" | "approval" | "system";
export type ApprovalStatus = "pending" | "approved" | "denied";

export interface PlanStep {
  id: string;
  name: string;
  tool?: string;
  status: StepStatus;
  detail?: string;
}

export interface Plan {
  objective: string;
  steps: PlanStep[];
}

export interface Task {
  id: string;
  name: string;
  objective: string;
  status: TaskStatus;
  createdAt: string;
  project: string;
  plan: PlanStep[];
  demo?: boolean;
  execution?: V1TaskResult;
}

export interface V1HealthResponse {
  status: "ok";
  runtime: "v1";
  write_approval_enabled: boolean;
}

export interface V1PlanStepResult {
  name: string;
  tool: string;
  arguments: Record<string, unknown>;
  status: "pending" | "running" | "succeeded" | "failed" | "denied" | "skipped";
}

export interface V1ToolObservation {
  step_name: string;
  tool: string;
  success: boolean;
  evidence: Record<string, unknown>;
  error: string | null;
}

export interface V1VerifierResult {
  success: boolean;
  evidence: Record<string, unknown>;
  failures: string[];
}

export interface V1TaskResult {
  task: {
    description: string;
    status: TaskStatus;
  };
  plan: {
    steps: V1PlanStepResult[];
  };
  observations: V1ToolObservation[];
  verifier: V1VerifierResult | null;
  status: TaskStatus;
  error: string | null;
}

export interface V1TaskResponse {
  task_id: string;
  created_at: string;
  result: V1TaskResult;
}

export interface ConversationMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
}

export interface V1ConversationResponse {
  session_id: string;
  response: string;
}

export interface ToolCall {
  tool: string;
  arguments: Record<string, unknown>;
  durationMs?: number;
}

export interface ToolResult {
  success: boolean;
  summary: string;
  evidence?: Record<string, unknown>;
}

export interface Observation {
  source: string;
  summary: string;
}

export interface Decision {
  choice: string;
  reason: string;
}

export interface ApprovalRequest {
  id: string;
  action: string;
  target: string;
  reason: string;
  risk: "low" | "medium" | "high";
  scope: string;
  reversible: boolean;
  status: ApprovalStatus;
}

export interface ResearchSource {
  id: string;
  title: string;
  url: string;
  publisher: string;
  retrievedAt: string;
  excerpt: string;
}

export interface MemoryRecord {
  id: string;
  kind: "working" | "episodic" | "project" | "knowledge";
  title: string;
  detail: string;
  updatedAt: string;
  provenance: string;
}

export interface Artifact {
  id: string;
  name: string;
  type: string;
  path: string;
  updatedAt: string;
  preview: string;
}

export interface AgentEvent {
  id: string;
  taskId: string;
  kind: EventKind;
  title: string;
  detail: string;
  timestamp: string;
  status?: "success" | "warning" | "error";
  toolCall?: ToolCall;
  toolResult?: ToolResult;
}
