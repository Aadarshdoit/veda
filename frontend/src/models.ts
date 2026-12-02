export type TaskStatus = "running" | "completed" | "queued" | "failed";
export type StepStatus = "completed" | "running" | "pending" | "failed";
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
