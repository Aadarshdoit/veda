import type {
  AgentEvent,
  ApprovalRequest,
  Artifact,
  MemoryRecord,
  ResearchSource,
  Task,
} from "./models";

export const demoTasks: Task[] = [
  {
    id: "demo-workspace",
    name: "Workspace inventory review",
    objective: "Inspect the authorized workspace and summarize its structure.",
    status: "completed",
    createdAt: "Today, 09:41",
    project: "VEDA",
    demo: true,
    plan: [
      { id: "s1", name: "List authorized workspace", tool: "list_files", status: "completed" },
      { id: "s2", name: "Read project metadata", tool: "read_text", status: "completed" },
      { id: "s3", name: "Prepare project summary", tool: "create_report", status: "completed" },
    ],
  },
  {
    id: "demo-research",
    name: "Compare local-first patterns",
    objective: "Collect and compare approaches to local-first application design.",
    status: "running",
    createdAt: "Yesterday, 16:18",
    project: "Personal research",
    demo: true,
    plan: [
      { id: "r1", name: "Clarify comparison criteria", status: "completed" },
      { id: "r2", name: "Collect reference material", tool: "web_search", status: "running" },
      { id: "r3", name: "Compare evidence", status: "pending" },
    ],
  },
  {
    id: "demo-notes",
    name: "Organize project notes",
    objective: "Review project notes and identify outdated references.",
    status: "failed",
    createdAt: "Nov 28, 14:02",
    project: "VEDA",
    demo: true,
    plan: [
      { id: "n1", name: "Locate note files", tool: "list_files", status: "completed" },
      { id: "n2", name: "Review selected notes", tool: "read_text", status: "failed", detail: "Read permission was not granted." },
    ],
  },
];

export const demoEvents: AgentEvent[] = [
  {
    id: "e1",
    taskId: "demo-workspace",
    kind: "system",
    title: "Task completed",
    detail: "Independent check confirmed the report matches the generated content.",
    timestamp: "09:42:18",
    status: "success",
  },
  {
    id: "e2",
    taskId: "demo-workspace",
    kind: "tool",
    title: "create_report",
    detail: "Created PROJECT_SUMMARY.md in the approved workspace.",
    timestamp: "09:42:16",
    status: "success",
    toolCall: { tool: "create_report", arguments: { path: "PROJECT_SUMMARY.md" }, durationMs: 42 },
    toolResult: { success: true, summary: "Report created · 1.8 KB" },
  },
  {
    id: "e3",
    taskId: "demo-workspace",
    kind: "approval",
    title: "Write approval recorded",
    detail: "User approved creating the designated project report.",
    timestamp: "09:42:14",
    status: "warning",
  },
  {
    id: "e4",
    taskId: "demo-workspace",
    kind: "observation",
    title: "Project metadata read",
    detail: "pyproject.toml identified the package as VEDA.",
    timestamp: "09:42:13",
    status: "success",
    toolCall: { tool: "read_text", arguments: { path: "pyproject.toml", max_bytes: 65536 }, durationMs: 8 },
    toolResult: { success: true, summary: "Read 312 bytes · UTF-8" },
  },
  {
    id: "e5",
    taskId: "demo-workspace",
    kind: "tool",
    title: "list_files",
    detail: "Listed workspace entries; protected paths were omitted.",
    timestamp: "09:42:11",
    status: "success",
    toolCall: { tool: "list_files", arguments: { max_entries: 100, max_depth: 2 }, durationMs: 13 },
    toolResult: { success: true, summary: "18 entries · 4 protected paths omitted" },
  },
  {
    id: "e6",
    taskId: "demo-workspace",
    kind: "decision",
    title: "Plan selected",
    detail: "Workspace listing and project metadata provide enough evidence for the requested summary.",
    timestamp: "09:42:10",
    status: "success",
  },
];

export const demoApprovals: ApprovalRequest[] = [
  {
    id: "approval-report",
    action: "Create a project report",
    target: "PROJECT_SUMMARY.md",
    reason: "Write the verified summary requested for this workspace.",
    risk: "low",
    scope: "Single new file · approved workspace root",
    reversible: true,
    status: "pending",
  },
];

export const demoSources: ResearchSource[] = [
  {
    id: "source-1",
    title: "Local-first software",
    url: "https://www.inkandswitch.com/local-first/",
    publisher: "Ink & Switch",
    retrievedAt: "Yesterday, 16:20",
    excerpt: "An exploration of software that works offline, keeps data close to users, and synchronizes when possible.",
  },
  {
    id: "source-2",
    title: "CRDTs: The hard parts",
    url: "https://www.inkandswitch.com/collaborative-text/",
    publisher: "Ink & Switch",
    retrievedAt: "Yesterday, 16:22",
    excerpt: "A discussion of collaboration trade-offs and the complexity of merging concurrent edits.",
  },
];

export const demoMemory: MemoryRecord[] = [
  { id: "m1", kind: "working", title: "Current task objective", detail: "Compare local-first approaches for personal software.", updatedAt: "Yesterday, 16:18", provenance: "User-provided · task scope" },
  { id: "m2", kind: "episodic", title: "Workspace inventory review", detail: "A project summary was created and independently verified.", updatedAt: "Today, 09:42", provenance: "Recorded event · demo data" },
  { id: "m3", kind: "project", title: "VEDA project", detail: "Python V1 uses workspace-scoped tools and explicit write approval.", updatedAt: "Today, 09:42", provenance: "Project context · demo data" },
  { id: "m4", kind: "knowledge", title: "Local-first reading list", detail: "Two source references retained for the ongoing comparison.", updatedAt: "Yesterday, 16:22", provenance: "Research references · demo data" },
];

export const demoArtifacts: Artifact[] = [
  {
    id: "artifact-summary",
    name: "PROJECT_SUMMARY.md",
    type: "Markdown",
    path: "workspace/PROJECT_SUMMARY.md",
    updatedAt: "Today, 09:42",
    preview: "# Project Summary\n\nProject name: VEDA\n\nThe authorized workspace was inspected with protected paths omitted. The report was created only after explicit approval and verified after writing.",
  },
];
